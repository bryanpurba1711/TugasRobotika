"""Run the 2R simulation, demonstrate the estimators, and reproduce the study."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from dynamics import COLUMNS, DT, NOMINAL, SAMPLES, simulate
from estimators import gmo, hybrid, train, filtered_external

GAINS = (20, 40, 80, 120)
MODEL_SEEDS = (11, 22, 33)
SCENARIOS = {
    "nominal": (1.0, 1.0),
    "light_15": (0.85, 1.0),
    "heavy_15": (1.15, 1.0),
    "noise_3x": (1.0, 3.0),
}
RUN_NAMES = {"nominal": "Nominal", "light_15": "Mass −15%",
             "heavy_15": "Mass +15%", "noise_3x": "Noise ×3"}
RAW_FIELDS = ("scenario", "rollout", "method", "seed", "rmse_joint1",
              "rmse_joint2", "rmse", "mae_joint1", "mae_joint2", "mae",
              "raw_rmse", "raw_mae", "false_alarm_pct", "detected", "events", "delay_ms")


def save_csv(path, header, values):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(values)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check():
    a, b, d = NOMINAL.inertia_terms
    for q2 in np.linspace(-np.pi, np.pi, 81):
        c = b * np.cos(q2)
        assert np.linalg.eigvalsh([[a + 2 * c, d + c], [d + c, d]])[0] > 0
    static = np.zeros((100, len(COLUMNS)))
    static[:, 1:3] = (0.22, -0.31)
    static[:, 5:7] = NOMINAL.gravity_torque(0.22, -0.31)
    np.testing.assert_allclose(gmo(static, 80), 0, atol=1e-12)
    clean = simulate(42, noise_scale=0.0, collision=False)
    forced = simulate(42, noise_scale=0.0)
    assert clean.shape == (SAMPLES, 10) and np.isfinite(forced).all()
    collision = forced[:, 9].astype(bool)
    onset = np.flatnonzero(collision)[0]
    np.testing.assert_allclose(clean[:onset], forced[:onset])
    assert np.max(np.abs(gmo(clean, 80))) < 0.02
    truth = forced[onset, 7:9]
    delta = (gmo(forced, 80) - gmo(clean, 80))[onset + 1]
    np.testing.assert_allclose(delta, 80 * DT * truth, atol=0.002)
    reference = filtered_external(forced, 80)
    np.testing.assert_allclose(reference[:onset+1], 0)
    np.testing.assert_allclose(reference[onset+1], 80 * DT * truth)
    np.testing.assert_allclose(gmo(forced, 80), reference, atol=.003)
    from estimators import features
    measured = forced.copy()
    measured[:, 7:] = 0
    residual = gmo(forced, 80)
    np.testing.assert_array_equal(features(measured, 80, gmo(measured, 80)),
                                  features(forced, 80, residual))
    prefix = onset + 30
    np.testing.assert_array_equal(features(forced[:prefix], 80, gmo(forced[:prefix], 80)),
                                  features(forced, 80, residual)[:prefix])
    print("Checks passed: dynamics, observer, filtered truth, causal features and no label leakage.")


def diagram(out):
    fig, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
    q1, q2 = np.radians([38, -56])
    points = np.array([[0, 0], [.5 * np.cos(q1), .5 * np.sin(q1)]])
    points = np.vstack([points, points[1] + .4 * np.array([np.cos(q1+q2), np.sin(q1+q2)])])
    ax.plot(points[:, 0], points[:, 1], "o-", lw=4, color="#195986")
    ax.annotate("Joint 1", (0, 0), (-7, -15), textcoords="offset points", ha="center")
    ax.annotate("Joint 2", points[1], (0, 9), textcoords="offset points", ha="center")
    ax.annotate("Tool tip", points[2], (1, 9), textcoords="offset points", ha="center")
    ax.text(.18, .19, "$l_1$", fontsize=11)
    ax.text(.59, .22, "$l_2$", fontsize=11)
    ax.annotate("gravity", (.69, -.05), (.69, .09), arrowprops={"arrowstyle": "->"}, ha="center")
    ax.set(xlabel="Horizontal x (m)", ylabel="Vertical y (m)", xlim=(-.12, .93), ylim=(-.17, .46))
    ax.grid(alpha=.22)
    ax.set_aspect("equal")
    fig.savefig(out / "manipulator.png", dpi=230)
    plt.close(fig)


def plot_trace(data, classical, correction, out, file_name, title, gain=80):
    active = np.flatnonzero(data[:, 9])
    onset = active[0]
    first_end = onset + np.flatnonzero(data[onset:, 9] == 0)[0]
    subset = slice(onset - 100, first_end + 130)
    x = (data[subset, 0] - data[onset, 0]) * 1000
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.3), sharex=True, layout="constrained")
    for joint, axis in enumerate(axes):
        axis.plot(x, data[subset, 7+joint], color="#777777", ls="--", label="Injected torque", lw=1)
        axis.plot(x, filtered_external(data, gain)[subset, joint], color="#111111", label="Filtered truth", lw=1.7)
        axis.plot(x, classical[subset, joint], color="#0070a8", label="GMO")
        if correction is not None:
            axis.plot(x, correction[subset, joint], color="#bb3d20", label="GMO + MLP")
        axis.axvspan(0, (first_end-onset)*DT*1000, color="0.8", alpha=.35)
        axis.set_ylabel(f"Joint {joint+1} (N·m)")
        axis.grid(alpha=.2)
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].set_xlabel("Time relative to collision onset (ms)")
    fig.suptitle(title)
    fig.savefig(out / file_name, dpi=220)
    plt.close(fig)


def demo(out):
    out.mkdir(parents=True, exist_ok=True)
    for collision in (False, True):
        rollout = simulate(123, collision=collision)
        suffix = "collision" if collision else "clean"
        np.savetxt(out / f"{suffix}.csv", rollout, delimiter=",",
                   header=",".join(COLUMNS), comments="", fmt="%.8f")
        if collision:
            plot_trace(rollout, gmo(rollout, 80), None, out, "demo_gmo.png", "Nominal GMO demonstration")
    print(f"Demo CSVs and GMO figure written to {out}")


def score(estimate):
    return np.max(np.abs(estimate), axis=1)


def threshold_from_validation(predictions, rollouts):
    scores = [score(est)[run[:, 9] == 0] for est, run in zip(predictions, rollouts)]
    return float(np.quantile(np.concatenate(scores), 0.99))


def accuracy(estimate, rollout, gain):
    active = rollout[:, 9].astype(bool)
    errors = estimate[active] - filtered_external(rollout, gain)[active]
    return np.sqrt(np.mean(errors**2, axis=0)), np.mean(np.abs(errors), axis=0), errors


def evaluate(estimate, rollout, cutoff, gain):
    active = rollout[:, 9].astype(bool)
    alarm = score(estimate) > cutoff
    edges = np.diff(active.astype(int), prepend=0, append=0)
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    delays = []
    for first, last in zip(starts, ends):
        hits = np.flatnonzero(alarm[first:last] & ~np.r_[False, alarm[:-1]][first:last])
        if hits.size:
            delays.append(float(hits[0] * DT * 1000))
    rmse_j, mae_j, errors = accuracy(estimate, rollout, gain)
    return dict(rmse_joint1=float(rmse_j[0]), rmse_joint2=float(rmse_j[1]),
                rmse=float(np.sqrt(np.mean(errors**2))),
                mae_joint1=float(mae_j[0]), mae_joint2=float(mae_j[1]),
                mae=float(np.mean(np.abs(errors))), raw_rmse=float(np.sqrt(np.mean((estimate[active]-rollout[active, 7:9])**2))), raw_mae=float(np.mean(np.abs(estimate[active]-rollout[active, 7:9]))), false_alarm_pct=float(100 * alarm[~active].mean()),
                detected=len(delays), events=len(starts), delay_ms=delays)


def stats(samples):
    if not samples:
        return None
    return {"mean": float(np.mean(samples)),
            "sd": float(np.std(samples, ddof=1)) if len(samples) > 1 else None}


def summarize(rows):
    metrics = ("rmse_joint1", "rmse_joint2", "rmse", "mae_joint1",
               "mae_joint2", "mae", "raw_rmse", "raw_mae", "false_alarm_pct")
    return {**{name: stats([row[name] for row in rows]) for name in metrics},
            "detected": sum(row["detected"] for row in rows),
            "events": sum(row["events"] for row in rows),
            "delay_ms": stats([delay for row in rows for delay in row["delay_ms"]])}


def benchmark_time(run, gain, model):
    result = {}
    for label, operation in (("GMO", lambda: gmo(run, gain)),
                             ("GMO+MLP", lambda: hybrid(run, gain, model))):
        operation()
        times = []
        for _ in range(30):
            start = perf_counter()
            operation()
            times.append((perf_counter() - start) * 1e6 / len(run))
        result[label] = dict(median_us=float(np.median(times)),
                             p95_us=float(np.quantile(times, 0.95)))
    return result


def plot_results(summary, histories, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.45), layout="constrained")
    x = np.arange(len(SCENARIOS))
    for method, shift, color in (("GMO", -.19, "#0070a8"), ("GMO+MLP", .19, "#bb3d20")):
        means = [summary[condition][method]["rmse"]["mean"] for condition in SCENARIOS]
        errors = [summary[condition][method]["rmse"]["sd"] for condition in SCENARIOS]
        axes[0].bar(x + shift, means, .36, yerr=errors, capsize=3, label=method, color=color)
    axes[0].set_xticks(x, list(RUN_NAMES.values()), rotation=25, ha="right")
    axes[0].set_ylabel("Filtered-target RMSE (N·m)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=.22)
    for seed, history in histories.items():
        values = np.array(history)
        axes[1].plot(values[:, 0], values[:, 2], label=f"Seed {seed}")
    axes[1].set(xlabel="Epoch", ylabel="Validation correction MSE (N·m)²", yscale="log")
    axes[1].grid(alpha=.22)
    axes[1].legend(fontsize=8)
    fig.savefig(out / "benchmark_training.png", dpi=220)
    plt.close(fig)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    train_configs = [(1000+i, (.8,.9,1.,1.1,1.2)[i%5], (1.,2.,4.)[(i//5)%3])
                     for i in range(45)]
    val_configs = [(2000+i, (.83,.97,1.13)[i%3], (1.,2.5,3.5)[(i//3)%3])
                   for i in range(9)]
    test_seeds = tuple(range(4000, 4008))
    train_runs = [simulate(seed, scale, noise, collision=collision)
                  for seed, scale, noise in train_configs for collision in (False, True)]
    val_clean = [simulate(seed, scale, noise, collision=False) for seed, scale, noise in val_configs]
    val_collision = [simulate(seed, scale, noise) for seed, scale, noise in val_configs]
    # Choose baseline gain against raw collision torque on development data.
    sweep = {gain: float(np.mean([np.sqrt(np.mean((gmo(trace, gain)[trace[:,9]!=0]
                 -trace[trace[:,9]!=0,7:9])**2)) for trace in val_collision])) for gain in GAINS}
    gain = min(sweep, key=sweep.get)
    # Estimate a stable nominal-operation 99th-percentile threshold from more
    # independent clean trajectories. Robustness shifts remain evaluation data;
    # folding them into calibration would raise GMO's threshold and hide misses.
    calibration_configs = [(2100+i, (.93, 1., 1.07)[i%3], 1.) for i in range(30)]
    calibration_runs = [simulate(seed, scale, noise, collision=False)
                        for seed, scale, noise in calibration_configs]
    gmo_threshold = threshold_from_validation([gmo(trace, gain) for trace in calibration_runs], calibration_runs)
    print(f"Using gain {gain} /s from validation, baseline threshold {gmo_threshold:.3f} N·m.", flush=True)

    models, histories, epochs, thresholds = {}, {}, {}, {}
    for seed in MODEL_SEEDS:
        model, history, epoch = train(train_runs, val_clean+val_collision, gain, seed)
        models[seed], histories[seed], epochs[seed] = model, history, epoch
        thresholds[seed] = threshold_from_validation([hybrid(trace, gain, model)
                                                      for trace in calibration_runs], calibration_runs)
        joblib.dump(model, out / f"model_seed_{seed}.joblib", compress=3)
        save_csv(out / f"training_seed_{seed}.csv", ("epoch", "train_mse_approx", "val_mse"), history)
        print(f"Seed {seed}: checkpoint at epoch {epoch}.", flush=True)

    rows = []
    template = None
    for name, (scale, noise) in SCENARIOS.items():
        for seed in test_seeds:
            trace = simulate(seed, scale, noise)
            classical = gmo(trace, gain)
            rows.append(dict(scenario=name, rollout=seed, method="GMO", seed=None,
                             **evaluate(classical, trace, gmo_threshold, gain)))
            for model_seed, model in models.items():
                corrected = hybrid(trace, gain, model)
                rows.append(dict(scenario=name, rollout=seed, method="GMO+MLP", seed=model_seed,
                                 **evaluate(corrected, trace, thresholds[model_seed], gain)))
                if name == "heavy_15" and seed == test_seeds[0] and model_seed == MODEL_SEEDS[0]:
                    template = trace, classical, corrected
        print(f"Tested {name}.", flush=True)
    main_seed = MODEL_SEEDS[0]
    summary, seed_effect = {}, {}
    for condition in SCENARIOS:
        summary[condition] = {
            method: summarize([row for row in rows if row["scenario"] == condition
                               and row["method"] == method and row["seed"] == seed])
            for method, seed in (("GMO", None), ("GMO+MLP", main_seed))
        }
        per_seed = {seed: float(np.mean([row["rmse"] for row in rows if row["scenario"] == condition
                                         and row["seed"] == seed])) for seed in MODEL_SEEDS}
        seed_effect[condition] = dict(per_seed=per_seed, spread=stats(list(per_seed.values())))
    trace, classical, corrected = template
    timings = benchmark_time(trace, gain, models[main_seed])
    write_json(out / "metrics.json",
               dict(metric_reference="filtered torque using identical GMO discrete response", gain=gain, gain_validation_rmse=sweep, gmo_threshold=gmo_threshold,
                    hybrid_thresholds=thresholds, best_epochs=epochs, primary_seed=main_seed,
                    summary=summary, training_seed_effect=seed_effect, timings=timings,
                    environment=dict(platform=platform.platform(), python=platform.python_version(),
                                     processor=platform.processor(), threads=1)))
    write_json(out / "experiment_manifest.json",
               dict(dt=DT, samples=SAMPLES, train=train_configs, validation=val_configs,
                    calibration=calibration_configs, paired_test_seeds=test_seeds, test_scenarios=SCENARIOS,
                    collision_pulses_per_rollout=3, training_sampling="all collision and decay samples, every tenth background sample", train_collision_and_clean=True, validation_collision_and_clean=True))
    save_csv(out / "metrics_per_rollout.csv", RAW_FIELDS,
             ([json.dumps(row[key]) if key == "delay_ms" else row[key] for key in RAW_FIELDS] for row in rows))
    np.savetxt(out / "trace_heavy15_example.csv", np.column_stack((trace, filtered_external(trace,gain), classical, corrected)),
               delimiter=",", header=",".join((*COLUMNS, "filtered_truth1", "filtered_truth2", "gmo1", "gmo2", "hybrid1", "hybrid2")),
               comments="", fmt="%.8f")
    diagram(out)
    plot_trace(trace, classical, corrected, out, "collision_trace.png",
               "Mass +15%, first preselected rollout", gain)
    plot_results(summary, histories, out)
    print(f"Full benchmark complete. Read {out / 'metrics.json'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "demo", "run"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "check":
            check()
        elif args.stage == "demo":
            demo(args.out or Path("outputs/demo"))
        else:
            run(args.out or Path("outputs/final"))


if __name__ == "__main__":
    main()
