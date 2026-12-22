# Sensorless External Collision Torque Estimation for a Planar Robot Manipulator

**EL4033 Robotics — GMO vs. Neural Uncertainty Torque Estimation (V3)**

Simulation of a vertical-plane two-link manipulator. The classical generalized momentum observer is compared with an MLP uncertainty compensation model and a three-member ensemble.

![Demo preview](demo/preview.png)

[Watch the simulation replay (MP4)](demo/animasi_robot_v3.mp4) · [Download the interactive replay (HTML)](demo/simulator.html)

## Windows reproduction
Extract this package, open PowerShell in the folder with extended.py. Reuse the old environment if its location is known, or create one here:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe main.py check
    .\.venv\Scripts\python.exe extended.py --out outputs/reproduksi_ulang

The extended command trains three V3 MLPs, calibrates detectors, selects the preferred model on development data and evaluates new test trajectories. It may take several minutes. For a faster reproduction using the provided trained V3 models (no retraining):

    .\.venv\Scripts\python.exe extended.py --reuse-models outputs/reproduksi_v3 --out outputs/reproduksi_ulang

The V2 checkpoint included in baseline/ is the seed-11 reference; its original results are retained separately for historical comparison. Use the same new V3 evaluation protocol for direct comparisons.

## Methods
The generalized momentum observer has gain 40/s (fixed as in V2). It estimates the combined effect of external torque, parameter mismatch and measurement noise. In the ideal discrete observer, external torque is filtered by y[k]=(1-K dt)y[k-1]+K dt tau_ext[k-1]. The neural network predicts r-y from causal proprioceptive features; the corrected estimate is r minus its predicted uncertainty torque. Neither the collision flag nor the true external torque is fed to the network at inference. The raw physical torque RMSE is reported alongside filtered-truth RMSE so observer lag is visible. See README_V2.md for equations and literature.

V3 increases training diversity: 56 independent trajectories each with/without impacts, mass and noise variation, some independent mass changes and damping variations, weak/strong/short/sinusoidal/joint-specific pulses. The 14 separate checkpoint validation trajectories have the same varied design. All models use the same MLP architecture as V2 (2×64 ReLU). Three training seeds are compared; an ensemble predicts the average of the three predictions. On 4 development motion seeds per scenario, select V2, V3 seed 11 or V3 ensemble by mean collision-window filtered RMSE plus 0.25 times mean clean RMSE. Seed 11 is fixed in advance as the single-model candidate. No test data is used to choose the model.

Calibration uses 30 independent collision-free motions with mass scales .93, 1, 1.07 and nominal noise. The detector confirms an alarm only after n consecutive samples above threshold. For each n in {1,3,5,8,12}, calibrate a threshold against the 95th percentile of maximum confirmed score in 1-second clean blocks. This gives a common nominal calibration operating point (approximately 5% of clean blocks with an alarm); numerical thresholds need not match. Select persistence separately for each method on development data using 1-recall + 0.25×clean alarm occupancy fraction. Freeze all settings before test. Additional thresholds target 1, 5, 10, 20% of nominal calibration blocks to show the detection/false-alarm tradeoff. These probabilities are design choices, not hardware safety requirements.

The final 8 new motion seeds per condition are paired across methods and across scenarios; each collision rollout contains 3 events, paired with a separate collision-free simulation using the same seed. There are 14 scenarios: nominal; ±15% uniform mass; noise×3; weak/strong/short/sinusoidal impulses; joint 1/2 only; simultaneous ±15% mass and noise×3; asymmetric mass/friction; and unseen +25% mass. They are simulation torque injections, not a contact-force model. The 336 events are correlated within trajectories and across scenarios; do not treat them as independent statistical samples.

Detector event recall counts new rising alarm edges strictly inside physical impact windows. Delay is conditional on detected events. Clean metrics use collision-free paired rollouts (no decay contamination). Outside-window alarm occupancy/onsets on collision runs also include observer decay; interpret separately. All test metrics are descriptive; no hardware or physical robot data is claimed.

The streaming implementation maintains observer and filter states and performs one-sample MLP inference including a persistence counter. The output is compared numerically against the full batch estimate; timing includes computations and counter, not sensor I/O, OS scheduling deadlines, robot network, or actuator latency. A 1 ms sampling interval is only a reference budget, not proof of hard real-time operation.

## Outputs
- metrics_extended.json: development selection, thresholds, detection, RMSE/MAE, clean error, false alarms, per-scenario statistics, latency.
- manifest_extended.json: all configurations and seeds.
- per_rollout.csv, threshold_sweep.csv: supporting data.
- extended_comparison.png and threshold_tradeoff.png: graphics.
- model_v3_seed_*.joblib and training_seed_*.csv: reproducible training artifacts.
- main.py check: basic dynamics, observer, causal features and label isolation.
- HASIL_V3.md summarizes the Windows experiment. The original Windows output is preserved in outputs/reproduksi_v3. Use a different output folder for subsequent runs.

The project remains simulation-based. Results and any reduced accuracy or increased false alarms are reported as observed; improvements are not guaranteed in every scenario.

Optional fixed example plots (after the benchmark):

    .\.venv\Scripts\python.exe plot_examples.py --out outputs/reproduksi_v3

The example seed is fixed at 11000 before inspecting outcomes. "Unseen mass25" means outside the training mass range; the development set includes this scenario, but its final motion seeds are independent.

To repeat timing without recalibrating or retraining:

    .\.venv\Scripts\python.exe measure_streaming.py --out outputs/reproduksi_v3

This updates only the timing fields. Numerical streaming equivalence is checked automatically.

## Repository structure

| Path | Purpose |
|---|---|
| dynamics.py | Two-link plant, joint torque injection, simulated proprioception |
| estimators.py | GMO, filtered external torque, MLP inputs, training and inference |
| streaming.py | Stateful sample-by-sample inference |
| main.py | Basic numerical and causal checks, historical V2 benchmark |
| extended.py | V3 training, development selection, calibration and held-out benchmark |
| measure_streaming.py | Repeat the sample-level timing experiment |
| plot_examples.py | Plot fixed held-out traces |
| animate_robot.py | Render three fixed held-out scenarios using saved V3 checkpoints |
| export_interactive.py, interactive_template.html | Generate offline interactive replay for all 14 scenarios |
| baseline/ | Reference V2 model and metrics |
| outputs/reproduksi_v3/ | Frozen Windows results, checkpoints and experiment manifest |
| demo/ | Simulation animation and preview |

## Animation

Install FFmpeg and ensure its executable is on PATH, then run:

    .\.venv\Scripts\python.exe animate_robot.py --out outputs/reproduksi_v3

Playback shows measured joint angles and synchronized external torque signals from fixed test seed 11000 (nominal, combined heavy and weak pulse). The graphic highlights the joints receiving simulated injection; it does not infer the physical point of contact. Playback is deliberately slowed. The red background indicates an externally injected torque interval. Alarm labels are computed from the frozen persistence and threshold for each method.

For the interactive replay, open `demo/simulator.html` in a browser (offline). Select a scenario, play/pause, scrub the timeline, or adjust playback speed. Generate the HTML again with:

    .\.venv\Scripts\python.exe export_interactive.py --out outputs/reproduksi_v3

## References

- A. De Luca and R. Mattone, [Sensorless Robot Collision Detection and Hybrid Force/Motion Control](https://www.diag.uniroma1.it/~labrob/pub/papers/ICRA05_CollDetect.pdf), IEEE ICRA, 2005.
- D. Lim et al., [MOB-Net: Limb-modularized uncertainty torque learning of humanoids for sensorless external torque estimation](https://doi.org/10.1177/02783649241260428), International Journal of Robotics Research, 2025. V3 adapts uncertainty compensation to a 2R model using an MLP ensemble; it is not a reproduction of the humanoid GRU implementation.

## Generative AI declaration

ChatGPT was used to assist with algorithm implementation, experiment design, code revisions, analysis, documentation and animation. The Windows benchmark was reproduced by a project member. The work is a simulation and does not claim physical robot validation.
