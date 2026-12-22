# EL4033 — Sensorless external collision torque estimation (V2)

This revised technical package retains the 2R simulator and generalized momentum observer (GMO). The neural estimator learns the observer's uncertainty torque using labeled simulated motion both with and without injected impacts. The earlier clean-only MLP is a development baseline.

## Reproduce on Windows
Extract this ZIP into its own folder. Open PowerShell at the folder with main.py. If you already have a virtual environment in the first project folder, you can alternatively reuse its Python executable.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe main.py check
    .\.venv\Scripts\python.exe main.py demo
    .\.venv\Scripts\python.exe main.py run --out outputs/reproduksi

The reference experiment is supplied in outputs/final. Run the final command independently to generate your own metrics, including machine-specific timing.

## Methods and evaluation
- The nominal model and plant simulator are in dynamics.py. Both estimators use the same measured q, dq, motor torque and the same fixed gain (selected by raw torque error on validation).
- The ideal GMO response is y[0]=0; y[k]=(1-K*dt)*y[k-1]+K*dt*tau_ext[k-1]. Train the MLP with target r[k]-y[k]. The compensated estimate is r[k]-MLP(features[k]). These equations follow directly from the discrete momentum observer. All features are causal (current joint state/motor torque, residual, and exponential averages of residual and motor torque); no collision labels, mass scale or true torque are provided as inputs. This is an MLP adaptation of uncertainty compensation, rather than a full implementation of the humanoid GRU architecture.
- Train: 45 distinct reference seeds, each with a clean and collision rollout, 10,000 samples per rollout, mass scales 0.8–1.2 and noise scales 1, 2, 4. Retain all impact and filtered decay samples and every tenth background sample. Validate: nine separate reference seeds with clean and collision rollouts and shifted mass/noise. Standardize inputs on training only. Use two 64-unit ReLU hidden layers, Adam, 40 epochs, three seeds (11,22,33), selecting the best checkpoint for each seed by validation correction MSE. Seed 11 is predesignated for the primary results. 
- Calibrate the same 99th-percentile threshold rule for each estimator on 30 additional clean trajectories at nominal sensor noise and modest mass mismatch (0.93–1.07). The calibration trajectories are separate from training, validation, and testing. Estimator thresholds can differ numerically because GMO and GMO+MLP scores have different scales; the matched percentile rule is the fair comparison. Larger mass and noise shifts remain in testing, so false alarms or missed detections under those shifts are reported as robustness outcomes rather than hidden by recalibration. Evaluate on eight new held-out reference seeds (4000–4007), paired across methods and scenarios, with three pulses per rollout. They are distinct from the previous version's test seeds.
- RMSE/MAE primary: collision-window errors relative to the *filtered* physical torque; raw_rmse/raw_mae are also reported against the original injected torque. Detection uses the original collision windows and rising threshold crossings. False alarm is the fraction of samples outside those windows over threshold, including residual decay. Timing is batch throughput divided by samples. The metrics JSON also includes standard deviations, per-seed RMSE, thresholds and validation gain sweep.
- The comparisons concern estimation and sensing in this simulator; real robot validation and different collision dynamics are outside the current experiment.

## Outputs
metrics.json (summary, primary seed and timing), metrics_per_rollout.csv, experiment_manifest.json, three fitted models, training histories, collision_trace.png, benchmark_training.png, and example trace with both physical and filtered ground truths.

## References
D. Lim, M.-J. Kim, J. Cha, and J. Park, MOB-Net: Limb-modularized Uncertainty Torque Learning of Humanoids for Sensorless External Torque Estimation, arXiv:2402.11221v2, Sec. 3.4 and 4.3. https://arxiv.org/html/2402.11221v2
A. De Luca and R. Mattone, Sensorless Robot Collision Detection and Hybrid Force/Motion Control, IEEE ICRA, 2005. https://doi.org/10.1109/ROBOT.2005.1570247
OpenAI ChatGPT assisted with the code revision, verification, experimentation, and documentation.
