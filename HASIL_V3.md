# V3 — verified Windows benchmark

All methods share the same held-out rollouts. 14 scenarios, 8 motion seeds per scenario, 3 injected pulses per rollout (336 events). The ensemble was chosen on development data before the held-out run.

| Method | Filtered RMSE (N·m) | Raw RMSE (N·m) | Clean RMSE (N·m) | Detected | Mean delay (ms, detected only) | Clean alarm occupancy (%) | Clean blocks with alarm (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GMO | 0.884 | 1.415 | 0.877 | 190/336 | 26.36 | 19.50 | 36.70 |
| GMO+MLP V2 | 0.341 | 1.151 | 0.046 | 327/336 | 10.64 | 2.48 | 11.07 |
| V3 seed 11 | 0.304 | 1.129 | 0.036 | 332/336 | 6.77 | 1.27 | 14.29 |
| V3 ensemble | 0.314 | 1.144 | 0.028 | 332/336 | 5.81 | 1.42 | 15.54 |

## Streaming on Windows (10,000 samples)

| Method | Median (µs) | P95 (µs) | P99 (µs) | Max (µs) | >1 ms (%) |
|---|---:|---:|---:|---:|---:|
| GMO | 14.80 | 25.60 | 42.90 | 228.80 | 0.00 |
| GMO+MLP V2 | 45.50 | 88.20 | 150.10 | 39648.70 | 0.02 |
| V3 seed 11 | 43.50 | 75.00 | 124.42 | 397.80 | 0.00 |
| V3 ensemble | 71.30 | 144.21 | 215.11 | 954.10 | 0.00 |

The V3 ensemble improves mean filtered RMSE and clean sample alarm occupancy compared with V2, but increases the fraction of clean one-second blocks with alarms and the alarm-onset rate. Four events are missed (two weak, two joint-1-only). The single seed-11 V3 model has lower held-out RMSE, but the ensemble was chosen independently on the development set. The streaming result demonstrates observed computation time on one laptop, not a guaranteed hard real-time deadline. The collision source is injected joint torque, not a contact mechanics simulation.

![Comparison](outputs/reproduksi_v3/extended_comparison.png)

![Threshold trade-off](outputs/reproduksi_v3/threshold_tradeoff.png)
