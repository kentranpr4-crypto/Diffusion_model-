# RareSimDiff evaluation

run: `official_ebd25f7709`  step: 6000  n/condition: 200

## Summary (mean over conditions)

| metric | learned | procedural |
|---|---|---|
| valid_ratio | 0.9206 | 0.9625 |
| repair_mean | 0.0019 | 0.0000 |
| condition_event_accuracy | 1.0000 | 0.9994 |
| condition_severity_mae | 0.0068 | 0.0571 |
| diversity_mean_l1 | 0.1724 | 0.1769 |
| coverage_cells_fraction | 0.0691 | 0.0930 |
| rare_cell_coverage | 0.0063 | 0.0076 |
| novelty_nn_median | 0.0641 | 0.0659 |
| memorization_rate | 0.0455 | 0.0450 |
| sim_instability_rate | 0.0400 | 0.0359 |
| baseline_failure_rate | 0.5448 | 0.5701 |

## Per condition

| event | sev | gen | valid | ev.acc | sev MAE | diversity | rare-cell cov | novelty | baseline fail |
|---|---|---|---|---|---|---|---|---|---|
| object_slip | 0.2 | learned | 0.990 | 1.000 | 0.001 | 0.177 | 0.000 | 0.071 | 0.066 |
| object_slip | 0.2 | procedural | 0.995 | 0.995 | 0.049 | 0.177 | 0.012 | 0.066 | 0.106 |
| object_slip | 0.5 | learned | 0.970 | 1.000 | 0.002 | 0.171 | 0.024 | 0.059 | 0.356 |
| object_slip | 0.5 | procedural | 0.935 | 1.000 | 0.051 | 0.181 | 0.024 | 0.074 | 0.374 |
| object_slip | 0.8 | learned | 0.890 | 1.000 | 0.003 | 0.179 | 0.012 | 0.071 | 0.803 |
| object_slip | 0.8 | procedural | 0.890 | 1.000 | 0.049 | 0.174 | 0.012 | 0.058 | 0.758 |
| object_slip | 0.95 | learned | 0.860 | 1.000 | 0.004 | 0.177 | 0.006 | 0.075 | 0.919 |
| object_slip | 0.95 | procedural | 0.850 | 1.000 | 0.040 | 0.177 | 0.006 | 0.067 | 0.906 |
| moving_obstacle | 0.2 | learned | 0.910 | 1.000 | 0.014 | 0.158 | 0.005 | 0.060 | 0.005 |
| moving_obstacle | 0.2 | procedural | 1.000 | 1.000 | 0.215 | 0.152 | 0.000 | 0.052 | 0.090 |
| moving_obstacle | 0.5 | learned | 0.870 | 1.000 | 0.017 | 0.155 | 0.005 | 0.055 | 0.121 |
| moving_obstacle | 0.5 | procedural | 1.000 | 1.000 | 0.108 | 0.158 | 0.000 | 0.058 | 0.285 |
| moving_obstacle | 0.8 | learned | 0.825 | 1.000 | 0.026 | 0.145 | 0.010 | 0.045 | 0.636 |
| moving_obstacle | 0.8 | procedural | 0.985 | 1.000 | 0.056 | 0.150 | 0.000 | 0.047 | 0.721 |
| moving_obstacle | 0.95 | learned | 0.775 | 1.000 | 0.015 | 0.133 | 0.005 | 0.032 | 0.981 |
| moving_obstacle | 0.95 | procedural | 0.985 | 1.000 | 0.048 | 0.154 | 0.000 | 0.051 | 0.838 |
| perception_degradation | 0.2 | learned | 0.995 | 1.000 | 0.002 | 0.162 | 0.000 | 0.047 | 0.106 |
| perception_degradation | 0.2 | procedural | 1.000 | 1.000 | 0.042 | 0.162 | 0.006 | 0.053 | 0.120 |
| perception_degradation | 0.5 | learned | 0.995 | 1.000 | 0.002 | 0.172 | 0.017 | 0.067 | 0.553 |
| perception_degradation | 0.5 | procedural | 1.000 | 1.000 | 0.044 | 0.181 | 0.057 | 0.075 | 0.575 |
| perception_degradation | 0.8 | learned | 1.000 | 1.000 | 0.004 | 0.183 | 0.006 | 0.067 | 0.780 |
| perception_degradation | 0.8 | procedural | 1.000 | 1.000 | 0.042 | 0.182 | 0.006 | 0.060 | 0.750 |
| perception_degradation | 0.95 | learned | 1.000 | 1.000 | 0.005 | 0.176 | 0.000 | 0.062 | 0.760 |
| perception_degradation | 0.95 | procedural | 1.000 | 1.000 | 0.038 | 0.183 | 0.000 | 0.066 | 0.760 |
| slip_and_perception | 0.2 | learned | 0.975 | 1.000 | 0.002 | 0.178 | 0.006 | 0.068 | 0.138 |
| slip_and_perception | 0.2 | procedural | 0.985 | 0.995 | 0.035 | 0.190 | 0.000 | 0.072 | 0.228 |
| slip_and_perception | 0.5 | learned | 0.960 | 1.000 | 0.002 | 0.195 | 0.000 | 0.087 | 0.661 |
| slip_and_perception | 0.5 | procedural | 0.965 | 1.000 | 0.033 | 0.201 | 0.000 | 0.085 | 0.705 |
| slip_and_perception | 0.8 | learned | 0.875 | 1.000 | 0.004 | 0.199 | 0.006 | 0.081 | 0.869 |
| slip_and_perception | 0.8 | procedural | 0.930 | 1.000 | 0.031 | 0.205 | 0.000 | 0.086 | 0.946 |
| slip_and_perception | 0.95 | learned | 0.840 | 1.000 | 0.005 | 0.198 | 0.000 | 0.078 | 0.964 |
| slip_and_perception | 0.95 | procedural | 0.880 | 1.000 | 0.030 | 0.204 | 0.000 | 0.083 | 0.960 |

Compares the learned generator with the procedural generator at matched (event, severity). Validity/diversity/novelty do not by themselves imply usefulness for robot learning; see docs/EXPERIMENT_PROTOCOL.md for the downstream protocol.
