# Campaign report `campaign_6989f29631`

Success rate (mean over seeds and scenarios) with 95 % hierarchical-bootstrap CI.

| policy | TEST all | TEST rare | OOD all | OOD rare |
|---|---|---|---|---|
| scripted_baseline | 58.8% [57.1, 60.6] | 21.2% [18.5, 23.9] | 13.4% [12.3, 14.7] | 9.4% [8.2, 10.6] |
| base_only | 65.1% [63.3, 66.9] | 26.7% [23.7, 29.6] | 13.7% [12.5, 14.9] | 9.5% [8.4, 10.6] |
| procedural | 63.9% [62.1, 65.8] | 24.9% [21.9, 27.8] | 13.7% [12.5, 15.0] | 9.6% [8.5, 10.7] |
| diffusion | 64.6% [62.9, 66.2] | 25.7% [22.8, 28.6] | 13.8% [12.6, 15.0] | 9.7% [8.6, 10.8] |

## Paired differences (A - B), percentage points, 95 % CI, P(diff <= 0)

| comparison | set | subset | diff | CI | P(<=0) |
|---|---|---|---|---|---|
| diffusion-vs-procedural | eval_test | all | +0.6 | [-0.4, +1.9] | 0.160 |
| diffusion-vs-procedural | eval_test | rare | +0.9 | [-0.5, +2.3] | 0.116 |
| procedural-vs-base_only | eval_test | all | -1.2 | [-2.5, +0.0] | 0.972 |
| procedural-vs-base_only | eval_test | rare | -1.8 | [-3.4, -0.2] | 0.988 |
| diffusion-vs-base_only | eval_test | all | -0.5 | [-1.5, +0.3] | 0.893 |
| diffusion-vs-base_only | eval_test | rare | -0.9 | [-2.2, +0.3] | 0.936 |
| base_only-vs-scripted_baseline | eval_test | all | +6.3 | [+5.1, +7.4] | 0.000 |
| base_only-vs-scripted_baseline | eval_test | rare | +5.4 | [+3.9, +7.2] | 0.000 |
| diffusion-vs-procedural | eval_ood | all | +0.0 | [-0.3, +0.4] | 0.404 |
| diffusion-vs-procedural | eval_ood | rare | +0.1 | [-0.2, +0.6] | 0.229 |
| procedural-vs-base_only | eval_ood | all | +0.1 | [-0.4, +0.4] | 0.411 |
| procedural-vs-base_only | eval_ood | rare | +0.0 | [-0.3, +0.4] | 0.410 |
| diffusion-vs-base_only | eval_ood | all | +0.1 | [-0.3, +0.5] | 0.308 |
| diffusion-vs-base_only | eval_ood | rare | +0.2 | [-0.2, +0.6] | 0.166 |
| base_only-vs-scripted_baseline | eval_ood | all | +0.2 | [-0.1, +0.6] | 0.111 |
| base_only-vs-scripted_baseline | eval_ood | rare | +0.1 | [-0.2, +0.6] | 0.239 |

## Stage timing (hours, measured)

| stage | h |
|---|---|
| diffusion | 0.312 |
| pools | 0.025 |
| ppo | 0.41 |
| policy_eval | 0.109 |
| report | 0.001 |

Reading rule: a difference is reported as an effect only if its 95 % CI excludes 0. All results are simulation-only (proxy robot, scripted-baseline-relative residual policies); no sim-to-real claim.

## Run environment and deviations (addendum written by the operator, not generated)

* Machine: NVIDIA GeForce RTX 4090 24 GB (driver 610.57.04), 32 CPU cores, 108 GB RAM.
* **Library versions actually used: Python 3.10.13, numpy 2.2.6, torch 2.14.1+cu130, mujoco 3.17.0** (also PyYAML 6.0.5, safetensors 0.8.0).
  The pinned `requirements.lock` (numpy 2.5.3, MuJoCo 4.0.1) could not be installed because it requires Python >= 3.11; the launcher fell back
  to an unpinned install. Before training, `tests/physics` + `tests/unit` passed with this environment (30/30).
* Measured diffusion throughput ≈ 30,800 samples/s (peak VRAM 0.644 GB); the preflight probe had estimated 1.96 h, actual 0.31 h.
* PyTorch warned that memory-efficient attention backward is non-deterministic, so a re-run with the same seed is not bit-identical.
* Diffusion `best_val` was reached at step 6000 (0.2605) and did not improve through step 30,000.
* No interruption, no error, no config or code change; campaign ran start-to-finish in one launch (~0.86 h total).
