# One-shot campaign: the whole project in ONE GPU-machine launch

```bash
bash run_campaign_once.sh --estimate-only   # measure this machine + time estimate (no training)
bash run_campaign_once.sh                   # THE launch (all stages below)
bash run_campaign_once.sh --resume          # continue the SAME campaign after an interruption
```

One launch = one campaign directory `campaigns/campaign_<hash>/`. It is resumable per stage and is never overwritten.
The diffusion stage reuses the already-approved official configuration (training hash `2236948f…`, dataset `b570009f…`),
so `run_gpu_once.sh` and `run_campaign_once.sh` train the *same* diffusion run (`runs/official_ebd25f7709/`).

## Stages

| # | Stage | What it does | Device |
|---|---|---|---|
| 1 | `diffusion` | trains RareScenarioDiT (30,000 steps), then evaluates learned vs procedural generator | GPU + CPU (MuJoCo) |
| 2 | `pools` | builds the training/evaluation scenario pools (below); both extra pools pass the **same** validator | GPU (sampling) + CPU |
| 3 | `ppo` | residual-PPO policies: 3 arms × 5 seeds = 15 runs, equal budget | CPU (sim) + GPU (updates) |
| 4 | `policy_eval` | deterministic evaluation of 15 policies + the scripted baseline on held-out sets | CPU |
| 5 | `report` | `REPORT.md/json` (95 % hierarchical-bootstrap CIs, paired differences) + `CV_SUMMARY.md` | CPU |

## Downstream study design (answers: "do diffusion-generated rare scenarios help a robot policy?")

* **Policy:** residual PPO on top of the scripted baseline. Action = baseline(obs) + 0.3 × clip(u) (grip 0.5 ×), with the residual decided at 10 Hz
  and held over 5 control steps (50 Hz). Observation = 28-d sensor vector + the 6-d baseline action. PPO is implemented in `rl/ppo.py`
  (no external RL library).
* **Pools:** `base` = all 73,295 TRAIN scenarios. `proc_extra` / `diff_extra` = 20,000 rare scenarios each, generated for the
  **identical** list of (event, severity ∈ [0.6, 1.0]) requests, validated by the same geometry + MuJoCo pipeline.
* **Arms (equal budget of 1.2 M decisions = 6 M control steps each):**
  `base_only` (100 % base) · `procedural` (50 % base + 50 % proc_extra) · `diffusion` (50 % base + 50 % diff_extra). Five seeds each.
* **Evaluation:** 3,000 held-out TEST scenarios + 3,000 OOD scenarios (parents never seen in training), deterministic policy, fixed
  perception seeds; "rare" subset = severity ≥ 0.7. Metrics: task completion, failure by event family, contact/collision
  violations, recovery success, nominal regression, success by severity bin.
* **Statistics:** hierarchical bootstrap (seeds, then scenarios) for each arm; paired-over-scenarios bootstrap for differences.
  An effect is claimed only if its 95 % CI excludes 0.
* **Known bias:** the evaluation scenarios come from the procedural generator family, which favours the `procedural` arm on TEST;
  the OOD set reduces but does not remove this bias. Reported as a limitation.

## Design decisions made from CPU pilots (measured, 1 seed, 600 k decisions, 4 CPU cores)

| Pilot | Change | Held-out TEST result vs scripted baseline (800 scenarios) |
|---|---|---|
| 1 | i.i.d. 50 Hz exploration, std 0.37 | training success fell to ~17 % (baseline ~52 %): noise destroyed grasping (grasp success 42 % → 3 % with noise only) |
| 2 | residual held at 10 Hz, init std 0.08 | overall 59.3 % vs 59.9 %; severity 0.75–1: 23.7 % vs 17.7 % |
| 3 | + contact and residual-magnitude penalties (training reward only) | overall 60.5 % vs 59.9 %; severity 0.75–1: 25.3 % vs 17.7 %; perception events 64.5 % vs 49.3 %; **regressions:** severity 0–0.25: 88.7 % vs 96.1 %, nominal 98.7 % vs 100 %, violations 21 % vs 13 % |

Pilots are single-seed and not evidence for the final claims; they only justified the configuration. No further tuning was done, to avoid
fitting the method to the evaluation set.

## Time estimate (ESTIMATED; RTX 4090)

The GPU only matters for stage 1 (and slightly for stage 2); stages 3–4 are bound by **CPU cores** (MuJoCo simulation).
Measured on the preparation machine (4 cores, 3 workers): PPO 1,336 decisions/s, evaluation rollouts 1,408 decisions/s, validation 61
scenarios/s, mean episode 39.7 decisions → downstream stages ≈ 4.9 h on that machine.

Extrapolation to the GPU machine assumes workers = cores − 1 and 80 % parallel efficiency (not measured):

| CPU cores on the GPU machine | diffusion train (GPU) | generator eval | pools | 15 PPO runs | policy eval | **total** |
|---|---|---|---|---|---|---|
| 8 | 0.25–0.5 h | ~0.03 h | ~0.13 h | ~2.0 h | ~0.45 h | **≈ 2.9–3.1 h** |
| 16 | 0.25–0.5 h | ~0.02 h | ~0.06 h | ~0.9 h | ~0.2 h | **≈ 1.5–1.8 h** |
| 24 | 0.25–0.5 h | ~0.01 h | ~0.04 h | ~0.6 h | ~0.15 h | **≈ 1.1–1.3 h** |
| reference: 4-core preparation machine, no GPU | ~8 h (CPU) | 0.06 h | 0.24 h | 3.7 h | 0.84 h | ≈ 13 h |

Diffusion training on the 4090 is an arithmetic estimate (7.5 M parameters, 60,000 micro-batches of 512, ~15–30 ms each); the
preflight probe replaces it with a measured value. VRAM need is ESTIMATED at 1–3 GB for diffusion and < 1 GB for PPO, so a 24 GB RTX 4090
(or a 32 GB card such as the RTX 5090) is far from the limit. `--estimate-only` prints the measured estimate for the actual machine;
the campaign refuses to start if it exceeds `campaign.max_hours` (30 h).

## Outputs used for the CV / thesis

`campaigns/<id>/REPORT.md` (tables with CIs), `REPORT.json`, `CV_SUMMARY.md` (CV bullets filled with the measured numbers and their CIs,
including a statement when there is **no** significant difference), `ppo/<arm>_s<seed>/train.jsonl` (learning curves),
`runs/official_ebd25f7709/evaluation/evaluation_report.md` (generator quality).
