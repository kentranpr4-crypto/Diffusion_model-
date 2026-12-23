# Diffusion_model- · RareSimDiff

**Physics-grounded conditional diffusion for generating rare-event robot scenarios, validated and executed in MuJoCo**
(graduation project, embedded AI / robot learning).

![3D lab: the model denoises a scene, then MuJoCo physics plays it for two controllers](raresimdiff/docs/media/lab3d_all_events.gif)

*Scenarios sampled from the trained model (first valid sample per event, not cherry-picked), replayed from MuJoCo in the [3D lab viewer](raresimdiff/docs/lab3d). Left: scripted baseline. Right: residual-PPO policy. Room and robot shell are visual only.*

## Key results (one launch on an RTX 4090, 0.86 h)

| Finding | Result |
|---|---|
| Generator matches requested event severity | MAE 0.0068 vs 0.0571 for procedural sampling (~8× more precise), 92 % physically valid |
| Residual PPO vs scripted controller (held-out test) | 58.8 % → 65.1 % success (+6.3 pp, 95 % CI [+5.1, +7.4]) |
| Diffusion vs procedural rare-scenario augmentation | +0.9 pp, 95 % CI [−0.5, +2.3]: no significant difference |

Simulation only, proxy mobile manipulator (not a humanoid).

## Where to look

| Path | Content |
|---|---|
| [`raresimdiff/README.md`](raresimdiff/README.md) | **Full documentation**: inputs, architecture (7.5 M-parameter DiT, every block), diffusion process, outputs, training, results, demo videos, user guide |
| [`raresimdiff/`](raresimdiff/) | Source code, configs, tests (103), GPU bundle (`dist/`), docs |
| [`raresimdiff/docs/WORLD_MODEL.md`](raresimdiff/docs/WORLD_MODEL.md) | **RareWorld** (next stage, not trained yet): a video world model for rare robot events, checked against MuJoCo |
| [`results/campaign_6989f29631/`](results/campaign_6989f29631/) | Results of the official run: reports, trained model, PPO policies, logs |
| [`docs/ai-native/tasks/`](docs/ai-native/tasks/) | Research notes and task reports (survey, design, release audits) |

Quick start: see [`raresimdiff/README.md` §10](raresimdiff/README.md#10-user-guide).
