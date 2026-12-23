# RareSimDiff

**A physics-grounded conditional diffusion model that generates rare-event robot scenarios, validated and executed in MuJoCo.**

RareSimDiff learns the distribution of *simulation-ready scenes* (object poses, masses, frictions, obstacle trajectories, event
timing, disturbance forces, sensor degradation). Generated samples are decoded, repaired, validated, and then **simulated**. The diffusion
model never produces pixels or trajectories: all motion comes from the physics engine, which remains the authority on physical state,
contacts and labels.

![3D lab: the model denoises a scene, then MuJoCo physics plays it for two controllers](docs/media/lab3d_all_events.gif)

*Four scenarios sampled from the trained model (first valid sample of each event type, not cherry-picked). Each clip shows the denoising
steps first, then the recorded MuJoCo rollout. Left: scripted baseline controller. Right: residual-PPO policy.
Full-resolution video: [lab3d_all_events.mp4](docs/media/lab3d_all_events.mp4). Interactive version: [docs/lab3d](docs/lab3d) (section 9).*

> **Scope.** Simulation only. The robot is a **proxy mobile manipulator**, not a humanoid (no humanoid model was available).
> No sim-to-real claim is made.

---

## Contents
1. [Key results](#1-key-results)
2. [How the system works](#2-how-the-system-works)
3. [Input](#3-input)
4. [Model architecture (full specification)](#4-model-architecture-full-specification)
5. [Diffusion process](#5-diffusion-process)
6. [Output](#6-output)
7. [Training](#7-training)
8. [Results](#8-results)
9. [Demo videos](#9-demo-videos)
10. [User guide](#10-user-guide)
11. [Limitations](#11-limitations)
12. [References](#12-references)
13. [RareWorld: video world model (next stage, not trained yet)](#13-rareworld-video-world-model-next-stage-not-trained-yet)

---

## 1. Key results

One launch on a single RTX 4090 (0.86 h total), campaign `campaign_6989f29631`, diffusion run `official_ebd25f7709`.
Full report: [`../results/campaign_6989f29631/campaign/REPORT.md`](../results/campaign_6989f29631/campaign/REPORT.md).

| Finding | Number | Statistically supported? |
|---|---|---|
| Generator matches the requested severity | MAE 0.0068 vs 0.0571 for procedural sampling (~8× more precise) | measured on 3,200 samples per generator |
| Generator physical validity | 92.1 % valid (procedural: 96.3 %) | measured |
| Residual PPO vs scripted baseline (held-out TEST) | 58.8 % → 65.1 % success (+6.3 pp, 95 % CI [+5.1, +7.4]) | **yes** |
| Diffusion-generated rare scenarios vs equal-budget procedural ones (TEST, rare) | +0.9 pp, 95 % CI [−0.5, +2.3] | **no** |
| Any policy on out-of-distribution (OOD) scenes | 13.4–13.8 % for every policy | no difference |

Honest summary: the diffusion model is a precise, controllable scenario generator, but in this study the scenarios it generated did **not**
improve a downstream policy more than procedurally generated scenarios did.

---

## 2. How the system works

```mermaid
flowchart LR
    A[Procedural generator] --> B[MuJoCo simulation<br/>+ scripted baseline]
    B --> C[Dataset<br/>99,717 scenarios + labels]
    C --> D[Train RareScenarioDiT<br/>conditional diffusion]
    D --> E[Frozen checkpoint<br/>best.safetensors]
    E --> F[Conditional sampling<br/>DDIM + CFG]
    F --> G[Decode + constraint projection]
    G --> H[Geometry validation]
    H --> I[MuJoCo settle +<br/>event dry-run]
    I --> J[Accepted executable scenarios]
    J --> K[Policy training / evaluation<br/>residual PPO]
```

The project has two parts:

* **Scenario generator (diffusion).** Learns *which* physical situations to create, conditioned on the requested event type and severity.
* **Downstream study (RL).** Checks whether training a policy on generated rare scenarios helps, against equal-budget procedural scenarios.

---

## 3. Input

### 3.1 What the user asks for (conditioning)

| Condition | Type | Values | Role |
|---|---|---|---|
| `task` | categorical | `grasp_lift`, `navigate` | which robot task the scene belongs to |
| `event` | categorical | `nominal`, `object_slip`, `moving_obstacle`, `perception_degradation`, `slip_and_perception` | rare-event family |
| `severity` | float in [0, 1] | e.g. 0.85 | how hard the event should be |
| `robot_profile` | categorical | `proxy_mobile_manipulator_v0` | robot model |
| `environment_features` | 3 floats | `goal_distance` [0, 5] m, `surface_friction` [0.2, 0.9], `clutter_level` [0, 1] | scene context |
| `object_constraints` | 6 asset ids + 9-slot mask | assets: `none`, `block`, `can`, `ball`, `crate`, `bottle` | which objects/obstacles exist |

In the CLI you only give `--event-type` and `--severity`. The remaining categorical layout (task, asset ids, slot mask, environment
features) is sampled from the **training-split layouts** stored inside the checkpoint (`scenarios/prior.py`).

**Severity** is not a label typed by hand: it is a deterministic function of the physical parameters (`scenarios/severity.py`), so
it can be recomputed for any generated scene:

| Event | Severity definition (each term clipped to [0, 1]) |
|---|---|
| `object_slip` | ½ · [(1 − friction_multiplier)/0.95 + disturbance_force/12 N] |
| `perception_degradation` | mean of: noise/0.04 m, dropout/0.7, (3 − visibility)/2.2 m, ½(\|yaw err\|/5° + \|t err\|/0.0707 m) |
| `slip_and_perception` | mean of the two above |
| `moving_obstacle` | max over obstacles of mean(speed term, size term, urgency = 1 − \|t_obstacle_crosses − t_robot_arrives\|/2 s) |
| `nominal` | 0 |

### 3.2 What the diffusion model generates: a 9 × 12 scene tensor

Each scenario is a set of **9 tokens × 12 channels** (`scenarios/schema.py`):

| Token | Count | Content |
|---|---|---|
| 0 | 1 | **Global**: event schedule, disturbance, friction change, sensor degradation |
| 1–6 | 6 | **Object slots** (slot 0 = the object to grasp in `grasp_lift`) |
| 7–8 | 2 | **Dynamic obstacle slots** (6 channels used, 6 padded) |

**Global token (12 channels)**

| Channel | Unit | Bounds | Nominal |
|---|---|---|---|
| event_onset | s | 0.3 – 4.0 | 1.0 |
| event_duration | s | 0.1 – 1.5 | 0.1 |
| disturbance_force | N | 0 – 12 | 0 |
| disturbance_dir_sin, disturbance_dir_cos | – | −1 – 1 | 0, 1 |
| friction_multiplier | – | 0.05 – 1.0 | 1.0 |
| sensor_noise_std | m | 0 – 0.04 | 0 |
| occlusion_dropout_prob | – | 0 – 0.7 | 0 |
| visibility_range | m | 0.8 – 3.0 | 3.0 |
| calib_yaw_err | deg | −5 – 5 | 0 |
| calib_tx, calib_ty | m | −0.05 – 0.05 | 0 |

**Object token (12 channels)**: `x` [0.3, 5.0] m, `y` [−1.7, 1.7] m, `dz` [0, 0.03] m (drop height), rotation as the continuous
**6-D representation** (first two columns of the rotation matrix, 6 channels), `scale` [0.7, 1.4], `mass` [0.05, 1.2] kg, `friction` [0.05, 1.0].

**Obstacle token (6 channels used)**: `x0` [0.8, 4.5] m, `y0` [−2.2, 2.2] m, `vx` [−0.6, 0.6] m/s, `vy` [−1.8, 1.8] m/s,
`half_size` [0.12, 0.4] m, `delay` [0, 0.6] s.

Frame: right-handed, +x forward, +z up, origin at the robot start pose.

### 3.3 Normalisation (input to the network)

```
physical value v --(declared bounds)--> u = 2 (v - lo)/(hi - lo) - 1  in [-1, 1]
u --(statistics of the TRAIN split only)--> x = (u - mean[slot, ch]) / max(std[slot, ch], 0.05)
```
Padded channels and absent slots are set to 0 and masked everywhere (attention, loss, sampling).

---

## 4. Model architecture (full specification)

**`RareScenarioDiT`**: a conditional Diffusion Transformer (DiT, adaLN-Zero) over scene tokens. **7,524,382 parameters.**

```mermaid
flowchart TB
    X["noisy scene x_t<br/>(B, 9, 12)"] --> P["type-specific input projections<br/>global: Linear 12→256<br/>objects: Linear 12→256<br/>obstacles: Linear 6→256"]
    P --> ADD["+ slot embedding (9×256)<br/>+ asset embedding on object slots"]
    T["timestep t"] --> TE["sinusoidal 256 → MLP 256→256→256"]
    C["task, event, robot,<br/>severity, env features"] --> CE["condition encoder<br/>(embeddings + Fourier/MLP)"]
    TE --> SUM(("c = sum"))
    CE --> SUM
    ADD --> B1["DiT block × 6<br/>adaLN-Zero · 8-head self-attention · MLP 256→1024→256"]
    SUM --> B1
    B1 --> F["final LayerNorm + adaLN (shift, scale)"]
    SUM --> F
    F --> O["type-specific output heads<br/>global 256→12 · objects 256→12 · obstacles 256→6 (+pad)"]
    O --> E["predicted noise ε̂<br/>(B, 9, 12) × channel mask"]
```

### 4.1 Hyper-parameters

| Item | Value |
|---|---|
| Hidden size | 256 |
| Transformer blocks | 6 |
| Attention heads | 8 (head dim 32) |
| MLP ratio | 4 (256 → 1024 → 256, GELU tanh) |
| Normalisation | LayerNorm without affine, eps 1e-6, modulated by adaLN |
| Dropout | 0 |
| Sequence length | 9 tokens (key-padding mask for absent slots) |
| Conditioning | adaLN-Zero (shift, scale, gate for attention and MLP), zero-initialised |
| Output | ε-prediction, same shape as input, padded channels forced to 0 |

### 4.2 Blocks and parameter counts (measured from the model)

| Block | Details | Parameters |
|---|---|---|
| `in_global` | Linear(12 → 256) | 3,328 |
| `in_obj` | Linear(12 → 256), shared by the 6 object slots | 3,328 |
| `in_obs` | Linear(6 → 256), shared by the 2 obstacle slots | 1,792 |
| `slot_emb` | learned position embedding, 9 × 256 | 2,304 |
| `time_mlp` | sinusoidal(256) → Linear(256, 256) → SiLU → Linear(256, 256) | 131,584 |
| `cond` (total) | condition encoder | 141,824 |
| ├ task / event / robot embeddings | 3 / 6 / 2 rows × 256 (last row = null for CFG) | 768 / 1,536 / 512 |
| ├ asset embedding | 6 × 256, added to object tokens (never dropped) | 1,536 |
| ├ severity encoder | Fourier features sin/cos(2^k π s), k = 0..7 (16-d) → Linear(16, 256) → SiLU → Linear(256, 256) | 70,144 |
| ├ environment encoder | bounds-normalised 3-d → Linear(3, 256) → SiLU → Linear(256, 256) | 66,816 |
| └ null vectors | learned null severity + null environment (CFG) | 512 |
| `blocks` × 6 | 1,183,488 each | 7,100,928 |
| ├ attention | QKV Linear(256, 768) + output Linear(256, 256) | 263,168 |
| ├ MLP | Linear(256, 1024) → GELU → Linear(1024, 256) | 525,568 |
| └ adaLN | SiLU → Linear(256, 6 × 256), zero-init | 394,752 |
| `ada_f` | final adaLN: SiLU → Linear(256, 2 × 256), zero-init | 131,584 |
| `out_global` / `out_obj` / `out_obs` | Linear(256 → 12) / Linear(256 → 12) / Linear(256 → 6) | 3,084 / 3,084 / 1,542 |
| **Total** | | **7,524,382** |

### 4.3 One forward pass, step by step

1. **Tokenise.** `x_t` (B, 9, 12) → three type-specific linear projections → (B, 9, 256).
2. **Add identity.** + learned slot embedding (which slot) + asset embedding on object slots (which object).
3. **Build the condition vector.** `c = E_task + E_event + E_robot + MLP(Fourier(severity)) + MLP(env) + MLP(sin(t))`, size 256.
   With probability 0.1 during training (and for the unconditional branch at inference) task, event, robot, severity and
   environment are replaced by null embeddings. Slot masks and asset ids are structural and never dropped.
4. **6 × DiT block.** For each block, `(shift₁, scale₁, gate₁, shift₂, scale₂, gate₂) = Linear(SiLU(c))` and
   `h ← h + gate₁ · Attn(LN(h)·(1+scale₁) + shift₁)`, then `h ← h + gate₂ · MLP(LN(h)·(1+scale₂) + shift₂)`.
   Attention cannot look at absent slots (key-padding mask).
5. **Final layer.** `LN(h)·(1+scale) + shift` from `c`, then type-specific heads → ε̂ (B, 9, 12), multiplied by the channel mask.

---

## 5. Diffusion process

| Item | Value |
|---|---|
| Forward process | `x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε`, ε ~ N(0, I), T = 1000 |
| Noise schedule | cosine (Nichol & Dhariwal 2021): ᾱ(t) = f(t)/f(0), f(t) = cos²(((t/T) + 0.008)/1.008 · π/2), β clipped at 0.999 |
| Prediction target | ε (noise) |
| Loss | masked MSE: Σ w ⊙ (ε − ε̂)² / Σ w, w = slot mask ⊗ channel mask |
| Condition dropout | p = 0.1 (classifier-free guidance training) |
| Sampler | DDIM, 50 steps (999 → 0), η = 0 (deterministic given the seed) |
| Guidance | ε̂ = ε̂_uncond + 1.5 · (ε̂_cond − ε̂_uncond) |
| x₀ clipping | predicted x₀ is clipped to the per-channel range implied by the physical bounds, then ε is recomputed |

---

## 6. Output

### 6.1 From network output to an executable scenario

```mermaid
flowchart LR
    S["sampled x₀<br/>(9×12, normalised)"] --> D["de-normalise<br/>(unclamped, to measure repair)"]
    D --> P["constraint projection<br/>bounds · unit direction · Gram-Schmidt SO(3)<br/>tilt ≤ 0.25 rad · inactive groups → nominal<br/>overlap separation · grasp envelope · event timing"]
    P --> G["geometry validation<br/>reason codes"]
    G --> M["MuJoCo validation<br/>0.5 s settle · penetration ≤ 4 mm<br/>object speed < 0.05 m/s · event dry-run · NaN check"]
    M --> A["ACCEPTED ScenarioSpec<br/>or REJECTED + reason codes"]
```

Collisions between the robot and an obstacle are **not** rejected: they are the rare event. Initial interpenetration and numerical
instability are. A sample is also rejected if the projection had to change it too much (repair magnitude > 0.35).

### 6.2 Example of a generated scenario (from the trained model)

`object_slip`, requested severity 0.85, recomputed severity 0.847 (first valid sample; abbreviated):

```json
{
  "task": 0, "event": 1, "severity": 0.847,
  "env":  {"goal_distance": 0.0, "surface_friction": 0.69, "clutter_level": 0.2},
  "glob": {"event_onset": 1.93, "event_duration": 0.79, "disturbance_force": 10.74,
           "disturbance_dir_sin": -0.991, "disturbance_dir_cos": -0.130, "friction_multiplier": 0.24,
           "sensor_noise_std": 0.0, "occlusion_dropout_prob": 0.0, "visibility_range": 3.0,
           "calib_yaw_err": 0.0, "calib_tx": 0.0, "calib_ty": 0.0},
  "objects": [{"slot": 0, "asset_id": 2, "x": 0.746, "y": 0.119, "dz": 0.004,
               "rot": [0.231, 0.973, 0.028, -0.972, 0.232, -0.036, -0.041, -0.019, 0.999],
               "scale": 1.17, "mass": 0.419, "friction": 0.481}],
  "obstacles": [],
  "provenance": {"generator": "RareScenarioDiT", "requested_severity": 0.85}
}
```
Meaning: a can of 0.42 kg; at t = 1.93 s the contact friction drops to 24 % and a 10.7 N force pulls on it for 0.79 s.

### 6.3 Files written by the generation CLI

| File | Content |
|---|---|
| `scenarios_accepted.jsonl` | one accepted ScenarioSpec per line (+ requested severity, repair magnitude, validation) |
| `scenarios_rejected.jsonl` | rejected samples with reason codes (`OBJ_OVERLAP`, `INITIAL_PENETRATION`, `EVENT_DRYRUN_UNSTABLE`, …) |
| `summary.json` | requested / accepted / rejected counts, reject histogram, out-of-distribution warnings |
| `episodes.npz` (with `--export-episodes`) | (observation, action, reward, next_observation, terminated, truncated, scenario_id, event_type, severity, is_synthetic) |

---

## 7. Training

### 7.1 Data

| Item | Value |
|---|---|
| Source | deterministic procedural generator + MuJoCo rollouts with a scripted baseline (`data/build_dataset.py`) |
| Generated / kept | 100,000 / 99,717 (283 rejected with reason codes) |
| Splits (by **parent scene**, no leakage) | train 73,295 · val 9,325 · test 9,016 · OOD test 8,081 |
| OOD split | held-out corner recipes: heavy (0.85–1.15 kg) low-friction (0.05–0.2) targets with heavy clutter |
| Integrity | SHA-256 per file, dataset fingerprint `b570009f46e8…`, normalisation statistics from train only |

### 7.2 Optimisation (frozen configuration, training hash `2236948f…`)

| Item | Value |
|---|---|
| Optimiser | AdamW, lr 3e-4, betas (0.9, 0.99), weight decay 0.01 |
| Schedule | 1,000 warm-up steps, cosine decay to 5 % |
| Batch | 512 × 2 gradient accumulation = 1,024 |
| Steps | 30,000 (≈ 420 epochs) |
| Precision | bf16 autocast (when supported) |
| EMA | decay 0.9995; the EMA weights are evaluated and exported |
| Gradient clipping | 1.0; non-finite steps are skipped, training stops after 20 in a row |
| Checkpoint selection | best validation loss of the EMA model, evaluated every 1,000 steps |

### 7.3 Measured on the official run (RTX 4090 24 GB, 32 vCPU)

| Item | Value |
|---|---|
| Diffusion training time | 0.31 h (≈ 30,800 samples/s), peak VRAM 0.644 GB |
| Whole campaign (diffusion + pools + 15 PPO runs + evaluation) | 0.86 h, one launch, no interruption |
| Best checkpoint | step 6,000, validation EMA loss 0.2605 |
| Over-fitting | validation loss rose to 0.442 by step 28,000; best-checkpoint selection kept step 6,000 |
| Libraries actually used | Python 3.10.13, numpy 2.2.6, torch 2.14.1+cu130, mujoco 3.17.0 |

Lesson for a re-run: 6,000–8,000 steps are enough for this dataset.

---

## 8. Results

![Results overview](docs/media/results_overview.png)

### 8.1 Generator quality (4 events × 4 severities × 200 samples per generator)

| Metric | Diffusion (learned) | Procedural |
|---|---|---|
| Valid ratio | 92.1 % | 96.3 % |
| Event accuracy (event actually present) | 100 % | 99.9 % |
| Severity error (MAE) | **0.0068** | 0.0571 |
| Mean repair magnitude | 0.0019 | 0 |
| Diversity (mean pairwise L1) | 0.172 | 0.177 |
| Coverage of the feature grid | 6.9 % | 9.3 % |
| Coverage of rare grid cells | 0.63 % | 0.76 % |
| Novelty (median nearest-neighbour distance to train) | 0.064 | 0.066 |
| Memorisation rate | 4.55 % | 4.50 % |
| Simulation instability | 4.0 % | 3.6 % |

The learned generator follows the requested severity far more precisely, but covers a narrower part of the scene space.

### 8.2 Downstream: does training on generated rare scenes help a policy?

Residual PPO (action = scripted baseline + 0.3 × learned correction, decided at 10 Hz), three arms with the same budget
(1.2 M decisions each), 5 seeds each, evaluated on 3,000 held-out TEST and 3,000 OOD scenes.

| Policy | TEST all | TEST rare (sev ≥ 0.7) | OOD all | OOD rare |
|---|---|---|---|---|
| Scripted baseline | 58.8 % | 21.2 % | 13.4 % | 9.4 % |
| PPO: base data only | **65.1 %** | **26.7 %** | 13.7 % | 9.5 % |
| PPO: + procedural rare scenes | 63.9 % | 24.9 % | 13.7 % | 9.6 % |
| PPO: + diffusion rare scenes | 64.6 % | 25.7 % | 13.8 % | 9.7 % |

Interpretation:
* Residual PPO clearly beats the hand-written controller, mostly on perception-degraded scenes.
* Adding rare scenes (from either generator) did **not** help; procedural rare scenes even hurt slightly (−1.8 pp on rare TEST).
* OOD scenes are beyond what a bounded residual on top of the baseline can fix.
* A plausible explanation (not tested separately): the diffusion generator is precise but less diverse, and many rare scenes are
  outside what the residual policy can correct.

---

## 9. 3D lab and demo videos

[`docs/lab3d`](docs/lab3d) is an interactive 3D viewer (three.js, no build step). It replays recorded MuJoCo rollouts in a lab room: orbit
and zoom, scrub the timeline, compare both controllers, switch between room, close, top and robot-eye cameras. 13 scenes: the first valid
sample for each of 4 events × 3 severities, plus one scene selected to illustrate PPO. The learned policy shown is `diffusion_s0`.

```bash
cd docs/lab3d && python3 -m http.server 8000   # then open http://localhost:8000
```

| In the viewer | Where it comes from |
|---|---|
| Denoising phase | `x_t` of the generator at each of the 50 DDIM steps (sizes and far positions are limited for drawing) |
| Robot, object and trolley motion | joint values and body poses recorded from MuJoCo at 25 Hz, interpolated between samples |
| Orange arrow | the disturbance force of the scenario; for trolleys, their velocity |
| Dark arrows | normal force on each finger pad |
| Magenta ghost | the controller's own estimate of the target position, so sensing errors become visible |
| Red robot eyes | no valid target measurement at that moment (dropped frame or out of range) |
| Room, robot shell, trolley shape, labels | **decoration only**. "Collision shapes used by the physics" shows the real geometry |

| Video | What it shows | Selection |
|---|---|---|
| [lab3d_all_events.mp4](docs/media/lab3d_all_events.mp4) (GIF above) | the four severity-0.85 scenes in the 3D lab, including denoising | **first valid sample** of each event (representative) |
| [lab3d_selected_ppo_wins.mp4](docs/media/lab3d_selected_ppo_wins.mp4) | the selected perception scene below, in the 3D lab | **selected to illustrate**, not representative |
| [demo_all_events.mp4](docs/media/demo_all_events.mp4) | the same four scenes in the plain MuJoCo renderer: slip, moving obstacle, perception degradation, slip + perception | **first valid sample** of each event (representative) |
| [demo_selected_ppo_wins.mp4](docs/media/demo_selected_ppo_wins.mp4) | a perception-degraded grasp (noise 2.4 cm, 54 % dropout, 3° camera error) where PPO succeeds and the baseline fails | **selected to illustrate**, not representative |

![Selected example: PPO recovers under degraded perception](docs/media/lab3d_selected_ppo_wins.gif)

Each `demo_*` video has a `.json` next to it with every scenario parameter and outcome; the lab scenes are in
`docs/lab3d/replays.json`. In the representative clip both controllers fail the three severe grasp scenes and both succeed in the obstacle scene, which matches the statistics: the +6 pp improvement is only visible
over thousands of scenes. Perception degradation corrupts what the robot *measures*, not the image: the 3D lab draws that measured
position as a magenta ghost.

---

## 10. User guide

### 10.1 Install
```bash
git clone --branch claude/sleepy-shannon-duhe8f https://github.com/kentranpr4-crypto/Diffusion_model-.git
cd Diffusion_model-/raresimdiff
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,package,demo]"
```
Python ≥ 3.10. For the exact versions of the preparation machine use Python ≥ 3.11 and `pip install -r requirements.lock`.
Videos need an off-screen OpenGL backend (`MUJOCO_GL=egl`, usually present with an NVIDIA driver; or `libosmesa6` with `MUJOCO_GL=osmesa`).

### 10.2 Generate rare scenarios with the trained model
```bash
python -m raresimdiff.generate \
  --checkpoint ../results/campaign_6989f29631/run/export/best.safetensors \
  --event-type object_slip --severity 0.5 0.8 0.95 --num-scenarios 200 \
  --validate-physics --export-episodes --workers 4 --output generated/slip_cases
```
Options: `--event-type {nominal, object_slip, moving_obstacle, perception_degradation, slip_and_perception}`, `--severity` (one or
more values in [0, 1]), `--task {grasp_lift, navigate}`, `--ddim-steps` (default 50), `--cfg-scale` (default 1.5), `--seed`,
`--device cpu|cuda`. A warning is printed when the request lies outside the training support (for example `moving_obstacle` below
severity 0.17).

### 10.3 Render a demo video
```bash
MUJOCO_GL=egl python -m raresimdiff.evaluation.demo_video \
  --checkpoint ../results/campaign_6989f29631/run/export/best.safetensors \
  --policy ../results/campaign_6989f29631/campaign/ppo/diffusion_s0/final.pt \
  --events object_slip moving_obstacle perception_degradation slip_and_perception --out generated/demo.mp4
```
`--select ppo_wins` picks a scene where PPO beats the baseline and labels it "SELECTED TO ILLUSTRATE".

Refresh the 3D lab data (about 1 min on a CPU) and record the lab to video (needs Node.js and Playwright with Chromium):
```bash
python -m raresimdiff.evaluation.export_replay \
  --checkpoint ../results/campaign_6989f29631/run/export/best.safetensors \
  --policy ../results/campaign_6989f29631/campaign/ppo/diffusion_s0/final.pt --out docs/lab3d/replays.json
FFMPEG=$(python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())") \
  node scripts/record_lab3d.js generated/lab.mp4 object_slip-085 moving_obstacle-085
```

### 10.4 Export a policy-learning dataset from scenarios
```bash
python -m raresimdiff.policy_integration.exporters \
  --scenarios generated/slip_cases/scenarios_accepted.jsonl --policy scripted_baseline --output policy_data/slip.npz
```
Actions always come from a real controller; nothing is fabricated, and `is_expert_demo` is false.

### 10.5 Evaluate a generator against the procedural baseline
```bash
python -m raresimdiff.evaluation.evaluate --checkpoint ../results/campaign_6989f29631/run/export/best.safetensors \
  --data-dir data/raresimdiff_v1 --out generated/eval --workers 4 --n-per-condition 50
```

### 10.6 Reproduce everything on a GPU machine (one launch)
The bundle `dist/raresimdiff_gpu_bundle.tar.zst` contains the code and the dataset. See [docs/GPU_DEPLOY.md](docs/GPU_DEPLOY.md) and
[docs/CAMPAIGN.md](docs/CAMPAIGN.md).
```bash
bash run_campaign_once.sh --estimate-only   # measure the machine, no training
bash run_campaign_once.sh                   # diffusion + pools + 15 PPO runs + evaluation + report
bash run_campaign_once.sh --resume          # continue the same campaign after an interruption
```
A finished run or campaign is never overwritten.

### 10.7 Tests and quality gates
```bash
python -m pytest                                                      # 103 tests (CPU)
python -m raresimdiff.gates --stage local --data-dir data/raresimdiff_v1   # gates G0–G5
```
`data/raresimdiff_v1` is not in git; extract it from the bundle in `dist/` or rebuild it with `scripts/build_dataset.sh`.

### 10.8 Repository layout
```
src/raresimdiff/
  scenarios/       schema (variables, units, bounds), codec, severity, procedural generator, layout prior
  simulation/      MuJoCo backend, event injection, perception model, scripted baseline
  validation/      constraint projection, geometry checks, reason codes, validation pipeline
  data/            dataset build, loading, integrity checks, parent-level splits
  diffusion/       cosine schedule, masked ε-loss, DDIM sampler with classifier-free guidance
  models/          RareScenarioDiT, condition encoder
  training/        trainer, checkpoints, EMA, export, GPU preflight, official-run orchestration
  evaluation/      generator metrics, learned-vs-procedural evaluation, demo videos
  rl/              residual environment, vectorised env, PPO, scenario pools, policy evaluation
  policy_integration/  dataset exporters, Gym-style env, policy metrics, learner interfaces
  worldmodel/      RareWorld: rollouts, video data, causal video DiT, step skipping, physics audit, one-launch runner
  campaign.py      one-shot campaign orchestrator
configs/  scripts/  tests/  docs/
```

---

## 11. Limitations

* **Proxy robot, not a humanoid.** A mobile base + reach/lift arm + two-finger gripper. `simulation/base.py` is the interface for a humanoid MuJoCo or Isaac backend.
* **Simulation only.** No real-robot evidence; no sim-to-real claim.
* **Discrete layouts are reused** from the training split; only the continuous parameters are generated.
* **Labels and baselines** come from a scripted controller, not expert demonstrations.
* **Evaluation bias.** Held-out scenes come from the procedural generator family, which favours the procedural arm on TEST.
* **Library versions** of the official run differ from `requirements.lock` (see §7.3); attention backward on GPU was non-deterministic.

## 12. References

* J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
* J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021.
* A. Nichol, P. Dhariwal. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021 (cosine schedule).
* J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* 2022.
* W. Peebles, S. Xie. *Scalable Diffusion Models with Transformers (DiT).* ICCV 2023.
* Y. Zhou et al. *On the Continuity of Rotation Representations in Neural Networks.* CVPR 2019 (6-D rotations).
* J. Schulman et al. *Proximal Policy Optimization Algorithms.* 2017.
* T. Silver et al. *Residual Policy Learning.* 2018; T. Johannink et al. *Residual Reinforcement Learning for Robot Control.* ICRA 2019.
* MuJoCo physics engine (DeepMind).

## 13. RareWorld: video world model (next stage, not trained yet)

RareWorld predicts the *video* that follows from one start frame, the robot commands and (optionally) the event signal. It is trained on
rendered MuJoCo episodes of 14,000 scenarios (10 situations, videos still being rendered), and its videos are scored against the MuJoCo state: does the object fall when it should,
does the robot follow the commands, and do step-skipping accelerators (DiCache, WorldCache, as studied by RoboWorM) keep the rare physics right?

Two applications are evaluated with the same network: a **runtime monitor** (does the camera show what the commands should have caused?) and
**command choice** (imagine the outcome of five commands, execute the safest useful one).

Code, data pipeline and tests are complete; **there are no quality results yet**, because the single GPU run has not been started.
Design, data, metrics and the commands for the run: [`docs/WORLD_MODEL.md`](docs/WORLD_MODEL.md).
