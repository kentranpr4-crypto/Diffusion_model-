# RareWorld: a video world model for rare robot events

RareSimDiff generates rare *scenarios*. RareWorld generates the *video* of what happens next: from one start frame, the robot commands and
(optionally) the event signal, it predicts the following frames of the lab, 384 x 224 at 12.5 fps. It is trained on renders of the project's own
MuJoCo episodes, so every generated frame can be checked against the true physical state.

**Status: code, data and tests are complete; the network has not been trained yet.** This document contains no quality results.

## 1. Question

1. Does the generated video follow the commands and get rare physics right (a slipping object falls, a trolley crosses)?
2. How much of that needs the event signal, and how much can be read from the start frame and the commands alone?
3. Step-skipping accelerators (DiCache, WorldCache) are normally judged by image quality. Do they still keep the *rare* physics right?

Question 3 follows RoboWorM (VinUni CAIR, <https://github.com/cair-vinuni/roboworm>), which measures accelerators on robot world models. Here the
simulator truth is known, so the object itself can be checked as well, not only the robot.

## 2. Data

| Item | Value |
|---|---|
| Scenarios | 2,800 from the trained RareSimDiff generator, validated in MuJoCo |
| Clips | 5,600 = two per scenario: same start frame, different commands (policy or scripted baseline, and an explorer with random offsets) |
| Frames | 384,384 at 384 x 224, 12.5 fps (one frame = 4 control steps of 20 ms); about 8.5 h of video |
| Split | by scenario: train 5,042, val 210, test 348 clips |
| Outcomes | success 3,041, object dropped 1,259, grasp failed 861, trolley collision 431, timeout 8 |
| Conditioning per frame | 24 numbers (4 x 6 robot commands) and 7 event numbers (loss of friction, pull force, trolley velocities) |
| Renderer | the 3D lab of this repository (`docs/lab3d`), fixed camera per clip, random side, height, distance and light |

Build it again (CPU only; about 7 minutes, then about 3.5 hours for the video on 4 cores):

```bash
python -m raresimdiff.worldmodel.rollouts --checkpoint ../results/campaign_6989f29631/run/export/best.safetensors --policy ../results/campaign_6989f29631/campaign/ppo/diffusion_s0/final.pt --out data/worldmodel_v1 --workers 4
```

```bash
FFMPEG=$(python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())") node scripts/render_worldmodel_data.js data/worldmodel_v1 --workers 4
```

## 3. Model

| Part | Choice | Reason |
|---|---|---|
| Frame autoencoder | TAEF1 (pretrained, 16 channels, 8x smaller), decoder fine-tuned on lab frames | small and fast; most of the budget goes to dynamics |
| Network | causal video DiT, 54.3 M parameters: 12 blocks, width 512, 8 heads, 336 tokens per frame | fits one 24 GB GPU |
| Attention | inside a frame, then causal over time per patch | a frame never sees the future; past frames become a key/value cache |
| Objective | rectified flow; half of the windows with one noise level per frame (diffusion forcing), half as "clean history, noisy future" | long roll-outs without collapse |
| Memory | frame 0 of the clip always stays in context | the static room cannot drift |
| Events | withheld in 25 % of the training windows | one training run gives both "with events" and "commands only" |
| Generation | 4 frames at a time, 20 steps | runs for as long as commands arrive |

The evaluated weights are the EMA weights with the lowest validation loss, not the last ones.

## 4. Evaluation (written automatically to `runs/rareworld_*/evaluation/REPORT.md`)

- A keypoint reader (a small CNN trained on rendered clips only) finds 8 robot points, the object and the trolleys in every frame. The same reader is
  applied to the real test clips; that row is the measurement floor.
- Depth is not guessed. The camera is known, so the 7 joint positions of the robot are solved from the 8 pixels, and trolleys are placed on the floor.
- Robot: position error, plus two checks after KIVA (RoboWorM) with thresholds at the 95th percentile of real validation clips: `shape` (how far the
  points are from any possible robot pose) and `jerk`.
- Object: distance to the MuJoCo position in the image plane, in mm, and whether it ends where it should (within 10 cm, or hidden behind the bench in both).
- Baselines: a frozen first frame; commands only; fewer sampler steps.
- DiCache and WorldCache: settings are chosen on validation clips, then compared once on test clips at batch 1, with intervals over scenarios.

## 5. Train on the rented GPU (one launch)

Machine: RTX 4090 24 GB, at least 8 CPU cores, 16 GB RAM (32 GB is better), 30 GB free disk.

Get the videos (about 0.6 GB, kept on the separate branch `wm-data` so that the code branch stays small), from the repository root:

```bash
git clone --depth 1 --branch wm-data https://github.com/kentranpr4-crypto/Diffusion_model-.git raresimdiff/data/worldmodel_v1
```

Check and measure only; this trains nothing and prints the finish time for that machine:

```bash
bash run_worldmodel_once.sh --estimate-only
```

The single run:

```bash
tmux new -s wm 'bash run_worldmodel_once.sh 2>&1 | tee worldmodel.log'
```

After an interruption:

```bash
bash run_worldmodel_once.sh --resume
```

Before the machine is deleted, copy everything except the large working files (`store/`, about 8 GB, and `ckpt/`, about 1 GB):

```bash
tar -czf ~/rareworld_results.tar.gz --exclude=store --exclude=ckpt -C runs $(ls runs | grep rareworld_)
```

Watch `runs/rareworld_*/previews/*.mp4` while it trains: every 5,000 steps it writes the same validation scenes next to the MuJoCo render.

The launcher measures seconds per step on that GPU and turns the budget `train.hours` (10 h) into a fixed number of steps, at most 80,000. It stops
before training if fewer than 20,000 steps would fit. A finished run is never overwritten; nothing is retrained automatically.

## 6. Limits

- The world is one simulated lab with one proxy robot. Nothing here shows transfer to real cameras or real robots.
- Object keypoints are inferred by a network; when the hand hides the object, its position is an estimate.
- Forces and friction are given as inputs in the "with events" mode; the model predicts their visible consequences, it does not measure them.

## 7. Third-party parts

| Part | Source | Licence |
|---|---|---|
| TAEF1 weights and layer layout (`assets/taef1`) | github.com/madebyollin/taesd | MIT |
| DiCache and WorldCache logic (`worldmodel/cache.py`), re-implemented | RoboWorM adapters | Apache-2.0 |
| Segment-wise robot checks (`worldmodel/audit.py`), re-implemented and adapted | KIVA / kinescore in RoboWorM | MIT |
