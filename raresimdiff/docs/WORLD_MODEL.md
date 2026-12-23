# RareWorld: a video world model for rare robot events

RareSimDiff generates rare *scenarios*. RareWorld generates the *video* of what happens next: from one start frame, the robot commands and
(optionally) the event signal, it predicts the following frames of the lab, 384 x 224 at 12.5 fps. It is trained on renders of the project's own
MuJoCo episodes, so every generated frame can be checked against the true physical state.

**Status: code, tests and the dataset (all 28,000 videos) are complete, the network has not been trained yet.** This document contains no quality results.

## 1. Question

1. Does the generated video follow the commands and get rare physics right (a slipping object falls, a trolley crosses)?
2. How much of that needs the event signal, and how much can be read from the start frame and the commands alone?
3. Step-skipping accelerators (DiCache, WorldCache) are normally judged by image quality. Do they still keep the *rare* physics right?

Question 3 follows RoboWorM (VinUni CAIR, <https://github.com/cair-vinuni/roboworm>), which measures accelerators on robot world models. Here the
simulator truth is known, so the object itself can be checked as well, not only the robot.

## 2. Data

| Item | Value |
|---|---|
| Scenarios | 14,000; layouts from the trained RareSimDiff generator, everything simulated in MuJoCo |
| Clips | 28,000 = two per scenario: same start frame, different commands (policy or scripted baseline, and an explorer with random offsets) |
| Frames | 2,037,242 at 384 x 224, 12.5 fps (one frame = 4 control steps of 20 ms); about 45 h of video |
| Split | by scenario, never by clip: train 26,892, val 410, test 698 clips; 0 scenarios in two splits |
| Outcomes | success 16,455, object dropped 4,282, grasp failed 3,669, collision 3,458, timeout 136 |
| Conditioning per frame | 24 numbers (4 x 6 robot commands) and 15 event numbers (loss of friction, pull force, velocities of moving obstacles, loss of traction, sideways and turning force, command delay, stuck joint) |
| Renderer | the 3D lab of this repository (`docs/lab3d`), fixed camera per clip, random side, height, distance and light |

| Situation | Scenarios | Event comes from |
|---|---:|---|
| `nominal` | 1,940 | diffusion model |
| `object_slip` | 2,340 | diffusion model |
| `moving_obstacle` | 2,560 | diffusion model |
| `perception_degradation` | 800 | diffusion model |
| `slip_and_perception` | 1,360 | diffusion model |
| `person_crossing`, `door_closing`, `wet_floor`, `command_delay`, `joint_stuck` | 1,000 each | rules, layout from the diffusion model |

Two things to know about this data. In 23 training clips the episode ends before the event starts, so they show normal motion under an event label.
And 13 of the 349 test scenarios have a very similar training scenario (parameter distance below 0.1; the median is about 0.6): almost all of them are
empty corridors, where only the length and the floor friction can differ. Camera, light and commands still differ.

The five new events are **not** produced by the diffusion model, which was never trained on them. Their scenes are generated layouts; the event is
drawn from the rules in `worldmodel/rare_events.py` and acts through MuJoCo:

- `person_crossing`: a person walks across the corridor, may stop in the middle or turn back, and stops when touched
- `door_closing`: a sliding glass door closes the corridor, waits, opens again, and reverses when it touches the robot
- `wet_floor`: inside a puddle the wheels keep 2 to 25 % of their traction; the drain slope pulls sideways and uneven grip turns the base
- `command_delay`: from some moment on, commands reach the motors 0.12 to 0.8 s late; nothing in the picture shows it
- `joint_stuck`: wheels, arm reach, arm lift or gripper stop following commands, for a while or for good

Shards 000-111 hold the first 2,800 scenarios with their own validation and test split. The later shards add training scenarios for the known
events, and training, validation and test scenarios for the new ones.

Build it again (CPU only; about 1 hour for the physics, then about 17 hours for the video on 4 cores):

```bash
python -m raresimdiff.worldmodel.rollouts --checkpoint ../results/campaign_6989f29631/run/export/best.safetensors --policy ../results/campaign_6989f29631/campaign/ppo/diffusion_s0/final.pt --out data/worldmodel_v1 --workers 4
```

```bash
python -m raresimdiff.worldmodel.rollouts --extend --checkpoint ../results/campaign_6989f29631/run/export/best.safetensors --policy ../results/campaign_6989f29631/campaign/ppo/diffusion_s0/final.pt --out data/worldmodel_v1 --workers 4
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

```text
 first frame + past frames (384 x 224 RGB)
        | TAEF1 encoder, frozen, 1.2 M parameters
 latent 16 x 28 x 48 per frame
        | rectified flow: z_t = (1 - t) z + t noise, one noise level t per frame
        | patch 2 x 2 -> linear 64 -> 512
 336 tokens per frame (14 x 24), 512 channels                 per frame:  t        commands 24     events 15 + "withheld" flag
        |                                                               sinusoid 256    MLP            MLP
        |                                                                  MLP            |              |        + anchor vector (frame 0)
        |                                                                   +-------------+------- sum --+ = c (512)
        |                                                                                     | SiLU, linear -> 9 x 512, shared by all blocks
 12 x block  <--------------------------- shift, scale, gate for each of the three parts -----+ + own table per block
   | spatial attention    336 tokens of one frame, 8 heads x 64, 2D rotary positions, normalised queries and keys
   | temporal attention   one patch position over all earlier frames, causal, rotary positions, key/value cache
   | MLP                  512 -> 2048 -> 512, GELU
        | norm, shift and scale from c, linear 512 -> 64, unpatch
 velocity 16 x 28 x 48 per frame (noise - clean)
        | 20 Euler steps, 4 frames at once; context = frame 0 + the last 11 frames
 clean latents of the next 4 frames
        | TAEF1 decoder, fine-tuned on lab frames, 1.2 M parameters
 RGB video, 12.5 fps
```

| Parameters | Count |
|---|---:|
| Spatial attention, 12 blocks | 12.6 M |
| Temporal attention, 12 blocks | 12.6 M |
| MLP, 12 blocks | 25.2 M |
| Conditioning (noise level, commands, events, modulation) | 3.9 M |
| Input and output layers | 0.07 M |
| **Total** | **54.3 M** |

The evaluated weights are the EMA weights with the lowest validation loss, not the last ones.

## 4. Evaluation (written automatically to `runs/rareworld_*/evaluation/REPORT.md`)

- A keypoint reader (a small CNN trained on rendered clips only) finds 8 robot points, the object and the trolleys in every frame. The same reader is
  applied to the real test clips; that row is the measurement floor.
- Depth is not guessed. The camera is known, so the 7 joint positions of the robot are solved from the 8 pixels, and trolleys are placed on the floor.
- Robot: position error, plus two checks after KIVA (RoboWorM) with thresholds at the 95th percentile of real validation clips: `shape` (how far the
  points are from any possible robot pose) and `jerk`.
- Object: distance to the MuJoCo position in the image plane, in mm, and whether it ends where it should (within 10 cm, or hidden behind the bench in both).
- All scores are also listed per event, so weak events cannot hide in the average.
- Baselines: a frozen first frame; commands only; fewer sampler steps.
- DiCache and WorldCache: settings are chosen on validation clips, then compared once on test clips at batch 1, with intervals over scenarios.

### 4.1 Application 1: a runtime monitor (`worldmodel/monitor.py`)

Does the camera show what the commands should have caused? Every 4 frames the model predicts the next 4 from the real past and the commands alone
(event signals withheld). Large differences raise an alarm. Thresholds come from normal validation clips, for about 5 % false alarms per clip.

| Compared with | What it stands for |
|---|---|
| frame change | the same score without a model: the last seen frame should stay |
| encoders | residuals of a linear joint-response model fitted on normal clips; the wheel encoder is emulated and reports the commanded motion inside a puddle |
| true robot pose | the same residuals with the exact base pose, as ideal external localisation would give |
| world model + encoders | alarm if one of the two alarms, each with half of the false alarm budget |

Reported per event: share detected, delay after the onset, AUROC. Encoders are expected to be hard to beat on delayed commands and jams; the open
question is what the camera adds for a lost object and a sliding base. A second row with 4 sampler steps shows what an embedded board could afford.

### 4.2 Application 2: choosing a command by imagining its outcome (`worldmodel/choose.py`)

0.4 s after a trolley, person or door starts to move, the model imagines 1.9 s for each of five commands (go, slow, stop, left, right). The keypoint
reader turns the imagined videos into positions, and the best imagined compromise of progress and safety is chosen. MuJoCo then executes **every**
candidate from the same state, so the true result of each choice is known. Compared with always go, always stop, constant-velocity extrapolation of
the obstacle, the reactive scripted controller, and the best candidate in hindsight.

Both applications use the one trained network; nothing is trained for them. They are offline tests in simulation. On a robot, such a monitor may only
add warnings; it does not replace certified obstacle detection or an emergency stop.

## 5. Train on the rented GPU (one launch)

Machine: RTX 4090 24 GB, at least 8 CPU cores, 16 GB RAM (32 GB is better), a 100 GB NVMe disk. The launcher asks for 75 GB
free after the dataset and the Python packages are installed; the encoded frames need about 44 GB.

Get the code, then the videos (2.6 GB, kept on the separate branch `wm-data` so that the code branch stays small; the clone needs twice that on disk):

```bash
git clone --depth 1 https://github.com/kentranpr4-crypto/Diffusion_model-.git
```

```bash
cd Diffusion_model-
```

```bash
git clone --depth 1 --branch wm-data https://github.com/kentranpr4-crypto/Diffusion_model-.git raresimdiff/data/worldmodel_v1
```

```bash
cd raresimdiff
```

Check and measure only; this verifies the checksums of the dataset, trains nothing and prints the finish time for that machine:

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

Before the machine is deleted, copy everything except the large working files (`store/`, about 44 GB, and `ckpt/`, about 1 GB):

```bash
tar -czf ~/rareworld_results.tar.gz --exclude=store --exclude=ckpt -C runs $(ls runs | grep rareworld_)
```

Watch `runs/rareworld_*/previews/*.mp4` while it trains: every 5,000 steps it writes the same validation scenes next to the MuJoCo render.

The launcher measures seconds per step on that GPU and turns the budget `train.hours` (10 h) into a fixed number of steps, at most 80,000. It stops
before training if fewer than 20,000 steps would fit. A finished run is never overwritten; nothing is retrained automatically.

## 6. Limits

- The new events follow hand-written rules and simple physics: the person is a cylinder that walks in a straight line and does not avoid the robot,
  and a wet floor is a change of motor gain, damping and side force.
- The world is one simulated lab with one proxy robot. Nothing here shows transfer to real cameras or real robots.
- Object keypoints are inferred by a network; when the hand hides the object, its position is an estimate.
- Forces and friction are given as inputs in the "with events" mode; the model predicts their visible consequences, it does not measure them.

## 7. Third-party parts

| Part | Source | Licence |
|---|---|---|
| TAEF1 weights and layer layout (`assets/taef1`) | github.com/madebyollin/taesd | MIT |
| DiCache and WorldCache logic (`worldmodel/cache.py`), re-implemented | RoboWorM adapters | Apache-2.0 |
| Segment-wise robot checks (`worldmodel/audit.py`), re-implemented and adapted | KIVA / kinescore in RoboWorM | MIT |
