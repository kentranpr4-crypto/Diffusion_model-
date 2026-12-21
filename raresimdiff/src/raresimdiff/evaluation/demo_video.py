"""Demo video: scenarios sampled from a TRAINED RareScenarioDiT, simulated in MuJoCo, scripted baseline (left) vs residual PPO (right).

The diffusion model generates scenario parameters; all motion in the video comes from the physics simulation.

    MUJOCO_GL=egl python -m raresimdiff.evaluation.demo_video \
        --checkpoint results/campaign_6989f29631/run/export/best.safetensors \
        --policy results/campaign_6989f29631/campaign/ppo/diffusion_s0/final.pt --out demo.mp4

Selection is honest by default (`--select first`: first valid sample). `--select ppo_wins` picks the first valid sample where
PPO succeeds and the baseline fails and marks the clip "SELECTED TO ILLUSTRATE"; such clips are not representative.
Needs: imageio, imageio-ffmpeg, pillow (`pip install -e ".[demo]"`) and an offscreen OpenGL backend (MUJOCO_GL=egl or osmesa).
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
if os.environ["MUJOCO_GL"] in ("egl", "osmesa"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np

from ..scenarios import schema as S

W, H = 480, 352


def camera(spec: S.ScenarioSpec):
    import mujoco
    cam = mujoco.MjvCamera()
    if spec.task == 0:
        t = next(o for o in spec.objects if o.slot == 0)
        cam.lookat[:] = [t.x - 0.1, t.y, 0.6]
        cam.distance, cam.azimuth, cam.elevation = 1.05, 150, -22
    else:
        g = spec.env["goal_distance"]
        cam.lookat[:] = [g / 2, 0.0, 0.2]
        cam.distance, cam.azimuth, cam.elevation = g * 1.15 + 1.5, 270, -50
    return cam


def rollout(spec: S.ScenarioSpec, policy=None, render: bool = True, frame_every: int = 2) -> Tuple[List[np.ndarray], bool, str]:
    """Run one episode. policy=(agent, rms, cfg) for residual PPO, None for the scripted baseline (zero residual).
    Returns (frames at 50/frame_every Hz, success, termination reason)."""
    import mujoco
    import torch
    from ..rl.env import DEFAULT_ACTION_REPEAT, DEFAULT_RESIDUAL_SCALE, ResidualScenarioEnv
    from ..rl.pools import pool_from_specs
    scale = np.asarray(policy[2]["residual_scale"] if policy else DEFAULT_RESIDUAL_SCALE)
    repeat = int(policy[2]["action_repeat"] if policy else DEFAULT_ACTION_REPEAT)
    env = ResidualScenarioEnv({"x": pool_from_specs([spec])}, {"x": 1.0}, seed=0, residual_scale=scale, action_repeat=repeat)
    o = env.reset_with(spec, "demo")
    rend = cam = None
    if render:
        env.backend.model.vis.headlight.ambient[:] = 0.45
        env.backend.model.vis.headlight.diffuse[:] = 0.75
        rend, cam = mujoco.Renderer(env.backend.model, H, W), camera(spec)
    frames, k, done = [], 0, False
    while not done:
        if policy is None:
            u = np.zeros(6)
        else:
            agent, rms, _ = policy
            with torch.no_grad():
                u = agent.mean_action(torch.from_numpy(rms.normalize(o[None]))).numpy()[0]
        r = np.clip(u, -1, 1) * scale
        for _ in range(repeat):  # same semantics as ResidualScenarioEnv.step, with a frame hook
            obs, _, te, tr, _ = env.backend.step(np.clip(env.base_action + r, -1, 1))
            o = env._policy_obs(obs)
            k += 1
            if render and k % frame_every == 0:
                rend.update_scene(env.backend.data, camera=cam)
                frames.append(rend.render().copy())
            if te or tr:
                done = True
                break
    m = env.backend.get_metrics()
    if rend is not None:
        rend.close()
    return frames, bool(m["success"]), str(m["termination_reason"])


def _label(img, lines, colors, font):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 22 * len(lines) + 6], fill=(255, 255, 255))
    for i, (t, c) in enumerate(zip(lines, colors)):
        d.text((8, 4 + 22 * i), t, fill=c, font=font)
    return np.array(im)


def _font():
    from PIL import ImageFont
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, 15)
    return ImageFont.load_default()


def side_by_side(spec, policy, title: str, hold_frames: int = 25) -> Tuple[List[np.ndarray], dict]:
    from PIL import Image, ImageDraw
    font = _font()
    fb, sb, rb = rollout(spec, None)
    fp, sp, rp = rollout(spec, policy)
    out = []
    status = lambda s, r: "SUCCESS" if s else f"FAILURE ({r})"  # noqa: E731
    for i in range(max(len(fb), len(fp)) + hold_frames):
        a, b = fb[min(i, len(fb) - 1)], fp[min(i, len(fp) - 1)]
        a = _label(a, ["Scripted baseline", status(sb, rb) if i >= len(fb) - 1 else "..."],
                   [(0, 0, 0), (0, 120, 0) if sb else (190, 0, 0)], font)
        b = _label(b, ["Residual PPO", status(sp, rp) if i >= len(fp) - 1 else "..."],
                   [(0, 0, 0), (0, 120, 0) if sp else (190, 0, 0)], font)
        top = Image.new("RGB", (2 * W, 32), (30, 30, 30))
        ImageDraw.Draw(top).text((10, 8), title, fill=(255, 255, 255), font=font)
        out.append(np.concatenate([np.array(top), np.concatenate([a, b], axis=1)], axis=0))
    return out, {"baseline": {"success": sb, "reason": rb}, "ppo": {"success": sp, "reason": rp}}


def pick_scenario(cands, policy, select: str) -> Tuple[Optional[S.ScenarioSpec], str]:
    if not cands:
        return None, "none"
    if select == "first":
        return cands[0], "first valid sample"
    for c in cands:  # select == "ppo_wins"
        if not rollout(c, None, render=False)[1] and rollout(c, policy, render=False)[1]:
            return c, "SELECTED TO ILLUSTRATE (PPO wins); not representative"
    return cands[0], "first valid sample (no PPO-wins case found)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="trained generator .safetensors")
    ap.add_argument("--policy", required=True, help="residual-PPO final.pt")
    ap.add_argument("--events", nargs="+", default=["object_slip", "moving_obstacle"], choices=S.EVENTS)
    ap.add_argument("--severity", type=float, default=0.85)
    ap.add_argument("--n-candidates", type=int, default=12)
    ap.add_argument("--select", choices=["first", "ppo_wins"], default="first")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--out", required=True, help="output .mp4 (a .json with scenario parameters is written next to it)")
    a = ap.parse_args(argv)
    import imageio
    from ..generate import sample_candidates
    from ..rl.ppo import load_policy
    from ..simulation.mujoco_backend import MuJoCoBackend
    from ..training.export import load_generator
    from ..validation.pipeline import validate_candidates
    model, dcfg, norm, prior, support, meta = load_generator(a.checkpoint, "cpu")
    policy = load_policy(a.policy)
    clips, log = [], []
    for ev in a.events:
        cands = sample_candidates(model, dcfg, norm, prior, S.EVENTS.index(ev), a.severity, a.n_candidates, a.seed, "cpu",
                                  ddim_steps=a.ddim_steps, prefix=f"demo-{ev}")
        acc = [r.spec for r in validate_candidates(cands, MuJoCoBackend()) if r.accepted]
        spec, how = pick_scenario(acc, policy, a.select)
        entry = {"event": ev, "requested_severity": a.severity, "generated": a.n_candidates, "accepted": len(acc), "selection": how}
        if spec is None:
            log.append(entry)
            continue
        title = f"Diffusion-generated {ev}: requested severity {a.severity:.2f}, actual {spec.severity:.2f} ({how})"
        frames, res = side_by_side(spec, policy, title)
        clips += frames
        entry.update({"scenario": spec.to_dict(), **res, "frames": len(frames)})
        log.append(entry)
        print(f"{ev}: accepted {len(acc)}/{a.n_candidates}, baseline {res['baseline']}, ppo {res['ppo']}", flush=True)
    if not clips:
        raise SystemExit("no valid scenario was generated")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(a.out, clips, fps=25, quality=7, macro_block_size=8)
    with open(str(a.out) + ".json", "w") as f:
        json.dump({"checkpoint_run_id": meta.get("run_id"), "checkpoint_step": meta.get("step"), "clips": log}, f, indent=1,
                  default=str)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
