"""Export replays for the 3D lab viewer (docs/lab3d): the denoising trace of a generated scenario + its MuJoCo rollouts.

For every (event, severity) the FIRST valid sample of the trained generator is used (no cherry-picking). `--illustrate`
adds one extra scene where PPO succeeds and the baseline fails; it is flagged `selected` and labelled as such in the viewer.

    python -m raresimdiff.evaluation.export_replay --checkpoint .../best.safetensors --policy .../final.pt \
        --out docs/lab3d/replays.json

Everything the viewer moves comes from this file: joint positions, object poses, obstacle positions, finger normal forces and the
controller's own estimate of the target. The viewer adds only visual skins and room decoration.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from ..scenarios import schema as S

STRIDE = 2          # store every 2nd 50 Hz control step (25 Hz); the viewer interpolates
POST_ROLL_S = 0.8   # physics continues after scoring so that a dropped object is seen landing


class _TraceModel(torch.nn.Module):
    """Wraps the denoiser and records x_t of every conditional call (the sampler itself is unchanged)."""

    def __init__(self, model):
        super().__init__()
        self.model, self.xs, self.ts = model, [], []

    def forward(self, x, t, cond, drop=None):
        if drop is None or not bool(drop.any()):
            self.xs.append(x.detach().clone())
            self.ts.append(int(t[0]))
        return self.model(x, t, cond, drop)


def sample_with_trace(gen, event: int, severity: float, n: int, seed: int, ddim_steps: int = 50, prefix: str = "lab"):
    """Same samples as generate.sample_candidates, plus x_t (physical units, unclamped) at every DDIM step.
    Returns (candidates, trace[steps + 1, n, L, D], timesteps)."""
    from ..generate import build_condition, sample_candidates
    from ..diffusion.gaussian import GaussianDiffusion
    from ..validation.pipeline import decode_candidates
    model, dcfg, norm, prior, _, _ = gen
    tm = _TraceModel(model)
    rng = np.random.default_rng(seed)
    cond_np = build_condition(prior, event, severity, n, rng)
    cond = {k: torch.from_numpy(v) for k, v in cond_np.items()}
    lo, hi = (torch.from_numpy(a) for a in norm.x0_limits())
    diff = GaussianDiffusion(dcfg.num_timesteps, dcfg.schedule, dcfg.prediction, 0.0, dcfg.clip_x0)
    x = diff.ddim_sample(tm, cond, lo, hi, steps=ddim_steps, eta=dcfg.ddim_eta, cfg_scale=dcfg.cfg_scale,
                         generator=torch.Generator().manual_seed(int(seed)))
    cands = decode_candidates(x.numpy(), cond_np, norm, prefix=f"{prefix}-000000", seed=seed)
    for i, c in enumerate(cands):
        c.spec.scenario_id = f"{prefix}-{i:06d}"
    trace = np.stack([norm.denormalize(a.numpy(), clamp=False) for a in tm.xs + [x]])
    return cands, trace, tm.ts + [0]


def denoise_frames(trace: np.ndarray, spec: S.ScenarioSpec) -> List[Dict]:
    """Drawable scene per DDIM step for one sample: trace[steps + 1, L, D] -> object/obstacle placement and global parameters.
    Sizes are clamped for drawing only; positions are clamped to a 1.5x margin around their bounds."""
    from ..simulation.mjcf import rest_height
    support = S.TABLE_TOP_Z if spec.task == 0 else 0.0
    out = []

    def lim(v, var, m=0.5):
        r = (var.hi - var.lo) * m
        return float(np.clip(v, var.lo - r, var.hi + r))
    for phys in trace:
        objs, obst = [], []
        for o in spec.objects:
            p = phys[S.OBJ_SLOTS[o.slot]]
            R = S.rot6_to_matrix(p[3:9])
            sc = float(np.clip(p[S.OBJ_IDX["scale"]], 0.4, 1.8))
            z = support + rest_height(o.asset_id, sc, R) + float(np.clip(p[S.OBJ_IDX["dz"]], -0.05, 0.25))
            q = S.matrix_to_quat(R)
            objs.append([lim(p[0], S.OBJ_VARS[0]), lim(p[1], S.OBJ_VARS[1]), z, *q, sc,
                         float(p[S.OBJ_IDX["mass"]]), float(p[S.OBJ_IDX["friction"]])])
        for ob in spec.obstacles:
            p = phys[S.OBS_SLOTS[ob.slot]]
            obst.append([lim(p[0], S.OBS_VARS[0]), lim(p[1], S.OBS_VARS[1]), float(np.clip(p[4], 0.05, 0.6)), float(p[2]), float(p[3])])
        out.append({"o": objs, "b": obst, "g": [float(v) for v in phys[S.SLOT_GLOBAL]]})
    return out


def record(spec: S.ScenarioSpec, policy=None) -> Dict:
    """One episode with full state recording. policy=(agent, rms, cfg) or None for the scripted baseline."""
    import mujoco
    from ..rl.env import DEFAULT_ACTION_REPEAT, DEFAULT_RESIDUAL_SCALE, ResidualScenarioEnv
    from ..rl.pools import pool_from_specs
    from ..simulation.mujoco_backend import ROBOT_JOINTS
    scale = np.asarray(policy[2]["residual_scale"] if policy else DEFAULT_RESIDUAL_SCALE)
    repeat = int(policy[2]["action_repeat"] if policy else DEFAULT_ACTION_REPEAT)
    env = ResidualScenarioEnv({"x": pool_from_specs([spec])}, {"x": 1.0}, seed=0, residual_scale=scale, action_repeat=repeat)
    o = env.reset_with(spec, "lab")
    be = env.backend
    m, d = be.model, be.data
    pads = [int(m.geom(n).id) for n in ("finger_l_pad", "finger_r_pad")]
    tgt = int(m.geom("obj0_geom").id) if spec.task == 0 else -1
    slots = [ob.slot for ob in spec.objects]
    rows: Dict[str, list] = {k: [] for k in ("t", "r", "o", "b", "f", "e", "c")}

    def finger_forces():
        out, w = [0.0, 0.0], np.zeros(6)
        for i in range(d.ncon):
            g = {int(d.contact.geom1[i]), int(d.contact.geom2[i])}
            if tgt in g:
                for k, pad in enumerate(pads):
                    if pad in g:
                        mujoco.mj_contactForce(m, d, i, w)
                        out[k] += float(w[0])
        return out

    def snap(t):
        c = be.get_contacts()
        rows["t"].append(round(t, 3))
        rows["r"].append([float(d.qpos[be.qadr[n]]) for n in ROBOT_JOINTS])
        rows["o"].append([[*map(float, d.xpos[be.obj_body[s]]), *map(float, d.xquat[be.obj_body[s]])] for s in slots])
        rows["b"].append([[*map(float, d.xpos[be.obs_body[ob.slot]][:2])] for ob in spec.obstacles])
        rows["f"].append(finger_forces())
        est = env.base.est if spec.task == 0 else None
        rows["e"].append(None if est is None else [float(est[0]), float(est[1]), int(env.obs_raw[15] > 0.5)])
        rows["c"].append(int(c["robot_obstacle"] > 0) + 2 * int(c["robot_clutter"] > 0))

    snap(0.0)
    k, done, last = 0, False, np.zeros(6)
    while not done:
        u = np.zeros(6)
        if policy is not None:
            with torch.no_grad():
                u = policy[0].mean_action(torch.from_numpy(policy[1].normalize(o[None]))).numpy()[0]
        r = np.clip(u, -1, 1) * scale
        for _ in range(repeat):  # same semantics as ResidualScenarioEnv.step, with a recording hook
            last = np.clip(env.base_action + r, -1, 1)
            obs, _, te, tr, _ = be.step(last)
            o = env._policy_obs(obs)
            k += 1
            done = te or tr
            if k % STRIDE == 0 or done:
                snap(be.t)
            if done:
                break
    met = be.get_metrics()
    out = {"success": bool(met["success"]), "reason": str(met["termination_reason"]), "end": round(be.t, 3),
           "max_height": round(float(met["max_object_height"]), 4)}
    hold = last.copy()
    hold[:3] = 0.0  # stop the base, keep arm and grip commands
    for j in range(int(round(POST_ROLL_S / be.cfg.control_dt))):
        be.step(hold)
        if (j + 1) % STRIDE == 0:
            snap(be.t)
    return {**out, **rows}


def _r(x, n=4):
    if isinstance(x, float):
        return round(x, n)
    if isinstance(x, (list, tuple)):
        return [_r(v, n) for v in x]
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    return x


def scene_record(gen, policy, event: str, severity: float, n: int, seed: int, ddim_steps: int, select: str = "first") -> Optional[Dict]:
    from ..simulation.mujoco_backend import MuJoCoBackend
    from ..validation.pipeline import validate_candidates
    cands, trace, ts = sample_with_trace(gen, S.EVENTS.index(event), severity, n, seed, ddim_steps)
    res = validate_candidates(cands, MuJoCoBackend())
    ok = [i for i, r in enumerate(res) if r.accepted]
    if not ok:
        return None
    pick, runs = None, None
    for i in ok:
        spec = res[i].spec
        runs = {"baseline": record(spec), "ppo": record(spec, policy)}
        if select == "first" or (runs["ppo"]["success"] and not runs["baseline"]["success"]):
            pick = i
            break
    if pick is None:
        return None
    spec = res[pick].spec
    d = spec.to_dict()
    return _r({"id": f"{event}-{int(round(severity * 100)):03d}" + ("" if select == "first" else "-selected"),
               "event": event, "requested": severity, "severity": float(spec.severity), "selected": select != "first",
               "sample": pick, "drawn": n, "valid": len(ok), "seed": seed, "task": S.TASKS[spec.task], "env": d["env"], "glob": d["glob"],
               "objects": d["objects"], "obstacles": d["obstacles"], "timesteps": ts,
               "denoise": denoise_frames(trace[:, pick], spec), "runs": runs})


def main(argv: Optional[Sequence[str]] = None):
    import mujoco
    from ..rl.ppo import load_policy
    from ..training.export import load_generator
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--severities", type=float, nargs="+", default=[0.3, 0.6, 0.85])
    ap.add_argument("--n-candidates", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--illustrate", nargs=3, metavar=("EVENT", "SEVERITY", "SEED"), default=["perception_degradation", "0.6", "11"],
                    help="one extra scene where PPO wins (flagged as selected)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gen, policy = load_generator(a.checkpoint, "cpu"), load_policy(a.policy)
    recs = []
    jobs: List[Tuple] = [(e, s, a.n_candidates, a.seed, "first") for e in S.EVENTS[1:] for s in a.severities]
    jobs.append((a.illustrate[0], float(a.illustrate[1]), 24, int(a.illustrate[2]), "ppo_wins"))
    for e, s, n, seed, sel in jobs:
        rec = scene_record(gen, policy, e, s, n, seed, a.ddim_steps, sel)
        if rec is None:
            print(f"{e} {s}: no scene")
            continue
        rec["mujoco"], rec["generator"] = mujoco.__version__, f"{gen[5].get('run_id')}@{gen[5].get('step')}"
        recs.append(rec)
        print(f"{rec['id']}: actual {rec['severity']:.3f}  valid {rec['valid']}/{n}  sample #{rec['sample']}  "
              f"baseline {rec['runs']['baseline']['reason']}  ppo {rec['runs']['ppo']['reason']}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in recs) + "\n]\n")
    print("wrote", a.out, f"{Path(a.out).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
