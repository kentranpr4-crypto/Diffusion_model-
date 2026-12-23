"""Ground-truth episodes for the video world model: RareSimDiff scenario -> MuJoCo rollout -> frame-aligned actions, events, states.

    python -m raresimdiff.worldmodel.rollouts --checkpoint ../results/<campaign>/run/export/best.safetensors \
        --policy ../results/<campaign>/campaign/ppo/diffusion_s0/final.pt --out data/worldmodel_v1 --workers 4 [--extend]

The first call builds shards 000-111 (5 known events). The second one, with --extend, appends 11,200 scenarios: more of the known events,
for training only, and the five events of rare_events.py with their own validation and test scenarios.

Frame k is taken at t = k * FRAME_DT. act[k] holds the SUB = 4 robot commands (50 Hz) and ev[k] the mean event signal applied
BETWEEN frame k-1 and frame k, so predicting frame k from earlier frames may use act[k] and ev[k]; act[0] = ev[0] = 0.
Each scenario ("parent") is rolled out twice from the same start with two different policies, and both stay in the same split, so
the model must read the actions to tell the two futures apart. Pixels come later, from scripts/render_worldmodel_data.js.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, multiprocessing as mp, time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..scenarios import schema as S
from .rare_events import RARE, SIGNAL, RareBackend, add_event, fits

SUB = 4                      # 50 Hz control steps per video frame
FRAME_DT = 0.02 * SUB        # 0.08 s -> 12.5 fps
POST_ROLL_S = 1.2            # physics continues after the episode is scored: a dropped object is seen landing
EV_KNOWN = 7                 # 1 - friction multiplier, pull force x and z [N / 12], obstacle 0 vx vy, obstacle 1 vx vy [m/s] (trolley, person, door)
EV_DIM = EV_KNOWN + len(SIGNAL)
FORCE_SCALE = 12.0
PLAN = {                     # parents per (event, task); every parent gives two clips
    ("nominal", 0): 380, ("nominal", 1): 260, ("object_slip", 0): 640, ("moving_obstacle", 1): 760,
    ("perception_degradation", 0): 300, ("slip_and_perception", 0): 460}
PLAN_MORE = {("nominal", 0): 780, ("nominal", 1): 520, ("object_slip", 0): 1700, ("moving_obstacle", 1): 1800,
             ("perception_degradation", 0): 500, ("slip_and_perception", 0): 900}      # training only
PLAN_RARE = {                # parents per (new event, layout): the layout is a generated scene of that (event, task)
    ("person_crossing", ("nominal", 1)): 1000, ("door_closing", ("nominal", 1)): 1000,
    ("wet_floor", ("nominal", 1)): 500, ("wet_floor", ("moving_obstacle", 1)): 500,
    ("command_delay", ("nominal", 0)): 500, ("command_delay", ("nominal", 1)): 250, ("command_delay", ("moving_obstacle", 1)): 250,
    ("joint_stuck", ("nominal", 0)): 700, ("joint_stuck", ("nominal", 1)): 100, ("joint_stuck", ("moving_obstacle", 1)): 200}
HELD_OUT = (("test", 0.035), ("val", 0.02))      # share of the scenarios of every new event
SPLITS = (("test", 0.06), ("val", 0.04))   # the rest is train
SHARD = 50


def split_of(parent_id: str) -> str:
    u = int(hashlib.sha256(("wm-split:" + parent_id).encode()).hexdigest()[:12], 16) / 16 ** 12
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if u < acc:
            return name
    return "train"


# ---------------------------------------------------------------------------------------------------- policies
class Explorer:
    """Scripted baseline plus large held random offsets: misses, pushes, early releases and detours that a good policy never shows."""
    AMP = np.array([0.45, 0.45, 0.5, 0.45, 0.6, 0.0])

    def __init__(self, seed: int):
        self.rng, self.until, self.off, self.flip = np.random.default_rng(seed), 0.0, np.zeros(6), False
        self.amp = self.AMP * self.rng.uniform(0.1, 1.0)   # per clip: from near misses to clear failures

    def __call__(self, t: float, base: np.ndarray) -> np.ndarray:
        if t >= self.until:
            self.until = t + self.rng.uniform(0.3, 1.1)
            on = self.rng.random(6) < 0.45
            self.off = self.amp * self.rng.uniform(-1, 1, 6) * on
            self.flip = self.rng.random() < 0.06
        a = base + self.off
        if self.flip:
            a[5] = 1.0 - base[5]
        return a


def rollout(spec: S.ScenarioSpec, kind: str, policy=None, seed: int = 0) -> Dict:
    """kind: baseline | ppo | explore. Returns per-frame states, commands and event signals."""
    import torch
    from ..rl.env import DEFAULT_RESIDUAL_SCALE, ResidualScenarioEnv
    from ..rl.pools import pool_from_specs
    from ..simulation.mujoco_backend import ROBOT_JOINTS
    env = ResidualScenarioEnv({"x": pool_from_specs([spec])}, {"x": 1.0}, seed=0)
    rare = spec.provenance.get("rare")
    if rare:
        env.backend = RareBackend()

    def observe(obs):
        o = env._policy_obs(obs)
        if rare and rare["kind"] == "door_closing":      # the scripted controller sidesteps parked trolleys; there is no way around a wall
            env.base.detour_y = env.base.blocked_t = None
        return o
    o = env.reset_with(spec, "wm")
    be, slots = env.backend, [ob.slot for ob in spec.objects]
    scale = np.asarray(policy[2]["residual_scale"] if policy else DEFAULT_RESIDUAL_SCALE)
    repeat = int(policy[2]["action_repeat"]) if policy else 5
    explore = Explorer(seed) if kind == "explore" else None
    out: Dict[str, list] = {k: [] for k in ("r", "o", "b", "eye", "hit", "act", "ev")}

    def snap(acts, evs):
        d, c = be.data, be.get_contacts()
        out["r"].append([float(d.qpos[be.qadr[n]]) for n in ROBOT_JOINTS])
        out["o"].append([[*map(float, d.xpos[be.obj_body[s]]), *map(float, d.xquat[be.obj_body[s]])] for s in slots])
        out["b"].append([[*map(float, d.xpos[be.obs_body[ob.slot]][:2])] for ob in spec.obstacles])
        out["eye"].append(int(spec.task == 1 or env.obs_raw[15] > 0.5))
        out["hit"].append(int(c["robot_obstacle"] > 0) + 2 * int(c["robot_clutter"] > 0) + 4 * int(c["finger_target"] > 0))
        out["act"].append([list(map(float, a)) for a in acts])
        out["ev"].append(np.mean(evs, 0).tolist())

    def event_signal() -> np.ndarray:  # what the injector applied during the last control step
        e, inj = np.zeros(EV_DIM), be.events
        if inj.slip and inj._friction_applied:
            e[0] = 1.0 - inj.g["friction_multiplier"]
            f = be.data.xfrc_applied[inj.ids["target_body"]]
            e[1], e[2] = f[0] / FORCE_SCALE, f[2] / FORCE_SCALE
        if inj.obst or rare and rare["kind"] in ("person_crossing", "door_closing"):
            for ob, aid in zip(spec.obstacles, inj.ids["obstacle_act"]):
                e[3 + 2 * ob.slot:5 + 2 * ob.slot] = be.data.ctrl[aid[0]], be.data.ctrl[aid[1]]
        if rare:
            e[EV_KNOWN:] = inj.signal
        return e

    zero = np.zeros(6)
    snap([zero] * SUB, [np.zeros(EV_DIM)])
    acts, evs, k, done, end, res = [], [], 0, False, None, zero
    post = int(round(POST_ROLL_S / be.cfg.control_dt))
    last = zero
    while True:
        if not done:
            if kind == "ppo" and k % repeat == 0:
                with torch.no_grad():
                    u = policy[0].mean_action(torch.from_numpy(policy[1].normalize(o[None]))).numpy()[0]
                res = np.clip(u, -1, 1) * scale
            a = explore(be.t, env.base_action.copy()) if explore else env.base_action + res
            last = np.clip(a, -1, 1)
        else:
            last = last.copy()
            last[:3] = 0.0
        obs, _, te, tr, _ = be.step(last)
        acts.append(last)
        evs.append(event_signal())
        k += 1
        if not done:
            o = observe(obs)
            if te or tr:
                done, end, met = True, k, be.get_metrics()
        if len(acts) == SUB:
            snap(acts, evs)
            acts, evs = [], []
            if done and k >= end + post:
                break
    return {"policy": kind, "success": bool(met["success"]), "reason": str(met["termination_reason"]), "end_frame": end / SUB, **out}


# ------------------------------------------------------------------------------------------------ camera and light
def camera(task: int, goal: float, rng: np.random.Generator, kind: str = "") -> Dict:
    """A tripod for the whole clip. Framed on the work area; side, height, distance and light vary between clips."""
    side = -1.0 if rng.random() < 0.7 else 1.0
    if task == 0:
        at = np.array([0.55, 0.0, 0.62]) + rng.uniform(-0.03, 0.03, 3)
        az, el, dist = side * math.radians(rng.uniform(32, 62)), math.radians(rng.uniform(20, 36)), rng.uniform(1.5, 1.8)
    else:
        at = np.array([goal / 2, 0.0, 0.25]) + rng.uniform(-0.08, 0.08, 3)
        az, el, dist = side * math.radians(rng.uniform(74, 106)), math.radians(rng.uniform(38, 50)), (goal + 1.7) / 1.08 * rng.uniform(1.0, 1.1)
        if kind == "person_crossing":            # room for a 1.7 m tall body
            at[2], dist = at[2] + 0.25, dist * 1.12
        if kind == "door_closing":               # from the side a closing door is only a line: look along the corridor instead
            az, dist = side * math.radians(rng.choice([rng.uniform(38, 58), rng.uniform(122, 142)])), dist * 1.06
    p = at + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    sun = [rng.uniform(-math.pi, math.pi), rng.uniform(3.4, 5.2), rng.uniform(0, 0.8), rng.uniform(0.75, 1.15)]
    return {"fov": 36.0, "cam": p.tolist(), "at": at.tolist(), "sun": sun}


# ---------------------------------------------------------------------------------------------------- building
_W: Dict = {}


def _init(policy_path):
    import torch
    from ..rl.ppo import load_policy
    torch.set_num_threads(1)
    _W["policy"] = load_policy(policy_path)


def _job(a) -> List[Dict]:
    spec_d, kinds, seed, split = a
    spec = S.ScenarioSpec.from_dict(spec_d)
    rare, out = spec.provenance.get("rare"), []
    if rare and fits(spec, RareBackend()):
        return out
    cam = camera(spec.task, float(spec.env["goal_distance"]), np.random.default_rng(seed), rare["kind"] if rare else "")
    for i, kind in enumerate(kinds):
        r = rollout(spec, kind, _W["policy"] if kind == "ppo" else None, seed + 17 * (i + 1))
        d = spec.to_dict()
        out.append({"id": f"{spec.parent_id}-{kind}", "parent": spec.parent_id, "split": split or split_of(spec.parent_id),
                    "event": rare["kind"] if rare else S.EVENTS[spec.event], **({"extra": rare} if rare else {}),
                    "task": S.TASKS[spec.task], "severity": float(spec.severity), "env": d["env"], "glob": d["glob"], "objects": d["objects"],
                    "obstacles": d["obstacles"], "camera": cam, "frames": len(r["r"]), "run": r})
    return out


def _r(x, n=4):
    if isinstance(x, float):
        return round(x, n)
    if isinstance(x, (list, tuple)):
        return [_r(v, n) for v in x]
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    return x


def scenarios(checkpoint: str, plan: Dict[Tuple[str, int], int], seed: int, ddim_steps: int = 50, known: Sequence[str] = (), tag: str = "") -> List[S.ScenarioSpec]:
    """Valid, non-duplicate scenarios from the trained generator; severity is requested uniformly in [0.1, 0.95]. known: fingerprints to avoid."""
    from ..generate import build_condition
    from ..diffusion.gaussian import GaussianDiffusion
    from ..simulation.mujoco_backend import MuJoCoBackend
    from ..training.export import load_generator
    from ..validation.pipeline import decode_candidates, scenario_fingerprint, validate_candidates
    import torch
    model, dcfg, norm, prior = load_generator(checkpoint, "cpu")[:4]
    diff = GaussianDiffusion(dcfg.num_timesteps, dcfg.schedule, dcfg.prediction, 0.0, dcfg.clip_x0)
    lo, hi = (torch.from_numpy(a) for a in norm.x0_limits())
    specs, seen, be = [], set(known), MuJoCoBackend()
    for j, ((event, task), want) in enumerate(plan.items()):
        got, rnd = [], 0
        while len(got) < want and rnd < 12:
            s, n = seed + 1000 * j + rnd, max(8, int((want - len(got)) * 1.2))
            rng = np.random.default_rng(s)
            c = build_condition(prior, S.EVENTS.index(event), 0.0, n, rng, task)
            if event != "nominal":
                c["severity"] = rng.uniform(0.1, 0.95, n).astype(np.float32)
            x = diff.ddim_sample(model, {k: torch.from_numpy(v) for k, v in c.items()}, lo, hi, steps=ddim_steps, eta=dcfg.ddim_eta,
                                 cfg_scale=dcfg.cfg_scale, generator=torch.Generator().manual_seed(s))
            for r in validate_candidates(decode_candidates(x.numpy(), c, norm, prefix=f"wm{j}{rnd}", seed=s), be):
                fp = scenario_fingerprint(r.spec)
                if r.accepted and fp not in seen and len(got) < want:
                    seen.add(fp)
                    r.spec.parent_id = r.spec.scenario_id = f"{tag}{event}-{task}-{len(got):04d}"
                    got.append(r.spec)
            rnd += 1
        specs += got
        print(f"{event} task {task}: {len(got)}/{want} valid scenarios after {rnd} rounds", flush=True)
    return specs


def _packed_job(a) -> List[Tuple[Dict, bytes]]:
    """Index row and JSON line of every clip: 22,400 clips as Python objects would need about 6 GB."""
    return [({"id": c["id"], "parent": c["parent"], "split": c["split"], "event": c["event"], "task": c["task"], "policy": c["run"]["policy"],
              "severity": round(c["severity"], 4), "success": c["run"]["success"], "reason": c["run"]["reason"], "frames": c["frames"]},
             (json.dumps(_r(c), separators=(",", ":")) + "\n").encode()) for c in _job(a)]


def simulate(jobs: List, a) -> List[Tuple[Dict, bytes]]:
    clips: List[Tuple[Dict, bytes]] = []
    with mp.get_context("spawn").Pool(a.workers, _init, (a.policy,)) as pool:
        for n, res in enumerate(pool.imap(_packed_job, jobs, chunksize=4), 1):
            clips += res
            if n % 1000 == 0:
                print(f"simulated {n}/{len(jobs)} scenarios", flush=True)
    return clips


def write_shards(clips: List[Tuple[Dict, bytes]], out: Path, first: int = 0) -> List[Dict]:
    index = []
    for s in range(0, len(clips), SHARD):
        name = f"shard_{first + s // SHARD:03d}.jsonl.gz"
        with gzip.GzipFile(out / name, "wb", mtime=0) as f:
            f.writelines(line for _, line in clips[s:s + SHARD])
        index += [{**row, "shard": name} for row, _ in clips[s:s + SHARD]]
    return index


def spec_of(c: Dict) -> S.ScenarioSpec:
    """Scenario of a stored clip (numbers rounded to 4 digits)."""
    sp = S.ScenarioSpec.from_dict({"scenario_id": c["id"], "parent_id": c["parent"], "seed": 0, "robot_profile": 0, "task": S.TASKS.index(c["task"]),
                                   "event": S.EVENTS.index(c["event"]) if c["event"] in S.EVENTS else 2 * int(len(c["obstacles"]) > 0 and c["extra"]["kind"] not in ("person_crossing", "door_closing")),
                                   "severity": c["severity"], **{k: c[k] for k in ("env", "glob", "objects", "obstacles")}})
    if "extra" in c:
        sp.provenance = {"rare": c["extra"]}
    return sp


def extend(a) -> None:
    """Appends PLAN_MORE and PLAN_RARE to a dataset. Existing shards and their clips are not touched."""
    from ..validation.pipeline import scenario_fingerprint
    from .data import read_rollouts
    root, t0 = Path(a.out), time.time()
    idx, files = json.loads((root / "index.json").read_text()), sorted((root / "rollouts").glob("shard_*.jsonl.gz"))
    if idx.get("extended") or len(files) != len({c["shard"] for c in idx["clips"]}):
        raise SystemExit(f"{root} is already extended or incomplete: nothing was changed")
    known = {scenario_fingerprint(spec_of(c)) for f in files for c in read_rollouts(f)}
    print(f"{len(files)} shards, {len(known)} scenarios exist", flush=True)
    n = lambda v: max(1, int(round(v * a.scale)))
    seed, rng = a.seed + 10 ** 6, np.random.default_rng(a.seed + 1)
    more = scenarios(a.checkpoint, {k: n(v) for k, v in PLAN_MORE.items()}, seed, known=known, tag="more-")
    need: Dict[Tuple[str, int], int] = {}
    for (_, lay), v in PLAN_RARE.items():
        need[lay] = need.get(lay, 0) + int(math.ceil(n(v) * 1.06)) + 1            # some events do not fit into their scene
    pool: Dict[Tuple[str, int], List[S.ScenarioSpec]] = {k: [] for k in need}
    for sp in scenarios(a.checkpoint, need, seed + 10 ** 5, known=known | {scenario_fingerprint(x) for x in more}, tag="layout-"):
        pool[(S.EVENTS[sp.event], sp.task)].append(sp)
    be, jobs, count = RareBackend(), [], {k: 0 for k in RARE}
    job = lambda sp, split: (sp.to_dict(), ("ppo" if rng.random() < 0.5 else "baseline", "explore"), int(rng.integers(2 ** 31 - 100)), split)
    total = {k: sum(n(v) for (e, _), v in PLAN_RARE.items() if e == k) for k in RARE}
    for (kind, lay), v in PLAN_RARE.items():
        got = 0
        while got < n(v) and pool[lay]:
            sp = add_event(pool[lay].pop(), kind, float(rng.uniform(0.1, 0.95)), rng)
            if sp is None or fits(sp, be):
                continue
            sp.parent_id = sp.scenario_id = f"{kind}-{sp.task}-{count[kind]:04d}"
            count[kind] += 1
            got += 1
            jobs.append((sp, None))
        print(f"{kind} on {lay}: {got}/{n(v)}", flush=True)
    held, by = [], {k: [sp for sp, _ in jobs if sp.provenance["rare"]["kind"] == k] for k in RARE}
    for k, sps in by.items():                       # test and validation scenarios are drawn evenly from every new event
        order, m = rng.permutation(len(sps)), {q: int(round(f * total[k])) for q, f in HELD_OUT}
        split = ["test"] * m["test"] + ["val"] * m["val"] + ["train"] * (len(sps) - m["test"] - m["val"])
        held += [(sps[i], q) for i, q in zip(order, split)]
    first = [job(sp, q) for sp, q in held if q != "train"]
    rest = [job(sp, q) for sp, q in held if q == "train"] + [job(sp, "train") for sp in more]
    rng.shuffle(first)
    order = rng.permutation(len(rest))
    clips = simulate(first + [rest[i] for i in order], a)
    index = write_shards(clips, root / "rollouts", len(files))
    idx.update(ev_dim=EV_DIM, extended=True, clips=idx["clips"] + index)
    tmp = root / "index.json.tmp"
    tmp.write_text(json.dumps(idx, separators=(",", ":")))
    tmp.replace(root / "index.json")
    print(f"added {len(index)} clips, {sum(c['frames'] for c in index)} frames, {time.time() - t0:.0f} s", flush=True)


def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the number of parents (0.01 = quick test)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extend", action="store_true", help="append the second part to an existing first part")
    a = ap.parse_args(argv)
    if a.extend:
        return extend(a)
    out = Path(a.out) / "rollouts"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: refusing to overwrite a dataset")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    specs = scenarios(a.checkpoint, {k: max(1, int(round(v * a.scale))) for k, v in PLAN.items()}, a.seed)
    rng = np.random.default_rng(a.seed)
    jobs = [(sp.to_dict(), ("ppo" if rng.random() < 0.5 else "baseline", "explore"), int(rng.integers(2 ** 31 - 100)), None) for sp in specs]
    order = rng.permutation(len(jobs))   # shards mix all events, so a partially rendered dataset is still balanced ...
    order = sorted(order, key=lambda i: split_of(specs[i].parent_id) == "train")   # ... and val/test parents come first (stable sort)
    clips = simulate([jobs[i] for i in order], a)
    index = write_shards(clips, out)
    with open(Path(a.out) / "index.json", "w") as f:
        json.dump({"frame_dt": FRAME_DT, "sub": SUB, "ev_dim": EV_DIM, "seed": a.seed, "generator": str(Path(a.checkpoint).name),
                   "clips": index}, f, separators=(",", ":"))
    print(f"{len(index)} clips, {sum(c['frames'] for c in index)} frames, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
