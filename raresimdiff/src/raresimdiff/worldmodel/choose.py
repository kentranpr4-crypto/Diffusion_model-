"""Application 2: imagine the outcome of several commands, then pick the safest one that still makes progress.

One decision per held-out navigation scenario, taken LOOK frames after a trolley, person or door starts to move. The model gets the real frames
up to that moment and one of five fixed commands for the next HORIZON frames; event signals are withheld. The keypoint reader turns the
imagined video into robot and obstacle positions, and the command with the best imagined utility is chosen. What each command really leads to
is then looked up in MuJoCo, where every candidate is executed from the same state.

Reference decisions: always go, always stop, the reactive scripted controller, constant-velocity extrapolation of the obstacle (the same
reader on the real frames), and the best candidate in hindsight.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch

from .audit import TROLLEY_Z
from .data import Store, read_rollouts
from .flow import FlowConfig, rollout
from .geometry import at_height
from .rare_events import DOOR_HALF, DOOR_T, GAP, PERSON_R, WALL_END, RareBackend
from .reader import NK, Reader, read_clip
from .rollouts import SUB, spec_of

EVENTS = ("moving_obstacle", "person_crossing", "door_closing")
CANDIDATES = {"go": (0.8, 0.0), "slow": (0.35, 0.0), "stop": (0.0, 0.0), "left": (0.45, 0.5), "right": (0.45, -0.5)}      # base velocity x, y [m/s]
LOOK, HORIZON = 5, 24                 # frames: 0.4 s of visible motion, then 1.9 s ahead
COLLISION_COST = 3.0                  # in metres of progress
MARGINS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
SPEED_GAIN = 400.0 / 430.0            # steady base speed per commanded speed (velocity servo against joint damping)
BODY, HAND = (0.0, 0.0, 0.2, 0.2), (0.2675, 0.0, 0.0625, 0.09)      # boxes relative to the base: centre x, y, half sizes


# ---------------------------------------------------------------------------------------------------- truth
def decision_frame(c: Dict) -> Optional[int]:
    """The frame at which the robot has to decide, or None if nothing moves while the robot is still before it."""
    if c["event"] not in EVENTS or c["run"]["policy"] == "explore":
        return None
    on = np.flatnonzero(np.abs(np.array(c["run"]["ev"])[:, 3:7]).max(1) > 0)
    if not len(on):
        return None
    f = int(on[0]) + LOOK
    if f >= int(c["run"]["end_frame"]) - 1 or c["run"]["r"][f][0] > min(b[0] for b in c["run"]["b"][f]) - 0.3:
        return None
    return f


def command(name: str) -> np.ndarray:
    return np.array([*CANDIDATES[name], 0, 0, 0, 0], float)


def _at(c: Dict, f: int, watch=None):
    from ..simulation.mujoco_backend import MuJoCoBackend
    be = RareBackend() if "extra" in c else MuJoCoBackend()
    obs = be.reset(spec_of(c))
    for a in np.array(c["run"]["act"])[1:f + 1].reshape(-1, 6):
        if watch:
            watch.act(obs)
        obs = be.step(a)[0]
    return be, obs


def outcomes(c: Dict, f: int) -> Dict[str, Dict]:
    """Executes every candidate, and the scripted controller, from frame f of the recorded clip."""
    from ..simulation.controllers import ScriptedBaseline
    out = {}
    for name in (*CANDIDATES, "scripted controller"):
        ctl = ScriptedBaseline() if name not in CANDIDATES else None
        be, obs = _at(c, f, ctl)
        x0, hit, path = float(be.data.qpos[be.qadr["base_x"]]), False, []
        for k in range(HORIZON * SUB):
            obs = be.step(ctl.act(obs) if ctl else command(name))[0]
            hit = be.get_contacts()["robot_obstacle"] > 0
            if (k + 1) % SUB == 0 or hit:
                path.append((*(float(be.data.qpos[be.qadr[q]]) for q in ("base_x", "base_y")), *(float(v) for b in be.obs_body.values() for v in be.data.xpos[b][:2])))
            if hit:
                break
        out[name] = {"collided": hit, "progress": path[-1][0] - x0, "path": path}
    return out


def utility(o: Dict) -> float:
    return o["progress"] - COLLISION_COST * o["collided"]


# ---------------------------------------------------------------------------------------------------- geometry
def _box_gap(cx, cy, hx, hy, ox, oy, ohx, ohy):
    dx, dy = np.abs(cx - ox) - hx - ohx, np.abs(cy - oy) - hy - ohy
    return np.where((dx > 0) & (dy > 0), np.hypot(dx, dy), np.maximum(dx, dy))


def gaps(xy: np.ndarray, obst: np.ndarray, c: Dict) -> np.ndarray:
    """xy (T,2) base, obst (T,n,2) obstacle centres -> (T,) smallest distance in metres; negative = overlap. The base heading is close to 0."""
    kind, out = c.get("extra", {}).get("kind"), []
    for x, y, hx, hy in (BODY, HAND):
        px, py = xy[:, 0] + x, xy[:, 1] + y
        for j, ob in enumerate(c["obstacles"]):
            ox, oy = obst[:, j, 0], obst[:, j, 1]
            if kind == "person_crossing":
                out.append(np.hypot(np.maximum(np.abs(px - ox) - hx, 0), np.maximum(np.abs(py - oy) - hy, 0)) - PERSON_R)
            elif kind == "door_closing":
                out.append(_box_gap(px, py, hx, hy, ox, oy, DOOR_T, DOOR_HALF))
                out += [_box_gap(px, py, hx, hy, c["extra"]["x"], s * (GAP + WALL_END) / 2, DOOR_T, (WALL_END - GAP) / 2) for s in (-1, 1)]
            else:
                out.append(_box_gap(px, py, hx, hy, ox, oy, ob["half_size"], ob["half_size"]))
    return np.min(out, 0)


def judge(xy: np.ndarray, obst: np.ndarray, x0: float, c: Dict, margin: float) -> Dict:
    """Imagined outcome of one candidate: positions of the frames after the decision."""
    bad = np.flatnonzero(gaps(xy, obst, c) < margin)
    end = int(bad[0]) if len(bad) else len(xy) - 1
    return {"collided": bool(len(bad)), "progress": float(xy[end, 0] - x0)}


# ---------------------------------------------------------------------------------------------------- predictions
def constant_velocity(xy0: np.ndarray, seen: np.ndarray, c: Dict) -> Dict[str, tuple]:
    """seen (LOOK,n,2): obstacle positions read from the last real frames. Every obstacle keeps its speed; a door leaf stops when it is shut."""
    t = np.arange(len(seen)) * 1.0
    A = np.c_[t - t[-1], np.ones(len(t))]
    fit = np.linalg.lstsq(A, seen.reshape(len(t), -1), rcond=None)[0]
    k = np.arange(1, HORIZON + 1)[:, None]
    ob = (fit[1] + k * fit[0]).reshape(HORIZON, -1, 2)
    if c.get("extra", {}).get("kind") == "door_closing":
        s = c["extra"]["side"]
        ob[..., 1] = s * np.maximum(s * ob[..., 1], 0)
    return {n: (xy0 + k * np.array(v) * SPEED_GAIN * 0.08, ob) for n, v in CANDIDATES.items()}


def read_positions(rd: Dict, c: Dict):
    """Base and obstacle positions from the output of reader.read_clip."""
    base = rd["P"][:, :3, :2]                                                # left, right, back point of the base
    centre = (base[:, 0] + base[:, 1]) / 4 + base[:, 2] / 2
    return centre, np.stack([at_height(rd["uv"][:, NK + 1 + s], c["camera"], TROLLEY_Z) for s in (ob["slot"] for ob in c["obstacles"])], 1)


def pick(pred: Dict[str, tuple], x0: float, c: Dict, margin: float) -> str:
    return max(CANDIDATES, key=lambda n: utility(judge(*pred[n], x0, c, margin)))


def summary(choice: List[str], truth: List[Dict[str, Dict]]) -> Dict:
    o = [t[n] for n, t in zip(choice, truth)]
    return {"collision_rate": round(float(np.mean([q["collided"] for q in o])), 4), "progress_m": round(float(np.mean([q["progress"] for q in o])), 4),
            "utility": round(float(np.mean([utility(q) for q in o])), 4), "chosen": {n: choice.count(n) for n in sorted(set(choice))}}


def references(truth: List[Dict[str, Dict]]) -> Dict[str, List[str]]:
    n = len(truth)
    return {"always go": ["go"] * n, "always stop": ["stop"] * n, "scripted controller": ["scripted controller"] * n,
            "best candidate in hindsight": [max(CANDIDATES, key=lambda k: utility(t[k])) for t in truth]}


def tune_margin(preds: List[Dict[str, tuple]], x0: List[float], clips: List[Dict], truth: List[Dict[str, Dict]]) -> float:
    """Safety margin with the best true utility on validation scenarios."""
    return max(MARGINS, key=lambda m: np.mean([utility(t[pick(p, x, c, m)]) for p, x, c, t in zip(preds, x0, clips, truth)]))


# ---------------------------------------------------------------------------------------------------- with the world model
def load_decisions(data: Path, index: List[Dict], split: str) -> List[tuple]:
    """[(recorded clip, decision frame)] of a split, one per scenario."""
    shards, ids = sorted({x["shard"] for x in index if x["split"] == split and x["event"] in EVENTS}), {x["id"] for x in index if x["split"] == split}
    out = []
    for s in shards:
        for c in read_rollouts(Path(data) / "rollouts" / s):
            f = decision_frame(c) if c["id"] in ids else None
            if f is not None:
                out.append((c, f))
    return out


@torch.no_grad()
def imagine(model, ae, reader: Reader, store: Store, D: List[tuple], fc: FlowConfig, batch: int = 16, horizon: int = HORIZON, seed: int = 0, amp=None, keep: int = 0):
    """For every decision {candidate: (base positions, obstacle positions)} read from the imagined video, what was read from the last real
    frames (base position, obstacle track), and the videos of the first `keep` decisions."""
    dev, by, out, seen, vids = next(model.parameters()).device, {c["id"]: c for c in store.clips}, [{} for _ in D], [], {}
    truth = lambda c: (store.truth(by[c["id"]], "tgt"), store.truth(by[c["id"]], "tro"))
    for c, f in D:
        z = store.latents(by[c["id"]])
        rd = read_clip(reader, ae.decode_u8(torch.cat([z[:1], z[f - LOOK + 1:f + 1]]).to(dev)), c["camera"], *truth(c), amp=amp)
        xy, ob = read_positions(rd, c)
        seen.append((xy[-1], ob[1:]))
    jobs: Dict[int, List] = {}
    for i, (c, f) in enumerate(D):
        for n in CANDIDATES:
            jobs.setdefault(min(f, fc.window - 1 - fc.chunk), []).append((i, n))
    for h, js in jobs.items():                                              # h recent real frames besides frame 0
        for q in range(0, len(js), batch):
            g = js[q:q + batch]
            z, a = [], []
            for i, n in g:
                c, f = D[i]
                r = np.r_[0, np.arange(f - h + 1, f + 1)]
                z.append(store.latents(by[c["id"]])[r])
                a.append(np.concatenate([store.truth(by[c["id"]], "act")[r], np.tile(command(n), (horizon, SUB))]).astype(np.float32))
            act = torch.from_numpy(np.stack(a)).to(dev)
            with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
                y = rollout(model, torch.stack(z).to(dev), act, torch.zeros(*act.shape[:2], store.t["ev"].shape[1], device=dev), fc, seed=seed + q, use_events=False)
            for (i, n), v in zip(g, y[:, h + 1:].float()):
                c, f = D[i]
                u8 = ae.decode_u8(torch.cat([store.latents(by[c["id"]])[:1].to(dev), v]))
                xy, ob = read_positions(read_clip(reader, u8, c["camera"], *truth(c), amp=amp), c)
                out[i][n] = xy[1:], ob[1:]
                if i < keep:
                    vids[(i, n)] = u8[1:].cpu().numpy()
    return out, seen, vids


def run_choose(model, ae, reader, store: Store, data: Path, index: List[Dict], fc: FlowConfig, batch: int, amp=None, log=print, limit: int = 0, horizon: int = HORIZON, videos: int = 6):
    """Safety margins are tuned on validation scenarios, separately for the world model and for constant velocity; test scenarios are used once."""
    res, margins, extra = {}, {}, {}
    have = {c["id"] for c in store.clips}
    for split in ("val", "test"):
        D = [q for q in load_decisions(data, index, split) if q[0]["id"] in have]
        if limit:
            D = D[:limit]
        if not D:
            log(f"command choice: no usable {split} scenario")
            return None
        T = [outcomes(c, f) for c, f in D]
        clips = [c for c, _ in D]
        wm, seen, vids = imagine(model, ae, reader, store, D, fc, batch, horizon, amp=amp, keep=videos if split == "test" else 0)
        preds = {"world model": wm, "constant velocity": [constant_velocity(xy, ob, c) for (xy, ob), c in zip(seen, clips)]}
        x0 = [float(xy[0]) for xy, _ in seen]
        if split == "val":
            margins = {k: tune_margin(p, x0, clips, T) for k, p in preds.items()}
            log(f"command choice: margins from {len(D)} val scenarios {margins}")
            continue
        R = references(T)
        for k, p in preds.items():
            R[k] = [pick(a, x, c, margins[k]) for a, x, c in zip(p, x0, clips)]
        groups = {"all": range(len(D)), **{e: [i for i, c in enumerate(clips) if c["event"] == e] for e in EVENTS}}
        res = {g: {k: summary([v[i] for i in ix], [T[i] for i in ix]) for k, v in R.items()} for g, ix in groups.items() if len(ix)}
        right = {k: float(np.mean([judge(*p[i][n], x0[i], clips[i], margins[k])["collided"] == T[i][n]["collided"] for i in range(len(D)) for n in CANDIDATES])) for k, p in preds.items()}
        rows = {k: [{"id": c["id"], "utility": utility(t[n]), "collided": float(t[n]["collided"]), "choice": n} for c, t, n in zip(clips, T, v)] for k, v in R.items()}
        extra = {"scenarios": {g: len(ix) for g, ix in groups.items()}, "margins": margins, "imagined_collision_is_right": right}
        demo = [(clips[i], {n: (vids[(i, n)], judge(*wm[i][n], x0[i], clips[i], margins["world model"])["collided"], T[i][n]["collided"]) for n in CANDIDATES}, R["world model"][i])
                for i in range(min(videos, len(D)))]
    a = res["all"]
    log("command choice, collisions / progress: " + ", ".join(f"{k} {v['collision_rate']} / {v['progress_m']} m" for k, v in a.items()))
    return {"groups": res, **extra, "rows": rows, "demo": demo}
