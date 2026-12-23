"""Application 1: a runtime monitor. Does the camera show what the commands should have caused?

Every 4 frames the world model predicts the next 4 from the REAL past frames and the commands alone (event signals withheld). The score of a
frame is the size of the largest differences between predicted and real latents. It is causal: the score of a frame uses nothing later.
Thresholds come from normal validation clips, so that about 5 % of normal clips raise a (false) alarm.

Compared on the same clips:
  frame change      the same score with "the last seen frame stays" as prediction: what a camera without a world model gives
  encoders          joint residuals of a linear response model fitted on normal training clips. The wheel encoder is emulated: in a puddle the
                    wheels turn as commanded, so it cannot see that the base slides (an assumption, stated in the report)
  true robot pose   the same residuals with the exact base pose, as ideal external localisation would give
  camera + encoders alarm if one of the two alarms, each at half the false alarm budget
"""
from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np
import torch

from .data import Store
from .flow import FlowConfig, next_frames
from .rollouts import EV_KNOWN, FRAME_DT

NORMAL = ("nominal", "perception_degradation")                 # degraded perception changes the policy's input, not the physics
FAULTS = ("object_slip", "slip_and_perception", "wet_floor", "command_delay", "joint_stuck")
SCENE = ("moving_obstacle", "person_crossing", "door_closing")  # nothing is broken, but something unannounced moves
TOP_CELLS = 16
FALSE_ALARMS = 0.05
SPEED_GAIN = 400.0 / 430.0


# ---------------------------------------------------------------------------------------------------- camera scores
@torch.no_grad()
def predict_from_real(model, store: Store, clips: List[Dict], fc: FlowConfig, steps: int, samples: int = 1, batch: int = 16, seed: int = 0, amp=None) -> Dict[str, torch.Tensor]:
    """{id: (F,16,h,w)}: every frame predicted 1 to 4 frames ahead from real frames and commands; frame 0 is the real one."""
    dev, K = next(model.parameters()).device, fc.chunk
    out = {c["id"]: torch.zeros(c["frames"], *store.z.shape[1:]) for c in clips}
    jobs: Dict[tuple, List] = {}
    for c in clips:
        out[c["id"]][0] = store.latents(c)[0]
        for f in range(1, c["frames"], K):
            jobs.setdefault((min(f - 1, fc.window - 1 - K), min(K, c["frames"] - f)), []).append((c, f))
    gen = torch.Generator(device=dev).manual_seed(seed)
    for (h, k), js in sorted(jobs.items()):
        for i in range(0, len(js), batch):
            g = js[i:i + batch]
            ids = [np.r_[0, np.arange(f - h, f + k)] for _, f in g]
            pick = lambda q: torch.from_numpy(np.stack([store.truth(c, q)[j] for (c, _), j in zip(g, ids)])).to(dev)
            ctx = torch.stack([store.latents(c)[j[:1 + h]] for (c, _), j in zip(g, ids)]).to(dev)
            act, ev, drop, z = pick("act"), pick("ev"), torch.ones(len(g), dtype=torch.bool, device=dev), 0
            with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
                for _ in range(samples):
                    z = z + next_frames(model, ctx, act, ev, drop, fc, gen, steps).float() / samples
            for (c, f), q in zip(g, z.cpu()):
                out[c["id"]][f:f + k] = q
    return out


def hold(store: Store, clips: List[Dict], K: int) -> Dict[str, torch.Tensor]:
    """Prediction without a model: the last seen frame stays."""
    out = {}
    for c in clips:
        z, i = store.latents(c), np.arange(c["frames"])
        out[c["id"]] = z[torch.from_numpy(np.where(i == 0, 0, (i - 1) // K * K))]
    return out


def surprise(pred: torch.Tensor, real: torch.Tensor) -> np.ndarray:
    """(F,): mean of the largest cell errors, so a small object counts as much as a large robot."""
    return (pred - real).abs().mean(1).flatten(1).topk(TOP_CELLS, 1).values.mean(1).numpy()


def camera_scores(pred: Dict[str, torch.Tensor], store: Store, clips: List[Dict], K: int) -> Dict[str, np.ndarray]:
    """{id: (F, 2)}: raw score and how many frames ahead it was predicted (0 to K-1)."""
    return {c["id"]: np.c_[surprise(pred[c["id"]], store.latents(c)), (np.arange(c["frames"]) - 1) % K] for c in clips}


# ---------------------------------------------------------------------------------------------------- joint residuals
def _features(store: Store, c: Dict, wheels: bool):
    r, a, ev = store.truth(c, "r").astype(float), store.truth(c, "act").astype(float).reshape(-1, 4, 6), store.truth(c, "ev")
    if wheels:                                                  # measured base motion = wheel rotation; in a puddle the wheels follow the command
        d, wet = np.diff(r[:, :3], axis=0), ev[1:, EV_KNOWN] > 0
        d[wet] = a[1:, :, :3].mean(1)[wet] * SPEED_GAIN * FRAME_DT
        r[1:, :3] = r[0, :3] + np.cumsum(d, 0)
    u = np.concatenate([np.clip(a[..., :3], -1, 1), np.clip(a[..., 3:], 0, 1)], -1).reshape(len(r), -1)
    d1 = np.vstack([np.zeros(7), np.diff(r, axis=0)])           # speeds of the previous frame
    X = np.c_[r[1:-1] - r[1:-1] * [1, 1, 1, 0, 0, 0, 0], d1[1:-1], u[1:-1], u[2:], np.ones(len(r) - 2)]
    return X, r[2:] - r[1:-1]                                   # frames 2 ..: change of every joint


class JointModel:
    """Next joint change = linear function of joint positions, last change and the commands; one model per task, fitted on normal clips."""

    def __init__(self, store: Store, clips: List[Dict], wheels: bool, ridge: float = 1e-4):
        self.s, self.wheels, self.w = store, wheels, {}
        for task in {c["task"] for c in clips}:
            XY = [_features(store, c, wheels) for c in clips if c["task"] == task]
            X, Y = np.concatenate([q[0] for q in XY]), np.concatenate([q[1] for q in XY])
            W = np.linalg.solve(X.T @ X + ridge * len(X) * np.eye(X.shape[1]), X.T @ Y)
            self.w[task] = W, np.sqrt(((X @ W - Y) ** 2).mean(0)) + 1e-4

    def scores(self, clips: List[Dict]) -> Dict[str, np.ndarray]:
        out = {}
        for c in clips:
            W, s = self.w[c["task"]]
            X, Y = _features(self.s, c, self.wheels)
            out[c["id"]] = np.c_[np.r_[0, 0, (np.abs(X @ W - Y) / s).max(1)], np.zeros(c["frames"])]
        return out


# ---------------------------------------------------------------------------------------------------- detector
class Detector:
    """Normalises a score per task and prediction distance, averages it over two frames and compares it with one threshold."""

    def __init__(self, scores: Dict[str, np.ndarray], normal: List[Dict], rate: float = FALSE_ALARMS):
        self.n = {}
        for task in {c["task"] for c in normal}:
            q = np.concatenate([scores[c["id"]][2:] for c in normal if c["task"] == task])
            for a in np.unique(q[:, 1]):
                v = q[q[:, 1] == a, 0]
                self.n[(task, int(a))] = float(v.mean()), float(v.std()) + 1e-9
        self.th = float(np.quantile([self(scores, c).max() for c in normal], 1 - rate))

    def __call__(self, scores: Dict[str, np.ndarray], c: Dict) -> np.ndarray:
        s = scores[c["id"]]
        m = np.array([self.n.get((c["task"], int(a)), (0.0, np.inf)) for a in s[:, 1]])
        z = (s[:, 0] - m[:, 0]) / m[:, 1]
        z[:2] = 0.0
        return np.r_[z[0], (z[1:] + z[:-1]) / 2]


def onset(store: Store, c: Dict) -> int:
    i = np.flatnonzero(np.abs(store.truth(c, "ev")).max(1) > 0)
    return int(i[0]) if len(i) else -1


def auroc(pos: np.ndarray, neg: np.ndarray) -> Optional[float]:
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def judge(score: Dict[str, np.ndarray], th: float, store: Store, clips: List[Dict]) -> Dict:
    """score: {id: (F,)} normalised. A detection is an alarm at or after the onset without an earlier (false) alarm. AUROC compares the
    highest score after the onset with normal clips of the same task, cut at the same frame."""
    normal, out = [c for c in clips if c["event"] in NORMAL], {}
    out["normal"] = {"clips": len(normal), "false_alarms": round(float(np.mean([score[c["id"]].max() > th for c in normal])), 4) if normal else None}
    for e in FAULTS + SCENE:
        rows, pos, neg = [], [], []
        for c in clips:
            on = onset(store, c)
            if c["event"] != e or on < 1:
                continue
            s = score[c["id"]]
            hit = np.flatnonzero(s > th)
            rows.append((len(hit) > 0 and hit[0] >= on, len(hit) > 0 and hit[0] < on, (hit[0] - on) * FRAME_DT if len(hit) and hit[0] >= on else np.nan))
            pos.append(s[on:].max())
            neg.append([score[n["id"]][on:].max() for n in normal if n["task"] == c["task"] and n["frames"] > on])
        if rows:
            r = np.array(rows, float)
            a = [auroc(np.array([p]), np.array(q)) for p, q in zip(pos, neg) if len(q)]
            out[e] = {"clips": len(rows), "detected": round(float(r[:, 0].mean()), 4), "early_false_alarm": round(float(r[:, 1].mean()), 4),
                      "median_delay_s": round(float(np.nanmedian(r[:, 2])), 3) if np.isfinite(r[:, 2]).any() else None, "auroc": round(float(np.mean(a)), 4) if a else None}
    return out


def run_monitor(model, store: Store, test: List[Dict], val: List[Dict], fc: FlowConfig, cfg: Dict, batch: int, amp=None, log=print) -> Dict:
    """cfg: {steps, samples, fast_steps}. Returns {"table": {method: judge(...)}, "scores": {method: {id: (F,)}}, "th", "pred"}."""
    normal = [c for c in val if c["event"] in NORMAL]
    fit = [c for c in store.split("train") if c["event"] in NORMAL][:600] or normal
    raw, K = {}, fc.chunk
    both = {c["id"]: c for c in test + normal}
    pred = predict_from_real(model, store, list(both.values()), fc, cfg["steps"], cfg["samples"], batch, amp=amp)
    raw[f"world model, {cfg['steps']} steps x {cfg['samples']}"] = camera_scores(pred, store, list(both.values()), K)
    if cfg.get("fast_steps"):
        q = predict_from_real(model, store, list(both.values()), fc, cfg["fast_steps"], 1, batch, amp=amp)
        raw[f"world model, {cfg['fast_steps']} steps"] = camera_scores(q, store, list(both.values()), K)
    raw["frame change (no model)"] = camera_scores(hold(store, list(both.values()), K), store, list(both.values()), K)
    raw["encoders"] = JointModel(store, fit, wheels=True).scores(list(both.values()))
    raw["true robot pose"] = JointModel(store, fit, wheels=False).scores(list(both.values()))
    table, scores, ths = {}, {}, {}
    for n, s in raw.items():
        d = Detector(s, normal)
        scores[n], ths[n] = {c["id"]: d(s, c) for c in test}, d.th
        table[n] = judge(scores[n], d.th, store, test)
    cam = next(iter(raw))
    a, b = Detector(raw[cam], normal, FALSE_ALARMS / 2), Detector(raw["encoders"], normal, FALSE_ALARMS / 2)
    both_s = {c["id"]: np.maximum(a(raw[cam], c) / max(a.th, 1e-9), b(raw["encoders"], c) / max(b.th, 1e-9)) for c in test}
    table["world model + encoders"] = judge(both_s, 1.0, store, test)
    for n, t in table.items():
        log(f"monitor, {n}: false alarms {t['normal']['false_alarms']}, detected " + ", ".join(f"{e} {t[e]['detected']}" for e in FAULTS + SCENE if e in t))
    return {"table": table, "scores": scores, "th": ths, "pred": pred, "camera": cam}
