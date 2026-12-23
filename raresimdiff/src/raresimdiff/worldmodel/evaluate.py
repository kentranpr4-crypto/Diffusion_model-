"""Held-out evaluation: does the generated video follow the commands, does it get the rare physics right, and does skipping steps cost physics?

All numbers compare a generated clip with the rendered MuJoCo clip of the same scenario and the same commands. Both are decoded by the same
decoder and read by the same keypoint reader; the row "real video" is that reader applied to the real clip, i.e. the measurement floor.
"""
from __future__ import annotations
import time
from collections import defaultdict
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn.functional as F

from .audit import RobotAudit, object_report, trolley_report
from .autoencoder import FrameAE, psnr
from .cache import CacheConfig, StepSkipper
from .data import Store
from .flow import FlowConfig, rollout
from .geometry import robot_keypoints
from .reader import NK, Reader, read_clip


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate(model, store: Store, clips: List[Dict], fc: FlowConfig, batch: int = 16, use_events: bool = True, cache: Optional[CacheConfig] = None,
             steps: Optional[int] = None, seed: int = 0, amp=None):
    """Returns ({id: latents (F,16,h,w) on CPU}, {"ms_per_frame", cache statistics}). Clips are grouped by length and trimmed afterwards.
    Skipping decisions are taken per call, so cached variants are run with batch = 1, as a deployed model would."""
    dev = next(model.parameters()).device
    order, out, secs, frames, st = sorted(clips, key=lambda c: c["frames"]), {}, 0.0, 0, []
    for i in range(0, len(order), batch):
        g = order[i:i + batch]
        F_ = max(c["frames"] for c in g)
        pad = lambda k: torch.from_numpy(np.stack([np.concatenate([store.truth(c, k), np.zeros((F_ - c["frames"], store.t[k].shape[1]), np.float32)]) for c in g])).to(dev)
        z0 = torch.stack([store.latents(c)[0] for c in g]).to(dev)
        sk = StepSkipper(cache) if cache else None
        _sync(dev)
        t0 = time.perf_counter()
        with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
            z = rollout(model, z0, pad("act"), pad("ev"), fc, seed=seed + i, use_events=use_events, cache=sk, steps=steps)
        _sync(dev)
        secs += time.perf_counter() - t0
        frames += F_ - 1
        if sk:
            st.append(sk.stats())
        for c, q in zip(g, z.float().cpu()):
            out[c["id"]] = q[:c["frames"]].half()
    info = {"ms_per_frame": 1000 * secs / max(frames, 1), "batch": batch}
    for k in (st[0] if st else {}):
        info[k] = float(np.mean([s[k] for s in st]))
    return out, info


_REAL: Dict = {}      # decoded real clips, reused while several videos of the same clip are scored


def real_video(ae: FrameAE, store: Store, c: Dict, dev, size: int = 40) -> torch.Tensor:
    k = (id(ae), id(store), c["id"])
    if k not in _REAL:
        while len(_REAL) >= size:
            _REAL.pop(next(iter(_REAL)))
        _REAL[k] = ae.decode_u8(store.latents(c).to(dev))
    return _REAL[k]


@torch.no_grad()
def score(ae: FrameAE, reader: Reader, audit: RobotAudit, store: Store, c: Dict, z: Optional[torch.Tensor], amp=None) -> Dict:
    """z = generated latents, or None to score the real clip itself (the floor)."""
    dev = next(ae.parameters()).device
    real = real_video(ae, store, c, dev)
    vid = real if z is None else ae.decode_u8(z.to(dev))
    rd = read_clip(reader, vid, c["camera"], store.truth(c, "tgt"), store.truth(c, "tro"), amp=amp)
    P, true, cam = rd["P"], robot_keypoints(store.truth(c, "r")), c["camera"]
    m = {"id": c["id"], "event": c["event"], "severity": c["severity"], "robot_err_mm": float(np.linalg.norm(P[1:] - true[1:], axis=-1).mean() * 1000),
         "robot_final_err_mm": float(np.linalg.norm(P[-5:] - true[-5:], axis=-1).mean() * 1000)}
    fl = audit.flags(c["task"], P, rd["misfit"])
    m.update({f"{k}_flagged": float(v.mean()) for k, v in fl.items()})
    if c["task"] == "grasp_lift":
        m.update(object_report(rd["uv"][1:, NK], rd["vis"][1:, NK] > 0.5, store.truth(c, "tgt")[1:], cam))
    else:
        m.update(trolley_report(rd["uv"][1:, NK + 1:], store.truth(c, "tro")[1:], cam))
    if z is not None:
        a, b = vid[1:].permute(0, 3, 1, 2).float() / 255, real[1:].permute(0, 3, 1, 2).float() / 255
        m["psnr"] = float(psnr(a, b).mean())
        moved = (real[1:].float() - real[:1].float()).abs().amax(-1)[:, None] > 15
        moved = F.max_pool2d(moved.float(), 9, 1, 4) > 0
        e = ((a - b) ** 2).mean(1, keepdim=True)
        m["psnr_moving"] = float(-10 * torch.log10((e * moved).sum() / moved.sum().clamp(min=1) + 1e-10))
    m["_P"] = P
    return m


def group_of(m: Dict) -> str:
    return "nominal" if m["event"] == "nominal" else "rare, mild (<0.4)" if m["severity"] < 0.4 else "rare, medium (0.4-0.7)" if m["severity"] < 0.7 else "rare, severe (>=0.7)"


KEYS = ("psnr", "psnr_moving", "robot_err_mm", "robot_final_err_mm", "obj_err_mm", "outcome", "trolley_err_mm", "shape_flagged", "jerk_flagged")


def summarise(rows: List[Dict]) -> Dict:
    def agg(rs):
        d = {"clips": len(rs)}
        for k in KEYS:
            v = [float(r[k]) for r in rs if k in r]
            if v:
                d[k] = round(float(np.mean(v)), 4)
        return d
    g = defaultdict(list)
    for r in rows:
        g[group_of(r)].append(r)
        g["event: " + r["event"]].append(r)
        if r["event"] != "nominal":
            g["rare, all"].append(r)
    return {"all": agg(rows), **{k: agg(v) for k, v in sorted(g.items())}}


def follows_commands(rows: List[Dict], store: Store, min_diff_mm: float = 50.0) -> Dict:
    """Two clips of a parent share the first frame and differ only in the commands. Share of generated clips whose robot is closer to
    their own true motion than to the sibling's (0.5 = commands ignored)."""
    by = {c["id"]: c for c in store.clips}
    sib = defaultdict(list)
    for r in rows:
        sib[by[r["id"]]["parent"]].append(r)
    ok = []
    for pair in sib.values():
        if len(pair) == 2:
            K = [robot_keypoints(store.truth(by[r["id"]], "r")) for r in pair]
            n = min(map(len, K))
            if np.linalg.norm(K[0][:n] - K[1][:n], axis=-1).mean() * 1000 < min_diff_mm:
                continue
            for i in (0, 1):
                d = [np.linalg.norm(pair[i]["_P"][:n] - k[:n], axis=-1).mean() for k in K]
                ok.append(d[i] < d[1 - i])
    return {"clips": len(ok), "own_motion_closer": round(float(np.mean(ok)), 4) if ok else None}


def tune_cache(model, ae, reader, audit, store, clips, fc, methods: Dict[str, List[Dict]], tol: float, amp=None, log=print) -> Dict:
    """On VALIDATION clips only: for each method the fastest setting whose robot and object errors stay within (1 + tol) of the full sampler."""
    def run(cfg):
        z, info = generate(model, store, clips, fc, batch=1, cache=cfg, amp=amp)
        s = summarise([score(ae, reader, audit, store, c, z[c["id"]], amp) for c in clips])["all"]
        return {**{k: s.get(k) for k in ("robot_err_mm", "obj_err_mm", "psnr_moving")}, **info}
    generate(model, store, clips[:1], fc, batch=1, amp=amp)   # warm-up, not timed
    base, res = run(None), {}
    log(f"val, full sampler: {base}")
    for name, grid in methods.items():
        tried = []
        for g in grid:
            r = run(CacheConfig(method=name, **g))
            r["cfg"], r["speedup"] = g, base["ms_per_frame"] / r["ms_per_frame"]
            r["ok"] = all(r[k] <= base[k] * (1 + tol) for k in ("robot_err_mm", "obj_err_mm") if base[k] is not None)
            tried.append(r)
            log(f"val, {name} {g}: {r['speedup']:.2f}x, robot {r['robot_err_mm']:.1f} mm, ok={r['ok']}")
        good = [r for r in tried if r["ok"]]
        res[name] = {"tried": tried, "chosen": max(good, key=lambda r: r["speedup"])["cfg"] if good else None}
    return {"dense": base, "methods": res}
