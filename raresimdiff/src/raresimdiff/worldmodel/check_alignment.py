"""Do the rendered pixels show the simulator state of the SAME frame? Independent check by template tracking.

A patch around a moving thing is cut out of frame 0 and searched for in every later frame. The search result is compared with the projected
MuJoCo position: `offset_px` is the typical distance, `lag_frames` the slope of the error against pixel velocity (0 = same instant,
+1 = the video is one frame ahead, -1 = one frame late). The slow drift of a patch that is seen from a changing angle grows with the distance
from frame 0, so that distance is a second regressor.   python -m raresimdiff.worldmodel.check_alignment data/worldmodel_v1 [shard ...]
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np

from .data import decode_mp4, read_rollouts, read_videos, rendered_shards, truth_arrays
from .geometry import HEIGHT, WIDTH, project, robot_keypoints


MIN_CORNER = 40.0


def corner_strength(patch: np.ndarray) -> float:
    """Smaller eigenvalue of the structure tensor: near 0 on plain surfaces and along straight edges, where a patch can slide unnoticed."""
    gy, gx = np.gradient(patch.mean(-1))
    return float(np.linalg.eigvalsh([[(gx * gx).mean(), (gx * gy).mean()], [(gx * gy).mean(), (gy * gy).mean()]])[0])


def track(v: np.ndarray, p: np.ndarray, half: int = 9, search: int = 14):
    """v (T,H,W,3) uint8, p (T,2) expected pixels. Returns found - expected, pixel velocity and distance from frame 0."""
    g, m = v.astype(np.float32), half + search + 1
    c = np.round(p).astype(int)
    if not (m <= c[0, 0] < WIDTH - m and m <= c[0, 1] < HEIGHT - m):
        return (np.zeros((0, 2)),) * 3
    tpl = g[0, c[0, 1] - half:c[0, 1] + half + 1, c[0, 0] - half:c[0, 0] + half + 1]
    if corner_strength(tpl) < MIN_CORNER:
        return (np.zeros((0, 2)),) * 3
    sub, err, vel, far = p[0] - c[0], [], [], []
    for k in range(1, len(v) - 1):
        x, y = c[k]
        speed = (p[k + 1] - p[k - 1]) / 2
        if np.abs(speed).max() < 0.7 or not (m <= x < WIDTH - m and m <= y < HEIGHT - m):
            continue
        a = g[k, y - half - search:y + half + search + 1, x - half - search:x + half + search + 1]
        w = np.lib.stride_tricks.sliding_window_view(a, (2 * half + 1, 2 * half + 1), (0, 1))
        cost = np.abs(w - tpl.transpose(2, 0, 1)).mean((2, 3, 4))
        j, i = np.unravel_index(cost.argmin(), cost.shape)
        if cost[j, i] < 14 and 0 < i < 2 * search and 0 < j < 2 * search:
            err.append(np.array([x + i - search, y + j - search]) + sub - p[k])
            vel.append(speed)
            far.append(p[k] - p[0])
    return tuple(np.array(q).reshape(-1, 2) for q in (err, vel, far))


def marks_on(c: Dict, xy: np.ndarray) -> np.ndarray:
    """A well textured point of an obstacle: side of a trolley, chest of a person, dark handle of the sliding door (its glass has no texture)."""
    kind = c.get("extra", {}).get("kind")
    if kind == "door_closing":
        return np.c_[xy[:, 0], xy[:, 1] + 0.44 * c["extra"]["dir"][1], np.full(len(xy), 0.9)]
    return np.c_[xy, np.full(len(xy), 1.2 if kind == "person_crossing" else 0.55)]


def check(clips: List[Dict], videos: Dict[str, bytes]) -> Dict[str, float]:
    E, V, D = [], [], []
    for c in clips:
        if c["id"] not in videos or c["task"] != "navigate":
            continue
        v, t = decode_mp4(videos[c["id"]]), truth_arrays(c)
        assert len(v) == c["frames"], c["id"]
        r = robot_keypoints(t["r"])[:, :3].mean(1)
        pts = [r] + [marks_on(c, t["tro"][:, j]) for j in (0, 1) if np.isfinite(t["tro"][0, j, 0])]
        for P in pts:
            for a, b in zip((E, V, D), track(v, project(P, c["camera"])[:, :2])):
                a.append(b)
    E, V, D = (np.concatenate(q).ravel() for q in (E, V, D))
    lag = float(np.linalg.lstsq(np.c_[V, D, np.ones(len(V))], E, rcond=None)[0][0])
    return {"tracked": int(len(E) // 2), "offset_px": float(np.median(np.abs(E))), "lag_frames": lag}


def main():
    d = Path(sys.argv[1])
    for s in sys.argv[2:] or rendered_shards(d):
        print(s, check(read_rollouts(d / "rollouts" / f"{s}.jsonl.gz"), read_videos(d / "video" / f"{s}.tar")), flush=True)


if __name__ == "__main__":
    main()
