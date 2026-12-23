"""Physics audit of a video, given the pixels a keypoint reader found in it.

Depth is never guessed: the camera is known, so the robot pose is solved from 8 keypoints (geometry.fit_robot), trolleys are placed on the
floor plane, and the object is compared in the image plane at its true distance.

Robot checks follow KIVA / kinescore in RoboWorM (github.com/cair-vinuni/roboworm, metrics/kiva, MIT): a clip is cut into 16-frame segments
and a segment is flagged above the 95th percentile of REAL clips read by the same reader. `shape` replaces KIVA's bone-length check: it is
the worst distance between the keypoints and the best possible robot pose. Object checks are ours; KIVA only looks at the robot, so a video
in which the object floats instead of falling would pass there.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np

from .geometry import HEIGHT, WIDTH, at_height, camera_matrices, hidden_by_table, project

SEGMENT = 16
END = 5                 # frames that decide how a clip ends
NEAR_MM = 100.0         # "the object ends up where it should"
TROLLEY_Z = 0.4


def jerk_mm_s3(P: np.ndarray, dt: float) -> np.ndarray:
    out = np.zeros(len(P))
    if len(P) >= 4:
        j = np.linalg.norm(P[3:] - 3 * P[2:-1] + 3 * P[1:-2] - P[:-3], axis=-1).max(1)
        out[2:2 + len(j)] = j * 1000 / dt ** 3
    return out


def segments(x: np.ndarray, how) -> np.ndarray:
    return np.array([how(x[i:i + SEGMENT]) for i in range(0, len(x), SEGMENT)])


class RobotAudit:
    """Thresholds are separate for the two tasks: the navigation camera stands three times further away."""

    def __init__(self, dt: float, pct: float = 95.0):
        self.dt, self.pct, self.th = dt, pct, {}

    def scores(self, P: np.ndarray, misfit: np.ndarray) -> Dict[str, np.ndarray]:
        return {"shape": segments(misfit.max(1), np.median), "jerk": segments(jerk_mm_s3(P, self.dt), np.max)}

    def calibrate(self, real: List[Tuple[str, np.ndarray, np.ndarray]]) -> Dict[str, Dict[str, float]]:
        """real: (task, 3D keypoints, misfit) of real clips."""
        for task in {t for t, _, _ in real}:
            s = [self.scores(P, m) for t, P, m in real if t == task]
            self.th[task] = {k: float(np.percentile(np.concatenate([a[k] for a in s]), self.pct)) for k in ("shape", "jerk")}
        return self.th

    def flags(self, task: str, P: np.ndarray, misfit: np.ndarray) -> Dict[str, np.ndarray]:
        th = self.th.get(task) or max(self.th.values(), key=lambda t: t["shape"])
        return {k: v > th[k] for k, v in self.scores(P, misfit).items()}


def object_seen(tgt: np.ndarray, cam: Dict) -> np.ndarray:
    u, v, d = np.moveaxis(project(tgt, cam), -1, 0)
    return (d > 0.1) & (u > 2) & (u < WIDTH - 2) & (v > 2) & (v < HEIGHT - 2) & ~hidden_by_table(tgt, cam)


def object_report(uv: np.ndarray, visible: np.ndarray, tgt: np.ndarray, cam: Dict) -> Dict[str, float]:
    """uv (T,2) and visible (T,) as read from the video; tgt (T,3) MuJoCo positions. `outcome` = the clip ends as in the simulator: the object
    lies within 10 cm of its true place, or both have lost sight of it (fallen behind the bench)."""
    q, seen = project(tgt, cam), object_seen(tgt, cam)
    e = np.linalg.norm(uv - q[:, :2], axis=-1) * q[:, 2] / camera_matrices(cam)[1][0] * 1000
    out = {"obj_err_mm": float(e[seen].mean())} if seen.any() else {}
    here, there = np.mean(seen[-END:]) > 0.5, np.mean(np.asarray(visible)[-END:]) > 0.5
    return {**out, "outcome": bool(here == there and (not here or np.median(e[-END:]) < NEAR_MM))}


def trolley_report(uv: np.ndarray, true: np.ndarray, cam: Dict) -> Dict[str, float]:
    """uv (T,2,2) pixels of the trolley centres, true (T,2,2) floor positions, NaN = absent. The trolleys look alike: the better assignment counts."""
    keep, read = ~np.isnan(true).any((0, 2)), at_height(uv, cam, TROLLEY_Z)
    if not keep.any():
        return {}
    e = np.linalg.norm(read - true, axis=-1)[:, keep]
    if keep.all():
        e = min(e, np.linalg.norm(read[:, ::-1] - true, axis=-1), key=lambda q: q.mean())
    return {"trolley_err_mm": float(e.mean() * 1000)}
