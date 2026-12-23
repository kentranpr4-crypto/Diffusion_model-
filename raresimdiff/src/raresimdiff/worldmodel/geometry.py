"""Pinhole projection of simulator truth into the rendered frames, and the robot keypoints used by the physics audit."""
from __future__ import annotations
from typing import Dict
import numpy as np

WIDTH, HEIGHT = 384, 224
KEYPOINTS = ("base_left", "base_right", "base_back", "palm_left", "palm_right", "finger_left", "finger_right", "wrist")
TABLE_LO, TABLE_HI = np.array([0.50, -0.55, 0.0]), np.array([1.20, 0.55, 0.50])      # the bench of simulation/mjcf.py


def camera_matrices(cam: Dict, width: int = WIDTH, height: int = HEIGHT):
    """World -> camera (4x4, OpenGL axes: x right, y up, looking along -z) and intrinsics (fx, fy, cx, cy) in pixels."""
    p, at = np.asarray(cam["cam"], float), np.asarray(cam["at"], float)
    z = p - at
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    V = np.eye(4)
    V[:3, :3] = np.stack([x, np.cross(z, x), z])
    V[:3, 3] = -V[:3, :3] @ p
    f = height / 2 / np.tan(np.radians(cam["fov"]) / 2)
    return V, (f, f, width / 2, height / 2)


def project(P: np.ndarray, cam: Dict, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """(..., 3) world points -> (..., 3): pixel x, pixel y (origin top left), depth in metres."""
    V, (fx, fy, cx, cy) = camera_matrices(cam, width, height)
    q = np.asarray(P, float) @ V[:3, :3].T + V[:3, 3]
    d = -q[..., 2]
    return np.stack([cx + fx * q[..., 0] / d, cy - fy * q[..., 1] / d, d], -1)


def rays(uv: np.ndarray, cam: Dict, width: int = WIDTH, height: int = HEIGHT):
    """Camera position and the world direction of every pixel (..., 2); a point is position + depth * direction."""
    V, (fx, fy, cx, cy) = camera_matrices(cam, width, height)
    uv = np.asarray(uv, float)
    d = np.stack([(uv[..., 0] - cx) / fx, (cy - uv[..., 1]) / fy, -np.ones(uv.shape[:-1])], -1)
    return np.asarray(cam["cam"], float), d @ V[:3, :3]


def at_height(uv: np.ndarray, cam: Dict, z: float) -> np.ndarray:
    """(..., 2) pixels -> (..., 2) world x, y of the point with known height z."""
    p, d = rays(uv, cam)
    return p[:2] + d[..., :2] * ((z - p[2]) / np.minimum(d[..., 2], -1e-3))[..., None]


def hidden_by_table(P: np.ndarray, cam: Dict) -> np.ndarray:
    """(..., 3) -> bool: the straight line from the camera to the point passes through the bench."""
    p = np.asarray(cam["cam"], float)
    d = np.asarray(P, float) - p
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    a, b = (TABLE_LO - p) / d, (TABLE_HI - p) / d
    near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
    return (near < far) & (near > 0) & (near < 0.98)


def robot_keypoints(r: np.ndarray) -> np.ndarray:
    """Joint positions (T, 7) = base x, y, yaw, reach, lift, finger l, r -> (T, 8, 3) world points, as in simulation/mjcf.py.
    The base points lie on the top face (0.40 m), where the bench does not hide them; the wrist is the joint 0.2 m above the hand."""
    r = np.asarray(r, float)
    c, s, o = np.cos(r[..., 2]), np.sin(r[..., 2]), np.zeros(r.shape[:-1])
    hx, hz = 0.30 + r[..., 3], 0.56 + r[..., 4]
    loc = [(o + .2, o + .2, o + .4), (o + .2, o - .2, o + .4), (o - .2, o, o + .4), (hx - .075, o + .09, hz), (hx - .075, o - .09, hz),
           (hx, .075 - r[..., 5], hz), (hx, -.075 + r[..., 6], hz), (hx - .075, o, hz + .2)]
    return np.stack([np.stack([r[..., 0] + c * x - s * y, r[..., 1] + s * x + c * y, z], -1) for x, y, z in loc], -2)


def fit_robot(uv: np.ndarray, cam: Dict, iters: int = 12):
    """Solves the 7 joint positions from the 8 keypoint pixels of each frame, (T, 8, 2) -> r (T, 7), misfit (T, 8) in mm.
    No smoothing over time. What no robot pose can explain (a stretched palm, a hand off the arm) stays visible as misfit."""
    uv = np.asarray(uv, float)
    f = camera_matrices(cam)[1][0]
    b = at_height(uv[:, :3], cam, 0.40)
    fwd = b[:, :2].mean(1) - b[:, 2]
    yaw = np.arctan2(fwd[:, 1], fwd[:, 0])
    h = np.stack([np.cos(yaw), np.sin(yaw)], -1)
    xy = b[:, 2] + 0.2 * h
    p, d = rays(uv[:, 3:5].mean(1), cam)                                      # the hand lies in the vertical plane through the heading
    n = np.stack([-h[:, 1], h[:, 0]], -1)
    k = ((xy - p[:2]) * n).sum(-1) / np.where(np.abs(q := (d[:, :2] * n).sum(-1)) < 0.05, 0.05, q)
    H = p + d * np.clip(k, 0.3, 12)[:, None]
    r = np.stack([xy[:, 0], xy[:, 1], yaw, np.clip(((H[:, :2] - xy) * h).sum(-1) - 0.225, 0, 0.55), np.clip(H[:, 2] - 0.56, 0, 0.35),
                  np.full(len(uv), 0.02), np.full(len(uv), 0.02)], -1)
    r0, prior = r.copy(), np.array([0.2, 0.2, 0.2, 0.5, 0.5, 5.0, 5.0])        # px per unit: only matters where the pixels say nothing
    res = lambda q: (project(robot_keypoints(q), cam)[..., :2] - uv).reshape(len(uv), -1)
    for _ in range(iters):
        e, J = res(r), np.empty((len(uv), 16, 7))
        for i in range(7):
            q = r.copy()
            q[:, i] += 1e-5
            J[:, :, i] = (res(q) - e) / 1e-5
        w = 1 / np.maximum(1, np.repeat(np.hypot(e[:, ::2], e[:, 1::2]), 2, 1) / 3)      # Huber: one bad point must not bend the pose
        A = np.einsum("tki,tk,tkj->tij", J, w, J) + np.diag(prior ** 2)
        g = np.einsum("tki,tk,tk->ti", J, w, e) + prior ** 2 * (r - r0)
        r = r - np.clip(np.linalg.solve(A, g[..., None])[..., 0], -0.3, 0.3)
    uvd = project(robot_keypoints(r), cam)
    return r, np.linalg.norm(uvd[..., :2] - uv, axis=-1) * uvd[..., 2] / f * 1000
