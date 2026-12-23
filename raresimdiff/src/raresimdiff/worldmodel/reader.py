"""Keypoint reader: frame -> pixel position and visibility of robot, target and trolley points; audit.py and geometry.py turn them into 3D.
It works on any video of the lab, real or generated (the role DINOv3 + diffusion head play in KIVA). Trained on rendered clips only, after
a pass through the frame autoencoder, so real and generated frames carry the same compression artefacts.

Besides the current frame the reader sees the first frame of the clip with the target and the trolleys marked in it. Every video, real or
generated, starts from that known frame; without the marks nobody could tell which of two equal bottles is the target."""
from __future__ import annotations
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .autoencoder import FrameAE, from_int8
from .data import Store
from .audit import TROLLEY_Z, object_seen
from .geometry import HEIGHT, KEYPOINTS, WIDTH, fit_robot, project, robot_keypoints

NK = len(KEYPOINTS)
POINTS = KEYPOINTS + ("target", "trolley_0", "trolley_1")


class _Res(nn.Module):
    def __init__(self, c, dil=1):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=dil, dilation=dil), nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.f(x)


class Reader(nn.Module):
    MARK = 6.0      # pixels, radius of the marks

    def __init__(self, width: int = 64):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(9, w, 7, 2, 3), _Res(w), nn.Conv2d(w, 2 * w, 3, 2, 1), _Res(2 * w), _Res(2 * w))                  # 1/4
        self.deep = nn.Sequential(nn.Conv2d(2 * w, 4 * w, 3, 2, 1), _Res(4 * w), _Res(4 * w, 2), nn.Conv2d(4 * w, 4 * w, 3, 2, 1), _Res(4 * w), _Res(4 * w, 2),
                                  _Res(4 * w, 4), nn.Upsample(scale_factor=4), nn.Conv2d(4 * w, 2 * w, 1))
        self.mix = nn.Sequential(_Res(2 * w), _Res(2 * w), nn.GroupNorm(8, 2 * w), nn.SiLU())
        self.heat = nn.Conv2d(2 * w, len(POINTS), 1)
        self.emb = nn.Parameter(torch.randn(len(POINTS), 32) * 0.1)
        self.head = nn.Sequential(nn.Linear(2 * w + 32 + 2, 128), nn.SiLU(), nn.Linear(128, 1))   # visibility logit
        ys, xs = torch.meshgrid((torch.arange(HEIGHT // 4) + 0.5) * 4, (torch.arange(WIDTH // 4) + 0.5) * 4, indexing="ij")
        self.register_buffer("grid", torch.stack([xs, ys]).flatten(1), persistent=False)
        ys, xs = torch.meshgrid(torch.arange(HEIGHT) + 0.5, torch.arange(WIDTH) + 0.5, indexing="ij")
        self.register_buffer("full", torch.stack([xs, ys]), persistent=False)

    def forward(self, rgb: torch.Tensor, first: torch.Tensor, at: torch.Tensor, there: torch.Tensor) -> Dict[str, torch.Tensor]:
        """rgb, first (N,3,H,W) in [0,1]; at (N,3,2) pixels of target, trolley 0, trolley 1 in the first frame; there (N,3) 1 = exists."""
        d2 = ((self.full[None, None] - at[:, :, :, None, None]) ** 2).sum(2)
        marks = torch.exp(-d2 / (2 * self.MARK ** 2)) * there[:, :, None, None]
        a = self.stem(torch.cat([rgb * 2 - 1, first * 2 - 1, marks.to(rgb.dtype)], 1))
        f = self.mix(a + self.deep(a))
        p = self.heat(f).flatten(2).float().softmax(-1)                       # (N,P,cells)
        uv = p @ self.grid.T
        g = torch.einsum("npc,ndc->npd", p.to(f.dtype), f.flatten(2))
        h = self.head(torch.cat([g, self.emb.expand(len(rgb), -1, -1).to(g.dtype), (uv / WIDTH).to(g.dtype)], -1)).float()
        return {"uv": uv, "vis": h[..., 0]}


def targets(store: Store) -> Dict[str, np.ndarray]:
    """For every frame and point: pixel position, whether it can be learned (`fit`: inside the frame; the object only where the bench does not
    hide it) and whether it is visible. Points that do not exist are flagged 0."""
    n = store.info["frames"]
    uv, fit = np.zeros((n, len(POINTS), 2), np.float32), np.zeros((n, len(POINTS)), np.float32)
    for c in store.clips:
        s, tro, tgt = slice(c["offset"], c["offset"] + c["frames"]), store.truth(c, "tro"), store.truth(c, "tgt")
        P = np.concatenate([robot_keypoints(store.truth(c, "r")), tgt[:, None], np.concatenate([tro, np.full((*tro.shape[:2], 1), TROLLEY_Z)], -1)], 1)
        q = project(P, c["camera"])
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(q[..., 0]) & (q[..., 0] > 2) & (q[..., 0] < WIDTH - 2) & (q[..., 1] > 2) & (q[..., 1] < HEIGHT - 2)
            if c["task"] == "grasp_lift":
                ok[:, NK] = object_seen(tgt, c["camera"])
        uv[s], fit[s] = np.nan_to_num(q[..., :2]), ok
    return {"uv": uv, "ok": fit}


def train_reader(store: Store, ae: FrameAE, steps: int, batch: int, lr: float = 1e-3, seed: int = 0, amp=None, width: int = 64, log=print) -> Reader:
    dev = next(ae.parameters()).device
    torch.manual_seed(seed)
    net, y = Reader(width).to(dev), targets(store)
    rows = np.concatenate([np.arange(c["offset"], c["offset"] + c["frames"]) for c in store.split("train")])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.05)
    rng, start = np.random.default_rng(seed), np.empty(store.info["frames"], np.int64)
    for c in store.clips:
        start[c["offset"]:c["offset"] + c["frames"]] = c["offset"]
    for s in range(steps):
        i = np.sort(rng.choice(rows, batch))
        with torch.no_grad(), torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
            x = ae.decode(from_int8(torch.from_numpy(np.concatenate([store.z[i], store.z[start[i]]]))).to(dev))
        gain = (1 + 0.2 * (torch.rand(batch, 1, 1, 1, device=dev) - 0.5)).repeat(2, 1, 1, 1)
        x = (x.float().clamp(0, 1) * gain + 0.03 * torch.rand(1, device=dev) * torch.randn_like(x)).clamp(0, 1)
        at, there = (torch.from_numpy(y[k][start[i]][:, NK:]).to(dev) for k in ("uv", "ok"))
        uv, ok = torch.from_numpy(y["uv"][i]).to(dev), torch.from_numpy(y["ok"][i]).to(dev)
        with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
            o = net(x[:batch], x[batch:], at, there)
        n = ok.sum().clamp(min=1)
        px = (F.smooth_l1_loss(o["uv"], uv, reduction="none", beta=1.0).sum(-1) * ok).sum() / n
        loss = px + F.binary_cross_entropy_with_logits(o["vis"], ok)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if (s + 1) % max(1, steps // 10) == 0:
            log(f"reader step {s + 1}/{steps}: {px.item():.2f} px loss")
    return net.eval()


def marks(tgt: np.ndarray, tro: np.ndarray, cam: Dict):
    """Pixels (3,2) and existence (3,) of target and trolleys from their true positions in frame 0; NaN = absent."""
    P = np.concatenate([tgt[:1], np.c_[tro[0], [TROLLEY_Z] * 2]])
    q = project(P, cam)[:, :2]
    ok = np.isfinite(q).all(1)
    return np.nan_to_num(q).astype(np.float32), ok.astype(np.float32)


@torch.no_grad()
def read_clip(net: Reader, rgb: torch.Tensor, cam: Dict, tgt: np.ndarray, tro: np.ndarray, batch: int = 128, amp=None) -> Dict[str, np.ndarray]:
    """rgb uint8 (T,H,W,3) -> robot points P (T,8,3) in the world and their misfit in mm; pixels (T,11,2) and visibility (T,11) of all points.
    Only frame 0 of the true positions tgt (T,3) and tro (T,2,2) is used: it is the given start of the video."""
    o, (at, there) = [], (torch.from_numpy(a).to(rgb.device)[None] for a in marks(tgt, tro, cam))
    first = rgb[:1].permute(0, 3, 1, 2).float() / 255
    for i in range(0, len(rgb), batch):
        x = rgb[i:i + batch].permute(0, 3, 1, 2).float() / 255
        n = len(x)
        with torch.autocast(rgb.device.type, dtype=amp, enabled=amp is not None):
            o.append(net(x, first.expand(n, -1, -1, -1), at.expand(n, -1, -1), there.expand(n, -1)))
    uv, v = (torch.cat([q[k] for q in o]).float().cpu().numpy() for k in ("uv", "vis"))
    r, misfit = fit_robot(uv[:, :NK], cam)
    return {"P": robot_keypoints(r), "misfit": misfit, "uv": uv, "vis": 1 / (1 + np.exp(-v))}
