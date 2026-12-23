"""Rectified-flow training with per-frame noise levels, and chunk-by-chunk rollout with a key/value cache.

Training window = [frame 0 of the clip (anchor, always clean)] + 15 consecutive frames. Half of the windows give every frame its own noise
level (diffusion forcing); the other half look exactly like inference: a nearly clean history followed by a jointly noisy future.
The anchor stays in context for the whole rollout, so the static room cannot drift.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import torch

from .model import CausalVideoDiT


@dataclass
class FlowConfig:
    window: int = 16          # frames per training window, anchor included
    shift: float = 2.0        # moves training and sampling towards higher noise
    forcing_prob: float = 0.5
    history_noise: float = 0.15
    ev_drop: float = 0.25     # event signal withheld: the same network then also answers "commands only"
    motion_weight: float = 4.0
    motion_scale: float = 0.25
    steps: int = 20           # sampler steps
    chunk: int = 4            # frames generated together


def shifted(u: torch.Tensor, s: float) -> torch.Tensor:
    return s * u / (1 + (s - 1) * u)


def motion_weights(x0: torch.Tensor, cfg: FlowConfig) -> torch.Tensor:
    """(B,T,1,H,W): latent cells that changed since the previous frame or the anchor count more; most of the room never moves."""
    prev = torch.cat([x0[:, :1], x0[:, :-1]], 1)
    m = torch.maximum((x0 - prev).abs().mean(2, keepdim=True), 0.5 * (x0 - x0[:, :1]).abs().mean(2, keepdim=True))
    return 1.0 + cfg.motion_weight * (m / cfg.motion_scale).clamp(0, 1)


def noise_levels(B: int, T: int, start: torch.Tensor, cfg: FlowConfig, gen: torch.Generator):
    """Returns t (B,T) and counted (B,T). start (B,) = clip index of the first frame after the anchor."""
    dev = start.device
    rnd = lambda *s: torch.rand(*s, device=dev, generator=gen)
    t_each = shifted(torch.sigmoid(torch.randn(B, T, device=dev, generator=gen)), cfg.shift)
    forcing = rnd(B, 1) < cfg.forcing_prob
    lo = torch.where(start > 1, 3, 1)                                        # after a gap at least two history frames are needed
    n_hist = (lo + (rnd(B) * (T - lo)).long()).clamp(max=T - 1)              # anchor included; at least one frame is predicted
    n_hist = torch.where((start == 1) & (rnd(B) < 0.4), 1, n_hist)            # the very first chunk sees the anchor only
    is_hist = torch.arange(T, device=dev)[None] < n_hist[:, None]
    t_hist = rnd(B, 1) * cfg.history_noise * (rnd(B, 1) < 0.5)
    t = torch.where(forcing, t_each, torch.where(is_hist, t_hist.expand(-1, T), t_each[:, :1].expand(-1, T)))
    counted = forcing | ~is_hist
    t[:, 0], counted[:, 0] = 0.0, False
    return t, counted


def training_loss(model, b: Dict[str, torch.Tensor], cfg: FlowConfig, gen: torch.Generator, reduce: bool = True):
    x0 = b["z"]
    B, T = x0.shape[:2]
    t, counted = noise_levels(B, T, b["start"], cfg, gen)
    eps = torch.randn(x0.shape, device=x0.device, generator=gen)
    tt = t[:, :, None, None, None]
    drop = torch.rand(B, device=x0.device, generator=gen) < cfg.ev_drop
    anchor = torch.zeros(B, T, device=x0.device)
    anchor[:, 0] = 1.0
    pred = model((1 - tt) * x0 + tt * eps, t, b["act"], b["ev"], drop, anchor, torch.arange(T, device=x0.device))
    w = motion_weights(x0, cfg) * counted[:, :, None, None, None]
    se = (pred.float() - (eps - x0)) ** 2
    if reduce:
        return (se * w).sum() / (w.sum() * x0.shape[2]).clamp(min=1.0)
    return (se * w).sum((1, 2, 3, 4)) / (w.sum((1, 2, 3, 4)) * x0.shape[2]).clamp(min=1.0)


@torch.no_grad()
def rollout(model: CausalVideoDiT, z0: torch.Tensor, act: torch.Tensor, ev: torch.Tensor, cfg: FlowConfig, seed: int = 0,
            use_events: bool = True, cache=None, steps: Optional[int] = None) -> torch.Tensor:
    """z0 (B,C,H,W) first frame; act (B,F,24), ev (B,F,15) for all F frames. Returns (B,F,C,H,W) latents; frame 0 is z0 itself.
    cache: None, or a skipper from cache.py (one instance per rollout call; it keeps its own statistics)."""
    B, F = act.shape[:2]
    dev, K, n = z0.device, cfg.chunk, steps or cfg.steps
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = torch.zeros(B, F, *z0.shape[1:], device=dev, dtype=z0.dtype)
    out[:, 0] = z0
    drop = torch.full((B,), not use_events, device=dev)
    ts = shifted(torch.linspace(1, 0, n + 1, device=dev), cfg.shift)
    f = 1
    while f < F:
        k = min(K, F - f)
        h = min(f - 1, cfg.window - 1 - K)                    # recent frames besides the anchor
        ids = torch.tensor([0] + list(range(f - h, f + k)), device=dev)
        pos = torch.arange(len(ids), device=dev)
        anchor = torch.zeros(B, len(ids), device=dev)
        anchor[:, 0] = 1.0
        cond = model.condition(act[:, ids], ev[:, ids], drop, anchor)
        H = 1 + h
        e, _ = model.modulation(torch.zeros(B, H, device=dev), cond[:, :H])
        _, past = model.run(model.tokens(out[:, ids[:H]]), e, model.rope_t(pos[:H]), keep=True)
        rope = model.rope_t(pos[H:])
        z = torch.randn(B, k, *z0.shape[1:], device=dev, generator=gen, dtype=z0.dtype)
        if cache is not None:
            cache.begin(n)
        for i in range(n):
            e, c = model.modulation(ts[i].expand(B, k), cond[:, H:])
            x = model.tokens(z)
            y = model.run(x, e, rope, past=past) if cache is None else cache.step(model, x, z, e, rope, past)
            z = z + (ts[i + 1] - ts[i]) * model.finish(y, c).to(z.dtype)
        out[:, f:f + k] = z
        f += k
    return out
