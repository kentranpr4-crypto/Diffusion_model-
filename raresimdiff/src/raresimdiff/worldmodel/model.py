"""Causal video DiT: predicts the flow-matching velocity of each latent frame from noisy frames, robot commands and event signals.

Layout per block: spatial attention inside a frame -> causal temporal attention per patch position -> MLP, all modulated per frame by
(noise level, command, event). Causality means a frame never sees later frames, so finished frames can be kept as a key/value cache and
the video is generated chunk by chunk for as long as commands arrive.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WMConfig:
    channels: int = 16
    height: int = 28
    width: int = 48
    patch: int = 2
    dim: int = 512
    depth: int = 12
    heads: int = 8
    mlp_ratio: float = 4.0
    act_dim: int = 24
    ev_dim: int = 15


def _rot(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


def _freqs(pos: torch.Tensor, dim: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    f = theta ** (-torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim)
    a = pos.float()[..., None] * f
    return a.cos(), a.sin()


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device, dtype=torch.float32) / (dim // 2))
    a = t.float()[..., None] * 1000.0 * f
    return torch.cat([a.cos(), a.sin()], -1)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.h, self.d = heads, dim // heads
        self.qkv, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim)
        self.qn, self.kn = nn.LayerNorm(self.d, elementwise_affine=False), nn.LayerNorm(self.d, elementwise_affine=False)
        self.qs, self.ks = nn.Parameter(torch.ones(self.d)), nn.Parameter(torch.ones(self.d))

    def forward(self, x, rope, causal=False, past=None, keep=False):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        q, k = (_rot(n(a) * s.to(v.dtype), *rope).to(v.dtype) for n, a, s in ((self.qn, q, self.qs), (self.kn, k, self.ks)))
        kv = (k, v) if keep else None
        mask = None
        if past is not None:
            H = past[0].shape[2]
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
            mask, causal = torch.ones(N, H + N, dtype=torch.bool, device=x.device).tril(H), False
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.out(y.transpose(1, 2).reshape(B, N, D)), kv


class Block(nn.Module):
    def __init__(self, c: WMConfig):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(c.dim, elementwise_affine=False, eps=1e-6) for _ in range(3))
        self.space, self.time = Attention(c.dim, c.heads), Attention(c.dim, c.heads)
        m = int(c.dim * c.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(c.dim, m), nn.GELU(approximate="tanh"), nn.Linear(m, c.dim))
        self.table = nn.Parameter(torch.randn(9, c.dim) / c.dim ** 0.5)

    def forward(self, x, e, rope_s, rope_t, past=None, keep=False):
        B, T, N, D = x.shape
        s1, g1, a1, s2, g2, a2, s3, g3, a3 = (e + self.table).to(x.dtype).unsqueeze(2).unbind(3)  # each (B, T, 1, D)
        y, _ = self.space((self.n1(x) * (1 + g1) + s1).view(B * T, N, D), rope_s)
        x = x + a1 * y.view(B, T, N, D)
        y, kv = self.time((self.n2(x) * (1 + g2) + s2).transpose(1, 2).reshape(B * N, T, D), rope_t, causal=True, past=past, keep=keep)
        x = x + a2 * y.view(B, N, T, D).transpose(1, 2)
        return x + a3 * self.mlp(self.n3(x) * (1 + g3) + s3), kv


class CausalVideoDiT(nn.Module):
    def __init__(self, c: WMConfig):
        super().__init__()
        self.c, D = c, c.dim
        self.inp = nn.Linear(c.channels * c.patch ** 2, D)
        self.t_mlp = nn.Sequential(nn.Linear(256, D), nn.SiLU(), nn.Linear(D, D))
        self.a_mlp = nn.Sequential(nn.Linear(c.act_dim, D), nn.SiLU(), nn.Linear(D, D))
        self.e_mlp = nn.Sequential(nn.Linear(c.ev_dim + 1, D), nn.SiLU(), nn.Linear(D, D))
        self.anchor = nn.Parameter(torch.zeros(D))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(D, 9 * D))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))
        self.norm, self.fmod = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6), nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))
        self.head = nn.Linear(D, c.channels * c.patch ** 2)
        for m in (self.mod[1], self.fmod[1], self.head):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        self.gh, self.gw = c.height // c.patch, c.width // c.patch
        dh = D // c.heads
        self.dy = dh // 4 * 2  # half the head dimension for rows, half for columns
        ys, xs = torch.meshgrid(torch.arange(self.gh), torch.arange(self.gw), indexing="ij")
        (cy, sy), (cx, sx) = _freqs(ys.flatten(), self.dy, 100.0), _freqs(xs.flatten(), dh - self.dy, 100.0)
        self.register_buffer("rs_cos", torch.cat([cy, cx], -1), persistent=False)
        self.register_buffer("rs_sin", torch.cat([sy, sx], -1), persistent=False)

    # ---------------------------------------------------------------- pieces (the samplers and the caches call these directly)
    def tokens(self, z: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = z.shape
        p = self.c.patch
        z = z.view(B, T, C, H // p, p, W // p, p).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, T, self.gh * self.gw, C * p * p)
        return self.inp(z)

    def condition(self, act, ev, ev_drop, anchor) -> torch.Tensor:
        """act (B,T,24), ev (B,T,15), ev_drop (B,) bool = event signal withheld, anchor (B,T) bool. Noise level is added per step."""
        d = ev_drop[:, None, None].to(ev.dtype).expand(-1, ev.shape[1], 1)
        return self.a_mlp(act) + self.e_mlp(torch.cat([ev * (1 - d), d], -1)) + self.anchor * anchor[..., None]

    def modulation(self, t: torch.Tensor, cond: torch.Tensor):
        c = self.t_mlp(sinusoidal(t, 256).to(cond.dtype)) + cond
        return self.mod(c).view(*c.shape[:2], 9, -1), c

    def rope_t(self, pos: torch.Tensor):  # pos (T,) frame positions shared by the batch
        return _freqs(pos, self.c.dim // self.c.heads, 100.0)

    def run(self, x, e, rope_t, start=0, end=None, past: Optional[List] = None, keep=False):
        kvs = []
        for i in range(start, len(self.blocks) if end is None else end):
            x, kv = self.blocks[i](x, e, (self.rs_cos, self.rs_sin), rope_t, None if past is None else past[i], keep)
            kvs.append(kv)
        return (x, kvs) if keep else x

    def finish(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s, g = self.fmod(c).unsqueeze(2).chunk(2, -1)
        y = self.head(self.norm(x) * (1 + g) + s)
        B, T, N, _ = y.shape
        p, C = self.c.patch, self.c.channels
        return y.view(B, T, self.gh, self.gw, C, p, p).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, T, C, self.gh * p, self.gw * p)

    def forward(self, z, t, act, ev, ev_drop, anchor, pos):
        """z (B,T,C,H,W) noisy latents, t (B,T) noise level in [0, 1] (0 = clean). Returns the velocity noise - clean."""
        e, c = self.modulation(t, self.condition(act, ev, ev_drop, anchor))
        return self.finish(self.run(self.tokens(z), e, self.rope_t(pos)), c)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
