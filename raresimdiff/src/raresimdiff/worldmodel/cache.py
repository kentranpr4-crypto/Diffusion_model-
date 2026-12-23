"""Training-free step skipping for the video DiT: DiCache and WorldCache.

Idea: neighbouring denoising steps do almost the same work. Run only the first `probe` blocks; if their output barely moved since the last
step, skip the remaining blocks and extrapolate their residual from the last two full steps.

Re-implemented for this model from the adapters in RoboWorM (github.com/cair-vinuni/roboworm, methods/cache_strategy, Apache-2.0,
Copyright 2026 The RoboWorM Authors). Methods: DiCache (Bu et al., ICLR 2026), WorldCache (Nawaz et al., ECCV 2026).
Changes: no classifier-free guidance branch, state restarts for every generated chunk, WorldCache keeps the motion-adaptive threshold,
the saliency-weighted drift and the least-squares step size; its optical-flow and high-frequency guards are not ported.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import torch


def rel_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).abs().mean() / (b.abs().mean() + 1e-8)


@dataclass
class CacheConfig:
    method: str = "dicache"      # dicache | worldcache
    thresh: float = 0.08
    ret_ratio: float = 0.2       # the first fraction of steps is always computed in full
    probe: int = 1
    motion: float = 2.0          # worldcache: threshold / (1 + motion * relative input change)
    saliency: float = 5.0        # worldcache: extra weight on tokens with high feature variation


class StepSkipper:
    def __init__(self, cfg: CacheConfig):
        assert cfg.method in ("dicache", "worldcache")
        self.cfg, self.blocks_run, self.blocks_total, self.skipped, self.steps = cfg, 0, 0, 0, 0

    def begin(self, n_steps: int) -> None:
        self.n, self.i, self.acc = n_steps, 0, 0.0
        self.prev_probe = self.prev_in = None
        self.res: List[torch.Tensor] = []        # residual of the whole stack at the last two full steps
        self.pres: List[torch.Tensor] = []       # residual of the probe blocks at the same steps

    def _drift(self, probe: torch.Tensor) -> float:
        if self.cfg.method == "dicache":
            return float(rel_l1(probe, self.prev_probe))
        s = self.prev_probe.std(-1, keepdim=True)
        lo, hi = s.amin((1, 2, 3), keepdim=True), s.amax((1, 2, 3), keepdim=True)
        w = 1.0 + self.cfg.saliency * (s - lo) / (hi - lo + 1e-6)
        d = (probe - self.prev_probe).abs().mean(-1, keepdim=True)
        return float((d * w).mean() / (self.prev_probe.abs().mean() + 1e-6))

    def _gamma(self, cur: torch.Tensor) -> float:
        a, b = cur - self.pres[-2], self.pres[-1] - self.pres[-2]
        if self.cfg.method == "dicache":
            d = float(b.abs().mean())
            return float((a.abs().mean() / d).clamp(1, 2)) if d > 1e-6 else 1.0
        return float(((a * b).sum() / ((b * b).sum() + 1e-6)).clamp(0.2, 1.8))

    def step(self, model, x: torch.Tensor, z: torch.Tensor, e, rope, past) -> torch.Tensor:
        cfg, D = self.cfg, len(model.blocks)
        probe = model.run(x, e, rope, 0, cfg.probe, past)
        skip = False
        if self.i >= int(self.n * cfg.ret_ratio) and self.prev_probe is not None and self.i < self.n - 1 and self.res:
            th = cfg.thresh
            if cfg.method == "worldcache":
                th = th / (1.0 + cfg.motion * float(rel_l1(z, self.prev_in)))
            self.acc += self._drift(probe)
            skip = self.acc < th
        if skip:
            r = self.res[-1]
            if len(self.res) == 2:
                r = self.res[-2] + self._gamma(probe - x) * (self.res[-1] - self.res[-2])
            y = x + r
        else:
            y = model.run(probe, e, rope, cfg.probe, None, past)
            self.res, self.pres, self.acc = (self.res + [y - x])[-2:], (self.pres + [probe - x])[-2:], 0.0
        self.prev_probe, self.prev_in = probe, z
        self.i += 1
        self.steps += 1
        self.skipped += int(skip)
        self.blocks_total += D
        self.blocks_run += cfg.probe if skip else D
        return y

    def stats(self) -> Dict[str, float]:
        return {"skipped_steps": self.skipped / max(self.steps, 1), "blocks_run": self.blocks_run / max(self.blocks_total, 1)}
