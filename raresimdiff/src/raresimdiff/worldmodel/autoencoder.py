"""Frame autoencoder: TAEF1 (16 latent channels, 8x down), pretrained and frozen; only the decoder is fine-tuned on lab frames.
Architecture and weights: github.com/madebyollin/taesd (MIT, Copyright (c) 2023 Ollin Boer Bohan), see assets/taef1."""
from __future__ import annotations
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ASSETS = Path(__file__).resolve().parents[3] / "assets" / "taef1"
Q = 32.0   # latents are stored as int8 in steps of 1/32, range about +-4


def _conv(i, o, **k):
    return nn.Conv2d(i, o, 3, padding=1, **k)


class _Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class _Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Sequential(_conv(i, o), nn.ReLU(), _conv(o, o), nn.ReLU(), _conv(o, o))
        self.skip = nn.Conv2d(i, o, 1, bias=False) if i != o else nn.Identity()
        self.fuse = nn.ReLU()

    def forward(self, x):
        return self.fuse(self.conv(x) + self.skip(x))


def _encoder(c=16):
    b = lambda: _Block(64, 64)
    d = lambda: _conv(64, 64, stride=2, bias=False)
    return nn.Sequential(_conv(3, 64), b(), d(), b(), b(), b(), d(), b(), b(), b(), d(), b(), b(), b(), _conv(64, c))


def _decoder(c=16):
    b = lambda: _Block(64, 64)
    u = lambda: (nn.Upsample(scale_factor=2), _conv(64, 64, bias=False))
    return nn.Sequential(_Clamp(), _conv(c, 64), nn.ReLU(), b(), b(), b(), *u(), b(), b(), b(), *u(), b(), b(), b(), *u(), b(), _conv(64, 3))


class FrameAE(nn.Module):
    def __init__(self, decoder_path=None):
        super().__init__()
        self.encoder, self.decoder = _encoder(), _decoder()
        self.encoder.load_state_dict(torch.load(ASSETS / "encoder.pth", map_location="cpu", weights_only=True))
        self.decoder.load_state_dict(torch.load(decoder_path or ASSETS / "decoder.pth", map_location="cpu", weights_only=True))
        self.encoder.requires_grad_(False)

    @torch.no_grad()
    def encode(self, rgb: torch.Tensor) -> torch.Tensor:
        """uint8 (N,H,W,3) -> latents (N,16,H/8,W/8)"""
        return self.encoder(rgb.permute(0, 3, 1, 2).float() / 255)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """latents -> float RGB (N,3,H,W), not clamped"""
        return self.decoder(z)

    @torch.no_grad()
    def decode_u8(self, z: torch.Tensor, batch: int = 64) -> torch.Tensor:
        out = [(self.decode(z[i:i + batch].float()).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1) for i in range(0, len(z), batch)]
        return torch.cat(out)


def to_int8(z: torch.Tensor) -> torch.Tensor:
    return (z * Q).round().clamp(-127, 127).to(torch.int8)


def from_int8(z: torch.Tensor) -> torch.Tensor:
    return z.float() / Q


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per image, inputs in [0, 1]."""
    return -10 * torch.log10(((a - b) ** 2).flatten(1).mean(1).clamp(min=1e-10))


def _edges(x):
    return x[..., 1:, :] - x[..., :-1, :], x[..., :, 1:] - x[..., :, :-1]


def finetune_decoder(ae: FrameAE, z: torch.Tensor, rgb: torch.Tensor, steps: int, batch: int, lr: float = 2e-4, seed: int = 0, amp=None, log=print):
    """z int8 (N,16,h,w) and rgb uint8 (N,H,W,3) stay on the CPU. Loss = L1 + L1 of image edges + L1 at half resolution."""
    dev = next(ae.parameters()).device
    opt = torch.optim.AdamW(ae.decoder.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (1 - 0.95 * s / max(steps, 1)))
    g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        i = torch.randint(0, len(z), (batch,), generator=g)
        x, y = from_int8(z[i].to(dev)), rgb[i].to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
            p = ae.decode(x)
        p = p.float()
        loss = F.l1_loss(p, y) + sum(F.l1_loss(a, b) for a, b in zip(_edges(p), _edges(y))) + 0.5 * F.l1_loss(F.avg_pool2d(p, 2), F.avg_pool2d(y, 2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ae.decoder.parameters(), 1.0)
        opt.step()
        sched.step()
        if (s + 1) % max(1, steps // 10) == 0:
            log(f"decoder step {s + 1}/{steps} loss {loss.item():.4f}")
