"""World-model training loop: resumable, time-planned, EMA, non-finite guard."""
from __future__ import annotations
import json, math, queue, signal, threading, time
from pathlib import Path
from typing import Dict, Optional
import torch

from ..training.checkpoint import atomic_torch_save
from ..training.ema import EMA
from .data import Store, Windows
from .flow import FlowConfig, training_loss
from .model import CausalVideoDiT, WMConfig, count_params


def amp_dtype(dev) -> Optional[torch.dtype]:
    return torch.bfloat16 if torch.device(dev).type == "cuda" and torch.cuda.is_bf16_supported() else None


class Prefetch:
    """Loads batches in a background thread, strictly in step order."""

    def __init__(self, win: Windows, start: int, stop: int, dev, depth: int = 6):
        self.q, self.dev, self.dead = queue.Queue(depth), torch.device(dev), False

        def work():
            try:
                for s in range(start, stop):
                    b = win.batch(s)
                    if self.dev.type == "cuda":
                        b = {k: v.pin_memory() for k, v in b.items()}
                    while not self.dead:
                        try:
                            self.q.put(b, timeout=0.5)
                            break
                        except queue.Full:
                            pass
                    if self.dead:
                        return
            except BaseException as e:  # hand the error to the training loop
                self.q.put(e)
        self.th = threading.Thread(target=work, daemon=True)
        self.th.start()

    def next(self) -> Dict[str, torch.Tensor]:
        b = self.q.get()
        if isinstance(b, BaseException):
            raise b
        return {k: v.to(self.dev, non_blocking=True) for k, v in b.items()}

    def close(self):
        self.dead = True


class WMTrainer:
    def __init__(self, mc: WMConfig, fc: FlowConfig, tc: Dict, seed: int, dev, run_dir, micro: int = 1, total: int = 1, log=print):
        self.mc, self.fc, self.tc, self.dev, self.dir, self.micro, self.total, self.log = mc, fc, tc, torch.device(dev), Path(run_dir), micro, total, log
        torch.manual_seed(seed)
        self.seed, self.model = seed, CausalVideoDiT(mc).to(self.dev)
        self.ema, self.amp = EMA(self.model, tc["ema"]), amp_dtype(dev)
        decay = [p for n, p in self.model.named_parameters() if p.ndim >= 2 and "table" not in n]
        rest = [p for n, p in self.model.named_parameters() if not (p.ndim >= 2 and "table" not in n)]
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc["weight_decay"]}, {"params": rest, "weight_decay": 0.0}], lr=tc["lr"],
                                     betas=(0.9, 0.99), fused=self.dev.type == "cuda")
        self.fwd, self.step, self.bad, self.stop, self.hist = self.model, 0, 0, False, []

    def compile(self):
        """Uses torch.compile for the training forward pass only; generation keeps the plain module (it needs the key/value cache)."""
        try:
            f = torch.compile(self.model)
            self._one(self._fake(), f).backward()
            self.fwd = f
        except Exception as e:
            self.log(f"torch.compile not usable, continuing without it: {type(e).__name__}")
        self.opt.zero_grad(set_to_none=True)

    def _fake(self, B: Optional[int] = None):
        B, T, c = B or self.tc["batch"] // self.micro, self.fc.window, self.mc
        return {"z": torch.randn(B, T, c.channels, c.height, c.width, device=self.dev), "act": torch.randn(B, T, c.act_dim, device=self.dev),
                "ev": torch.randn(B, T, c.ev_dim, device=self.dev), "start": torch.ones(B, dtype=torch.long, device=self.dev)}

    def _gen(self, step: int) -> torch.Generator:
        return torch.Generator(device=self.dev).manual_seed(self.seed * 1_000_003 + step)

    def _one(self, b, net=None, gen=None):
        with torch.autocast(self.dev.type, dtype=self.amp, enabled=self.amp is not None):
            return training_loss(net or self.fwd, b, self.fc, gen or self._gen(0))

    def lr(self, s: int) -> float:
        t = self.tc
        if s < t["warmup"]:
            return t["lr"] * (s + 1) / t["warmup"]
        p = min(1.0, (s - t["warmup"]) / max(1, self.total - t["warmup"]))
        return t["lr"] * (t["min_lr_ratio"] + (1 - t["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * p)))

    def update(self, b: Dict[str, torch.Tensor]) -> float:
        for g in self.opt.param_groups:
            g["lr"] = self.lr(self.step)
        gen, tot = self._gen(self.step), torch.zeros((), device=self.dev)
        for i in range(self.micro):
            m = {k: v.chunk(self.micro)[i] for k, v in b.items()}
            loss = self._one(m, gen=gen) / self.micro
            loss.backward()
            tot += loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tc["grad_clip"])
        if bool(torch.isfinite(gn)) and bool(torch.isfinite(tot)):
            self.opt.step()
            self.ema.update(self.model, self.step)
            self.bad = 0
        else:
            self.bad += 1
            if self.bad > 20:
                raise RuntimeError(f"more than 20 non-finite steps in a row at step {self.step}")
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        return float(tot)

    @torch.no_grad()
    def val(self, win: Windows, n: int = 8) -> float:
        tot = 0.0
        for i in range(n):
            b = {k: v.to(self.dev) for k, v in win.batch(i).items()}
            with torch.autocast(self.dev.type, dtype=self.amp, enabled=self.amp is not None):
                tot += float(training_loss(self.ema.model, b, self.fc, torch.Generator(device=self.dev).manual_seed(777 + i))) / n
        return tot

    # ------------------------------------------------------------------------------------------------ state
    def save(self):
        atomic_torch_save({"model": self.model.state_dict(), "ema": self.ema.state_dict(), "opt": self.opt.state_dict(), "step": self.step,
                           "total": self.total, "micro": self.micro, "hist": self.hist}, self.dir / "last.pt")

    def load(self):
        st = torch.load(self.dir / "last.pt", map_location=self.dev, weights_only=True)
        self.model.load_state_dict(st["model"]), self.ema.load_state_dict(st["ema"]), self.opt.load_state_dict(st["opt"])
        self.step, self.total, self.micro, self.hist = st["step"], st["total"], st["micro"], st["hist"]

    def best(self) -> CausalVideoDiT:
        st = torch.load(self.dir / "best.pt", map_location=self.dev, weights_only=True)
        self.ema.load_state_dict(st["ema"])
        self.log(f"using the EMA weights of step {st['step']} (val loss {st['val_loss']:.4f})")
        return self.ema.model

    def train(self, store: Store, preview=None) -> str:
        t, T = self.tc, self.fc.window
        win, vw = Windows(store, "train", T, t["batch"], self.seed, t["focus"]), Windows(store, "val", T, t["batch"], self.seed + 1, t["focus"])
        self.dir.mkdir(parents=True, exist_ok=True)
        old = {s: signal.signal(s, lambda *_: setattr(self, "stop", True)) for s in (signal.SIGINT, signal.SIGTERM)}
        feed, t0, s0, saved, acc, n = Prefetch(win, self.step, self.total, self.dev), time.time(), self.step, time.time(), 0.0, 0
        tl, sl = t0, s0
        try:
            while self.step < self.total and not self.stop:
                acc, n = acc + self.update(feed.next()), n + 1
                if self.step % t["log_every"] == 0 or self.step == self.total:
                    now = time.time()
                    r = {"step": self.step, "loss": acc / n, "lr": self.lr(self.step), "s_per_step": (now - tl) / max(1, self.step - sl),
                         "eta_h": (self.total - self.step) * (now - t0) / max(1, self.step - s0) / 3600}
                    if self.dev.type == "cuda":
                        r["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
                    with open(self.dir / "train.jsonl", "a") as f:
                        f.write(json.dumps(r) + "\n")
                    if self.step % (10 * t["log_every"]) == 0:
                        self.log(f"step {self.step}/{self.total} loss {r['loss']:.4f} {r['s_per_step']:.2f} s/step, {r['eta_h']:.1f} h left")
                    acc, n, tl, sl = 0.0, 0, now, self.step
                if self.step % t["val_every"] == 0 or self.step == self.total:
                    v = self.val(vw)
                    if v < min((h["val_loss"] for h in self.hist), default=math.inf):     # the evaluated model is the best one, not the last one
                        atomic_torch_save({"ema": self.ema.state_dict(), "step": self.step, "val_loss": v}, self.dir / "best.pt")
                    self.hist.append({"step": self.step, "val_loss": v})
                    self.log(f"step {self.step}: val loss (EMA) {v:.4f}")
                if preview and (self.step % t["preview_every"] == 0 or self.step == self.total):
                    preview(self.ema.model, self.step)
                    if self.dev.type == "cuda":
                        torch.cuda.empty_cache()
                if time.time() - saved > 60 * t["ckpt_minutes"]:
                    self.save()
                    saved = time.time()
        finally:
            feed.close()
            for s, h in old.items():
                signal.signal(s, h)
        self.save()
        return "interrupted" if self.stop and self.step < self.total else "completed"


def probe(mc: WMConfig, fc: FlowConfig, tc: Dict, dev, log=print, n: int = 12) -> Dict:
    """Measures seconds per optimizer step on random data with a throwaway model, and the micro-batch split that fits in memory."""
    cuda = torch.device(dev).type == "cuda"
    for micro in (1, 2, 4, 8):
        tr = None
        try:
            if cuda:
                torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
            tr = WMTrainer(mc, fc, tc, 0, dev, ".", micro=micro, total=1000, log=log)
            if tc["compile"] and cuda:
                tr.compile()
            b = tr._fake(tc["batch"])
            warm = 10 if cuda else 1
            for i in range(warm + n):
                if i == warm:
                    if cuda:
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                tr.update(b)
            if cuda:
                torch.cuda.synchronize()
            s = (time.perf_counter() - t0) / n
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None
            if cuda and peak > 0.82 * torch.cuda.get_device_properties(0).total_memory / 2 ** 30 and micro < 8:
                log(f"micro-batch split {micro} needs {peak:.1f} GB, too close to the limit for previews and validation, trying {2 * micro}")
                continue
            return {"s_per_step": s, "micro": micro, "peak_gb": peak, "compiled": tr.fwd is not tr.model, "params": count_params(tr.model)}
        except torch.cuda.OutOfMemoryError:
            log(f"micro-batch split {micro} does not fit, trying {2 * micro}")
        finally:
            del tr
            if cuda:
                torch.cuda.empty_cache()
    raise RuntimeError("the model does not fit in GPU memory even with 8 micro-batches")
