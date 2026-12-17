"""Minimal, dependency-free PPO (clipped objective, GAE, obs normalisation, truncation bootstrapping) for residual control.
Single-file implementation in the style of CleanRL so every training detail is auditable."""
from __future__ import annotations
import json, math, os, random, time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn

from ..training.checkpoint import atomic_torch_save
from ..utils.io import write_json
from .env import DEFAULT_ACTION_REPEAT, DEFAULT_RESIDUAL_SCALE, POLICY_OBS_DIM
from .vec_env import SubprocVecEnv

ACT = 6


@dataclass
class PPOConfig:
    total_steps: int = 1_200_000          # policy DECISIONS (10 Hz); each = action_repeat 50 Hz control steps
    n_workers: int = 4
    envs_per_worker: int = 4
    rollout_len: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 3e-4
    anneal_lr: bool = True
    update_epochs: int = 5
    n_minibatches: int = 8
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    hidden: int = 256
    init_log_std: float = -2.5           # std 0.08: larger i.i.d. exploration measurably destroys grasping
    reward_scale: float = 0.1
    residual_scale: List[float] = field(default_factory=lambda: list(DEFAULT_RESIDUAL_SCALE))
    action_repeat: int = DEFAULT_ACTION_REPEAT
    ckpt_every_updates: int = 25
    device: str = "auto"


class RunningMeanStd:
    def __init__(self, shape):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x: np.ndarray):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)

    def state(self):
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": float(self.count)}

    def load(self, s):
        self.mean, self.var, self.count = np.array(s["mean"]), np.array(s["var"]), float(s["count"])


def _layer(i, o, std=math.sqrt(2)):
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.zeros_(l.bias)
    return l


class Agent(nn.Module):
    def __init__(self, hidden: int = 256, init_log_std: float = -1.0):
        super().__init__()
        self.critic = nn.Sequential(_layer(POLICY_OBS_DIM, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(), _layer(hidden, 1, 1.0))
        self.actor = nn.Sequential(_layer(POLICY_OBS_DIM, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(), _layer(hidden, ACT, 0.01))
        self.log_std = nn.Parameter(torch.full((ACT,), float(init_log_std)))

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        return torch.distributions.Normal(self.actor(x), self.log_std.exp().expand(x.shape[0], ACT))

    def act(self, x, action=None):
        d = self.dist(x)
        if action is None:
            action = d.sample()
        return action, d.log_prob(action).sum(-1), d.entropy().sum(-1), self.value(x)

    def mean_action(self, x):
        return self.actor(x)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train_ppo(cfg: PPOConfig, pools: Dict, mix: Dict[str, float], seed: int, run_dir: str | Path, resume: bool = False,
              log: Callable[[str], None] = print, stop_flag: Optional[Callable[[], bool]] = None) -> Dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ck = run_dir / "last.pt"
    dev = _device(cfg.device)
    random.seed(seed); np.random.seed(seed % 2**32); torch.manual_seed(seed)
    agent = Agent(cfg.hidden, cfg.init_log_std).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    rms = RunningMeanStd(POLICY_OBS_DIM)
    start_update, global_step, history = 0, 0, []
    if resume and ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        agent.load_state_dict(st["agent"]); opt.load_state_dict(st["opt"]); rms.load(st["rms"])
        start_update, global_step, history = st["update"], st["global_step"], st["history"]
        torch.set_rng_state(st["torch_rng"]); np.random.set_state(st["np_rng"])
        log(f"  resumed PPO at update {start_update} (step {global_step}); in-flight episodes restart")
    envs = SubprocVecEnv(pools, mix, cfg.n_workers, cfg.envs_per_worker, seed + 7919 * (start_update + 1), cfg.residual_scale,
                         cfg.action_repeat)
    N, T = envs.num_envs, cfg.rollout_len
    batch = N * T
    mb = max(1, batch // cfg.n_minibatches)
    n_updates = max(1, cfg.total_steps // batch)
    obs_buf = torch.zeros((T, N, POLICY_OBS_DIM), device=dev)
    act_buf = torch.zeros((T, N, ACT), device=dev)
    logp_buf, rew_buf, done_buf, val_buf = (torch.zeros((T, N), device=dev) for _ in range(4))
    raw = envs.reset()
    t0 = time.time()
    eps_window: List[dict] = []
    status = "completed"

    def save(tag="last"):
        atomic_torch_save({"agent": agent.state_dict(), "opt": opt.state_dict(), "rms": rms.state(), "update": update + 1,
                           "global_step": global_step, "history": history, "cfg": asdict(cfg), "seed": seed, "mix": mix,
                           "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state()}, run_dir / f"{tag}.pt")
    update = start_update - 1
    try:
        for update in range(start_update, n_updates):
            if cfg.anneal_lr:
                opt.param_groups[0]["lr"] = cfg.lr * (1.0 - update / n_updates)
            for t in range(T):
                rms.update(raw)
                o = torch.from_numpy(rms.normalize(raw)).to(dev)
                with torch.no_grad():
                    a, logp, _, v = agent.act(o)
                nraw, r, term, trunc, final, eps = envs.step(a.cpu().numpy())
                r = r * cfg.reward_scale
                if trunc.any():  # bootstrap the value of time-limit truncations
                    idx = np.where(trunc)[0]
                    fo = torch.from_numpy(rms.normalize(np.stack([final[i] for i in idx]))).to(dev)
                    with torch.no_grad():
                        r[idx] += cfg.gamma * agent.value(fo).cpu().numpy()
                obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = o, a, logp, v
                rew_buf[t] = torch.from_numpy(r).to(dev)
                done_buf[t] = torch.from_numpy((term | trunc).astype(np.float32)).to(dev)
                eps_window += eps
                raw = nraw
                global_step += N
            with torch.no_grad():
                nv = agent.value(torch.from_numpy(rms.normalize(raw)).to(dev))
                adv = torch.zeros_like(rew_buf)
                last = torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    nxt_v = nv if t == T - 1 else val_buf[t + 1]
                    nonterm = 1.0 - done_buf[t]
                    delta = rew_buf[t] + cfg.gamma * nxt_v * nonterm - val_buf[t]
                    last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                    adv[t] = last
                ret = adv + val_buf
            bo, ba, bl = obs_buf.reshape(-1, POLICY_OBS_DIM), act_buf.reshape(-1, ACT), logp_buf.reshape(-1)
            badv, bret, bval = adv.reshape(-1), ret.reshape(-1), val_buf.reshape(-1)
            kls, clipfracs = [], []
            stop = False
            for ep_i in range(cfg.update_epochs):
                perm = torch.randperm(batch, device=dev)
                for s in range(0, batch, mb):
                    j = perm[s:s + mb]
                    _, nl, ent, nvv = agent.act(bo[j], ba[j])
                    ratio = (nl - bl[j]).exp()
                    with torch.no_grad():
                        kl = ((ratio - 1) - (nl - bl[j])).mean()
                        kls.append(kl.item()); clipfracs.append(((ratio - 1).abs() > cfg.clip_coef).float().mean().item())
                    a_ = badv[j]
                    a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                    vl = 0.5 * ((nvv - bret[j]) ** 2).mean()
                    loss = pg + cfg.vf_coef * vl - cfg.ent_coef * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    opt.step()
                if cfg.target_kl and np.mean(kls[-max(1, batch // mb):]) > cfg.target_kl:
                    stop = True
                    break
            if not all(torch.isfinite(p).all() for p in agent.parameters()):
                status = "failed_nonfinite"
                break
            el = time.time() - t0
            rec = {"update": update + 1, "global_step": global_step, "sps": global_step / max(el, 1e-9) if not resume else None,
                   "wall_s": el, "episodes": len(eps_window), "kl": float(np.mean(kls)), "clipfrac": float(np.mean(clipfracs)),
                   "value_loss": float(vl.item()), "log_std_mean": float(agent.log_std.mean().item()), "kl_early_stop": stop}
            if eps_window:
                rec["success_rate"] = float(np.mean([e["success"] for e in eps_window]))
                rec["return_mean"] = float(np.mean([e["return"] for e in eps_window]))
                for pname in sorted(set(e["pool"] for e in eps_window)):
                    sub = [e["success"] for e in eps_window if e["pool"] == pname]
                    rec[f"success_{pname}"] = float(np.mean(sub))
            history.append(rec)
            with open(run_dir / "train.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            eps_window = []
            if (update + 1) % cfg.ckpt_every_updates == 0:
                save()
            if stop_flag is not None and stop_flag():
                status = "interrupted"
                break
    finally:
        envs.close()
    save()
    if status == "completed":
        save("final")
    out = {"status": status, "updates": update + 1, "n_updates": n_updates, "global_step": global_step,
           "wall_s": time.time() - t0, "batch": batch, "num_envs": N}
    write_json(run_dir / "summary.json", out)
    return out


def load_policy(path: str | Path, device: str = "cpu"):
    st = torch.load(path, map_location=device, weights_only=False)
    agent = Agent(st["cfg"]["hidden"], st["cfg"]["init_log_std"])
    agent.load_state_dict(st["agent"])
    agent.eval()
    rms = RunningMeanStd(POLICY_OBS_DIM)
    rms.load(st["rms"])
    return agent, rms, st["cfg"]
