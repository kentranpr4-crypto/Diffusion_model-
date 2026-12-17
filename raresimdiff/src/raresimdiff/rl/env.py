"""Residual-RL environment: action = clip(scripted_baseline(obs) + scale * clip(u, -1, 1)).

Why residual: the scripted baseline already solves nominal scenarios; residual RL (Johannink et al. 2019; Silver et al. 2018)
learns corrections for the rare events within a CPU-friendly budget, starting from baseline performance instead of zero.
Observation fed to the policy = raw 28-d observation + the 6-d baseline action (34-d).
The residual is a 10 Hz decision held for `action_repeat` 50 Hz control steps while the baseline keeps running at 50 Hz:
i.i.d. per-step exploration noise at 50 Hz was measured to destroy grasping (CPU pilot), held residuals do not.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence
import numpy as np

from ..scenarios import schema as S
from ..simulation.base import ACT_DIM, OBS_DIM
from ..simulation.controllers import ScriptedBaseline
from ..simulation.mujoco_backend import MuJoCoBackend
from .pools import pool_len, spec_at

POLICY_OBS_DIM = OBS_DIM + ACT_DIM
DEFAULT_RESIDUAL_SCALE = (0.3, 0.3, 0.3, 0.3, 0.3, 0.5)
DEFAULT_ACTION_REPEAT = 5


class ResidualScenarioEnv:
    def __init__(self, pools: Dict[str, Dict[str, np.ndarray]], mix: Dict[str, float], seed: int,
                 residual_scale: Sequence[float] = DEFAULT_RESIDUAL_SCALE, action_repeat: int = DEFAULT_ACTION_REPEAT,
                 contact_penalty: float = 0.2, residual_penalty: float = 0.05):
        self.pools = {k: v for k, v in pools.items() if pool_len(v) > 0}
        names = [k for k in mix if k in self.pools and mix[k] > 0]
        if not names:
            raise ValueError("no non-empty pool in the mixture")
        p = np.array([mix[k] for k in names], float)
        self.mix_names, self.mix_p = names, p / p.sum()
        self.rng = np.random.default_rng(seed)
        self.scale = np.asarray(residual_scale, np.float64)
        self.repeat = max(1, int(action_repeat))
        # training-only shaping (evaluation metrics never use reward): discourage contact violations and needless deviation
        self.contact_penalty, self.residual_penalty = float(contact_penalty), float(residual_penalty)
        self.backend = MuJoCoBackend()
        self.base = ScriptedBaseline()
        self.failed_resets = 0
        self.spec: Optional[S.ScenarioSpec] = None

    def _sample_spec(self):
        name = self.mix_names[int(self.rng.choice(len(self.mix_names), p=self.mix_p))]
        pool = self.pools[name]
        i = int(self.rng.integers(0, pool_len(pool)))
        return name, spec_at(pool, i, seed=int(self.rng.integers(0, 2**31 - 1)))  # fresh perception noise per episode

    def reset_with(self, spec: S.ScenarioSpec, pool_name: str = "fixed") -> np.ndarray:
        self.spec, self.pool_name = spec, pool_name
        obs = self.backend.reset(spec)
        self.base.reset()
        self.ret, self.length = 0.0, 0
        return self._policy_obs(obs)

    def reset(self) -> np.ndarray:
        for _ in range(20):
            name, spec = self._sample_spec()
            try:
                return self.reset_with(spec, name)
            except Exception:  # defensive: a pool scenario that no longer compiles
                self.failed_resets += 1
        raise RuntimeError("20 consecutive failed resets")

    def _policy_obs(self, obs: np.ndarray) -> np.ndarray:
        self.obs_raw = obs
        self.base_action = self.base.act(obs)
        return np.concatenate([obs, self.base_action]).astype(np.float32)

    def step(self, u: np.ndarray):
        r = np.clip(np.asarray(u, np.float64), -1.0, 1.0) * self.scale
        rew_sum, term, trunc = -self.residual_penalty * float(np.mean(np.clip(np.asarray(u, np.float64), -1, 1) ** 2)), False, False
        for _ in range(self.repeat):  # residual held; baseline recomputed every 50 Hz control step
            a = np.clip(self.base_action + r, -1.0, 1.0)
            obs, rew, term, trunc, info = self.backend.step(a)
            c = info["contacts"]
            rew_sum += rew - self.contact_penalty * float(c["robot_clutter"] > 0 or c["robot_obstacle"] > 0)
            pobs = self._policy_obs(obs)
            if term or trunc:
                break
        self.ret += rew_sum
        self.length += 1
        ep = None
        if term or trunc:
            m = self.backend.get_metrics()
            sp = self.spec
            ep = {"scenario_id": sp.scenario_id, "pool": self.pool_name, "task": sp.task, "event": S.EVENTS[sp.event],
                  "severity": float(sp.severity), "success": bool(m["success"]), "reason": m["termination_reason"],
                  "violation": bool(m["robot_obstacle_contact_steps"] > 0 or m["robot_clutter_contact_steps"] > 0),
                  "triggered": bool(m["event_triggered"]), "return": float(self.ret), "length": int(self.length),
                  "truncated": bool(trunc and not term)}
        return pobs, float(rew_sum), bool(term), bool(trunc), ep
