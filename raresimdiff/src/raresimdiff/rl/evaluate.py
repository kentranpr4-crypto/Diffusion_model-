"""Deterministic policy evaluation on fixed held-out scenario sets, with hierarchical bootstrap confidence intervals."""
from __future__ import annotations
import multiprocessing as mp
import os
from typing import Dict, List, Optional, Sequence
import numpy as np

from .env import DEFAULT_ACTION_REPEAT, DEFAULT_RESIDUAL_SCALE, ResidualScenarioEnv
from .pools import pool_len, spec_at

SEV_BINS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0001))
_G: Dict = {}


def _init(pool, policy_path, scale, repeat):
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    _G["pool"], _G["scale"] = pool, scale
    _G["env"] = ResidualScenarioEnv({"eval": pool}, {"eval": 1.0}, seed=0, residual_scale=scale, action_repeat=repeat)
    if policy_path:
        from .ppo import load_policy
        _G["agent"], _G["rms"], _ = load_policy(policy_path)
    else:
        _G["agent"] = None


def _run(indices):
    import torch
    env, agent = _G["env"], _G["agent"]
    out = []
    for i in indices:
        o = env.reset_with(spec_at(_G["pool"], int(i)), "eval")
        while True:
            if agent is None:
                u = np.zeros(6)
            else:
                with torch.no_grad():
                    u = agent.mean_action(torch.from_numpy(_G["rms"].normalize(o[None]))).numpy()[0]
            o, _, te, tr, ep = env.step(u)
            if te or tr:
                ep["index"] = int(i)
                out.append(ep)
                break
    return out


def evaluate(pool, policy_path: Optional[str], workers: int, scale=None, action_repeat=None) -> List[dict]:
    scale = scale or DEFAULT_RESIDUAL_SCALE
    action_repeat = action_repeat or DEFAULT_ACTION_REPEAT
    n = pool_len(pool)
    chunks = [list(range(s, min(s + 25, n))) for s in range(0, n, 25)]
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(pool, policy_path, scale, action_repeat)) as p:
        res = p.map(_run, chunks)
    eps = sorted((e for r in res for e in r), key=lambda e: e["index"])
    return eps


def summarize(eps: List[dict]) -> Dict:
    s = np.array([e["success"] for e in eps], float)
    out = {"n": len(eps), "task_completion_rate": float(s.mean()) if len(s) else None,
           "violation_rate": float(np.mean([e["violation"] for e in eps])) if eps else None}
    out["failure_rate_by_event"] = {ev: float(1 - np.mean([e["success"] for e in eps if e["event"] == ev]))
                                    for ev in sorted(set(e["event"] for e in eps))}
    trig = [e["success"] for e in eps if e["triggered"] and e["event"] != "nominal"]
    out["recovery_success_rate"] = float(np.mean(trig)) if trig else None
    nom = [e["success"] for e in eps if e["event"] == "nominal"]
    out["nominal_success_rate"] = float(np.mean(nom)) if nom else None
    out["success_by_severity_bin"] = {f"{lo:.2f}-{min(hi, 1):.2f}": (float(np.mean(v)) if (v := [e["success"] for e in eps
                                       if lo <= e["severity"] < hi]) else None) for lo, hi in SEV_BINS}
    return out


def success_matrix(runs: Sequence[List[dict]]) -> np.ndarray:
    """(n_seeds, n_scenarios) success matrix; all runs must be on the same ordered eval set."""
    return np.array([[e["success"] for e in r] for r in runs], float)


def boot_ci(M: np.ndarray, n_boot: int = 2000, seed: int = 0, mask: Optional[np.ndarray] = None):
    """Hierarchical bootstrap (seeds, then scenarios) of the mean success. Returns (mean, lo95, hi95)."""
    rng = np.random.default_rng(seed)
    if mask is not None:
        M = M[:, mask]
    S_, N = M.shape
    if N == 0:
        return (None, None, None)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        si = rng.integers(0, S_, S_)
        ni = rng.integers(0, N, N)
        bs[b] = M[np.ix_(si, ni)].mean()
    return float(M.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_diff(A: np.ndarray, B: np.ndarray, n_boot: int = 2000, seed: int = 0, mask: Optional[np.ndarray] = None):
    """Paired-over-scenarios, independent-over-seeds bootstrap of mean(A) - mean(B). Returns (diff, lo95, hi95, p_le_0)."""
    rng = np.random.default_rng(seed)
    if mask is not None:
        A, B = A[:, mask], B[:, mask]
    N = A.shape[1]
    if N == 0:
        return (None, None, None, None)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        ni = rng.integers(0, N, N)
        ai = rng.integers(0, A.shape[0], A.shape[0])
        bi = rng.integers(0, B.shape[0], B.shape[0])
        bs[b] = A[np.ix_(ai, ni)].mean() - B[np.ix_(bi, ni)].mean()
    return float(A.mean() - B.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float((bs <= 0).mean())
