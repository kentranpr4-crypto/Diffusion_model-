"""Process-parallel vectorised environment (spawn + pipes; each worker steps several envs). Auto-resets finished episodes
and returns the final observation of truncated episodes so the learner can bootstrap their value."""
from __future__ import annotations
import multiprocessing as mp
import os
from typing import Dict, List
import numpy as np

from .env import POLICY_OBS_DIM, ResidualScenarioEnv


def _worker(conn, pools, mix, seeds, scale, repeat):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    envs = [ResidualScenarioEnv(pools, mix, s, scale, repeat) for s in seeds]
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(np.stack([e.reset() for e in envs]))
            elif cmd == "step":
                obs, rew, term, trunc, final, eps = [], [], [], [], [], []
                for e, u in zip(envs, data):
                    o, r, te, tr, ep = e.step(u)
                    final.append(o if tr and not te else None)
                    if te or tr:
                        eps.append(ep)
                        o = e.reset()
                    obs.append(o); rew.append(r); term.append(te); trunc.append(tr and not te)
                conn.send((np.stack(obs), np.array(rew, np.float32), np.array(term), np.array(trunc), final, eps))
            elif cmd == "stats":
                conn.send(sum(e.failed_resets for e in envs))
            elif cmd == "close":
                break
    finally:
        conn.close()


class SubprocVecEnv:
    def __init__(self, pools: Dict, mix: Dict[str, float], n_workers: int, envs_per_worker: int, seed: int,
                 residual_scale=None, action_repeat=None):
        from .env import DEFAULT_ACTION_REPEAT, DEFAULT_RESIDUAL_SCALE
        repeat = action_repeat or DEFAULT_ACTION_REPEAT
        scale = residual_scale or DEFAULT_RESIDUAL_SCALE
        ctx = mp.get_context("spawn")  # spawn: safe with an initialised CUDA context in the parent
        self.n_workers, self.k = n_workers, envs_per_worker
        self.num_envs = n_workers * envs_per_worker
        self.conns, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            seeds = [seed * 100_003 + w * envs_per_worker + j for j in range(envs_per_worker)]
            p = ctx.Process(target=_worker, args=(b, pools, mix, seeds, scale, repeat), daemon=True)
            p.start()
            b.close()
            self.conns.append(a)
            self.procs.append(p)
        self.obs_dim = POLICY_OBS_DIM

    def reset(self) -> np.ndarray:
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns])

    def step(self, actions: np.ndarray):
        for w, c in enumerate(self.conns):
            c.send(("step", actions[w * self.k:(w + 1) * self.k]))
        res = [c.recv() for c in self.conns]
        obs = np.concatenate([r[0] for r in res])
        rew = np.concatenate([r[1] for r in res])
        term = np.concatenate([r[2] for r in res])
        trunc = np.concatenate([r[3] for r in res])
        final: List = [f for r in res for f in r[4]]
        eps: List[dict] = [e for r in res for e in r[5]]
        return obs, rew, term, trunc, final, eps

    def failed_resets(self) -> int:
        for c in self.conns:
            c.send(("stats", None))
        return sum(c.recv() for c in self.conns)

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
