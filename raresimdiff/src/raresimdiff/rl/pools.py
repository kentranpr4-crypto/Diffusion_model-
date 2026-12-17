"""Scenario pools for the downstream study, stored as compact packed arrays (cheap to share with worker processes).

Pools:
  base        : procedural TRAIN-split scenarios (all severities)          -> every arm
  proc_extra  : procedural scenarios at requested (event, severity) pairs  -> arm "procedural"
  diff_extra  : diffusion-generated scenarios at the SAME requests          -> arm "diffusion"
  eval_*      : held-out TEST / OOD_TEST parents (never used for training)
Both extra pools pass the identical validator (geometry + MuJoCo settle + event dry-run), so they differ only in the generator.
"""
from __future__ import annotations
import gzip, json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..scenarios import schema as S
from ..scenarios.codec import env_vector, pack_spec, unpack_to_spec
from ..scenarios.generator import make_parent, make_variant
from ..utils.hashing import sha256_bytes
from ..utils.seeding import derive_seed, rng_from

POOL_KEYS = ("phys", "slot_mask", "asset_ids", "task", "event", "robot", "severity", "env", "scenario_ids", "parent_ids")


def empty_pool() -> Dict[str, np.ndarray]:
    return {"phys": np.zeros((0, S.L, S.D), np.float32), "slot_mask": np.zeros((0, S.L), np.uint8),
            "asset_ids": np.zeros((0, S.K_OBJ), np.int8), "task": np.zeros(0, np.int8), "event": np.zeros(0, np.int8),
            "robot": np.zeros(0, np.int8), "severity": np.zeros(0, np.float32), "env": np.zeros((0, S.E), np.float32),
            "scenario_ids": np.zeros(0, "U64"), "parent_ids": np.zeros(0, "U64")}


def pool_from_specs(specs: Sequence[S.ScenarioSpec]) -> Dict[str, np.ndarray]:
    if not specs:
        return empty_pool()
    packed = [pack_spec(s) for s in specs]
    return {"phys": np.stack([p[0] for p in packed]).astype(np.float32),
            "slot_mask": np.stack([p[1] for p in packed]).astype(np.uint8),
            "asset_ids": np.stack([p[2] for p in packed]).astype(np.int8),
            "task": np.array([s.task for s in specs], np.int8), "event": np.array([s.event for s in specs], np.int8),
            "robot": np.array([s.robot_profile for s in specs], np.int8),
            "severity": np.array([s.severity for s in specs], np.float32),
            "env": np.stack([env_vector(s.env) for s in specs]).astype(np.float32),
            "scenario_ids": np.array([s.scenario_id for s in specs], "U64"),
            "parent_ids": np.array([s.parent_id for s in specs], "U64")}


def pool_from_split(data_dir: str | Path, split: str, max_n: Optional[int] = None, seed: int = 0,
                    min_severity: Optional[float] = None) -> Dict[str, np.ndarray]:
    z = np.load(Path(data_dir) / f"tensors_{split}.npz", allow_pickle=False)
    idx = np.arange(len(z["phys"]))
    if min_severity is not None:
        idx = idx[(z["severity"][idx] >= min_severity) & (z["event"][idx] != 0)]
    if max_n is not None and len(idx) > max_n:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_n, replace=False))
    out = {k: z[k][idx] for k in POOL_KEYS}
    out["scenario_ids"] = out["scenario_ids"].astype("U64")
    out["parent_ids"] = out["parent_ids"].astype("U64")
    return out


def pool_len(pool) -> int:
    return int(len(pool["phys"]))


def spec_at(pool, i: int, seed: Optional[int] = None) -> S.ScenarioSpec:
    sid = str(pool["scenario_ids"][i])
    env = {v.name: float(pool["env"][i][j]) for j, v in enumerate(S.ENV_VARS)}
    s = derive_seed("eval-seed", sid) % (2**31 - 1) if seed is None else int(seed)
    return unpack_to_spec(pool["phys"][i].astype(np.float64), pool["slot_mask"][i].astype(np.float64), pool["asset_ids"][i],
                          int(pool["task"][i]), int(pool["event"][i]), int(pool["robot"][i]), env, sid,
                          str(pool["parent_ids"][i]), s)


def specs_from_pool(pool) -> List[S.ScenarioSpec]:
    return [spec_at(pool, i) for i in range(pool_len(pool))]


def concat_pools(pools: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    pools = [p for p in pools if pool_len(p)]
    if not pools:
        return empty_pool()
    return {k: np.concatenate([p[k] for p in pools]) for k in POOL_KEYS}


def save_pool(pool, path: str | Path, meta: Optional[dict] = None) -> dict:
    from ..utils.io import save_npz_deterministic, write_json
    path = Path(path)
    save_npz_deterministic(path, **pool)
    info = {"path": path.name, "n": pool_len(pool), "sha256": sha256_bytes(path.read_bytes()),
            "events": {S.EVENTS[e]: int((pool["event"] == e).sum()) for e in range(len(S.EVENTS))},
            "severity_mean": float(pool["severity"].mean()) if pool_len(pool) else None, **(meta or {})}
    write_json(str(path) + ".meta.json", info)
    return info


def load_pool(path: str | Path) -> Dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in POOL_KEYS}


# ---------------------------------------------------------------------------------------- requests
def request_plan(n: int, event_weights: Dict[str, float], sev_lo: float, sev_hi: float, seed: int) -> List[Tuple[int, float]]:
    """(event, severity) requests shared by BOTH extra pools (matched conditions)."""
    rng = rng_from("requests", seed)
    names = list(event_weights)
    p = np.array([event_weights[k] for k in names], float)
    ev = rng.choice(len(names), size=n, p=p / p.sum())
    sev = rng.uniform(sev_lo, sev_hi, size=n)
    return [(S.EVENTS.index(names[e]), float(s)) for e, s in zip(ev, sev)]


def procedural_candidates(requests: Sequence[Tuple[int, float]], base_seed: int, round_idx: int = 0) -> List[S.ScenarioSpec]:
    out = []
    for k, (e, s) in enumerate(requests):
        rng = rng_from("proc-extra", base_seed, round_idx, k)
        tasks = S.EVENT_TASKS[S.EVENTS[e]]
        t = tasks[int(rng.integers(0, len(tasks)))]
        parent = make_parent(int(rng.integers(0, 2**31 - 1)), base_seed=base_seed + 7000 + round_idx, ood=False, task=t)
        sp = make_variant(parent, e, s, seed=int(rng.integers(0, 2**31 - 1)), variant_idx=k)
        sp.scenario_id = f"proc-r{round_idx}-{k:06d}"
        sp.parent_id = f"proc-parent-r{round_idx}-{k:06d}"
        sp.provenance["requested_severity"] = float(s)
        out.append(sp)
    return out


def build_extra_pool(kind: str, requests: Sequence[Tuple[int, float]], workers: int, base_seed: int,
                     checkpoint: Optional[str] = None, device: str = "cpu", max_rounds: int = 4,
                     ddim_steps: Optional[int] = None, cfg_scale: Optional[float] = None) -> Tuple[Dict[str, np.ndarray], dict]:
    """Generate -> validate (identical validator for both kinds) -> keep accepted; re-request the missing ones
    for up to `max_rounds` rounds. Returns (pool, stats)."""
    from ..evaluation.sim_eval import simulate_candidates
    from ..validation.pipeline import Candidate
    pending = list(enumerate(requests))
    accepted: Dict[int, S.ScenarioSpec] = {}
    stats = {"kind": kind, "requested": len(requests), "generated": 0, "accepted": 0, "rounds": 0, "reject_reasons": {}}
    model = None
    for rnd in range(max_rounds):
        if not pending:
            break
        stats["rounds"] = rnd + 1
        reqs = [r for _, r in pending]
        if kind == "procedural":
            specs = procedural_candidates(reqs, base_seed, rnd)
            cands = [Candidate(s, 0.0, sev) for s, (_, sev) in zip(specs, reqs)]
        elif kind == "diffusion":
            if model is None:
                from ..training.export import load_generator
                model, dcfg, norm, prior, support, meta = load_generator(checkpoint, device)
            cands = sample_multi(model, dcfg, norm, prior, reqs, seed=base_seed + 31 * rnd, device=device,
                                 ddim_steps=ddim_steps, cfg_scale=cfg_scale, prefix=f"diff-r{rnd}")
        else:
            raise ValueError(kind)
        stats["generated"] += len(cands)
        res = simulate_candidates(cands, workers=workers, rollout=False, dedupe=True)
        nxt = []
        for (slot, req), (spec, info) in zip(pending, res):
            if info["accepted"]:
                spec.provenance["requested_severity"] = float(req[1])
                accepted[slot] = spec
            else:
                nxt.append((slot, req))
                for r in info["reasons"]:
                    stats["reject_reasons"][r] = stats["reject_reasons"].get(r, 0) + 1
        pending = nxt
    stats["accepted"] = len(accepted)
    stats["accept_rate_first_round"] = None
    stats["shortfall"] = len(pending)
    stats["acceptance_overall"] = len(accepted) / max(stats["generated"], 1)
    specs = [accepted[k] for k in sorted(accepted)]
    return pool_from_specs(specs), stats


def sample_multi(model, diff_cfg, normalizer, prior, requests: Sequence[Tuple[int, float]], seed: int, device: str = "cpu",
                 ddim_steps: Optional[int] = None, cfg_scale: Optional[float] = None, prefix: str = "diff", batch: int = 1024):
    """Diffusion sampling for a list of (event, severity) requests (per-sample severity)."""
    import torch
    from ..diffusion.gaussian import GaussianDiffusion
    from ..validation.pipeline import decode_candidates
    dev = torch.device(device)
    diffusion = GaussianDiffusion(diff_cfg.num_timesteps, diff_cfg.schedule, diff_cfg.prediction, 0.0, diff_cfg.clip_x0).to(dev)
    lo, hi = (torch.from_numpy(a).to(dev) for a in normalizer.x0_limits())
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    out = []
    by_event: Dict[int, List[int]] = {}
    for i, (e, _) in enumerate(requests):
        by_event.setdefault(e, []).append(i)
    slots: Dict[int, object] = {}
    for e, idxs in sorted(by_event.items()):
        for b0 in range(0, len(idxs), batch):
            part = idxs[b0:b0 + batch]
            c = prior.sample(e, len(part), rng)
            c["severity"] = np.array([requests[i][1] for i in part], np.float32)
            cond = {k: torch.from_numpy(v).to(dev) for k, v in c.items()}
            x = diffusion.ddim_sample(model, cond, lo, hi, steps=ddim_steps or diff_cfg.ddim_steps, eta=diff_cfg.ddim_eta,
                                      cfg_scale=cfg_scale if cfg_scale is not None else diff_cfg.cfg_scale, generator=gen)
            cands = decode_candidates(x.cpu().numpy(), c, normalizer, prefix=f"{prefix}-e{e}-{b0}", seed=seed)
            for i, cd in zip(part, cands):
                cd.spec.scenario_id = f"{prefix}-{i:06d}"
                cd.spec.parent_id = f"{prefix}-parent-{i:06d}"
                slots[i] = cd
    return [slots[i] for i in range(len(requests))]
