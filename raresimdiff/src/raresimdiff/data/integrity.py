"""Dataset integrity verification (hashes, finiteness, bounds, split separation, train-only statistics)."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import numpy as np

from ..scenarios import schema as S
from ..scenarios.codec import Normalizer, to_unit, unpack_to_spec
from ..utils.hashing import sha256_file, stable_json_hash
from ..utils.io import read_json
from .dataset import load_split
from .splits import SPLITS


def verify_dataset(data_dir: str | Path, check_stats: bool = True, check_files: bool = True) -> Dict:
    d = Path(data_dir)
    fails: List[str] = []
    checks: Dict[str, bool] = {}

    def check(name: str, ok: bool, msg: str = ""):
        checks[name] = bool(ok)
        if not ok:
            fails.append(f"{name}: {msg}")

    man = read_json(d / "dataset_manifest.json")
    if check_files:
        optional = lambda k: k.startswith("trajectories/") or k.startswith("scenarios_") or k == "rejects.jsonl.gz"  # noqa: E731
        bad = [k for k, h in man["files"].items()
               if ((not (d / k).exists()) and not optional(k)) or ((d / k).exists() and sha256_file(d / k) != h)]
        check("file_hashes", not bad, f"mismatching/missing: {bad[:5]}")
    fp = stable_json_hash({"files": {k: v for k, v in man["files"].items() if not k.startswith("trajectories/")},
                           "name": man["dataset_name"]})
    check("fingerprint", fp == man["fingerprint"], "fingerprint mismatch")
    splits = {s: load_split(d, s) for s in SPLITS}
    parents = {s: set(map(str, splits[s].parent_ids)) for s in SPLITS}
    ids = {s: set(map(str, splits[s].scenario_ids)) for s in SPLITS}
    leak = [(a, b) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:] if parents[a] & parents[b]]
    check("no_parent_leakage", not leak, f"parents shared across splits: {leak}")
    idleak = [(a, b) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:] if ids[a] & ids[b]]
    check("no_scenario_id_overlap", not idleak, str(idleak))
    allfp = []
    finite_ok, bounds_ok, mask_ok, sev_ok, rot_ok = True, True, True, True, True
    for s, sd in splits.items():
        n = len(sd)
        finite_ok &= bool(np.isfinite(sd.phys).all() and np.isfinite(sd.labels).all() and np.isfinite(sd.severity).all())
        if n == 0:
            continue
        u = np.stack([to_unit(p.astype(np.float64)) for p in sd.phys])
        w = sd.slot_mask[:, :, None] * S.CH_MASK[None]
        bounds_ok &= bool((np.abs(u) * w <= 1.0 + 1e-4).all())
        mask_ok &= bool((sd.slot_mask[:, 0] == 1).all() and ((sd.asset_ids > 0) == (sd.slot_mask[:, 1:1 + S.K_OBJ] > 0)).all())
        for i in range(min(n, 400)):
            for k in range(S.K_OBJ):
                if sd.slot_mask[i, 1 + k]:
                    r6 = sd.phys[i, 1 + k, 3:9].astype(np.float64)
                    R = S.rot6_to_matrix(r6)
                    rot_ok &= S.is_rotation(R, 1e-6) and np.allclose(S.matrix_to_rot6(R), r6, atol=1e-3)
            sp = unpack_to_spec(sd.phys[i].astype(np.float64), sd.slot_mask[i], sd.asset_ids[i], int(sd.task[i]),
                                int(sd.event[i]), int(sd.robot[i]), {v.name: float(sd.env[i][j]) for j, v in enumerate(S.ENV_VARS)},
                                "x", "x", 0)
            sev_ok &= abs(sp.severity - float(sd.severity[i])) < 1e-3
        keys = np.round(np.concatenate([sd.phys.reshape(n, -1), sd.env, sd.task[:, None], sd.event[:, None],
                                        sd.asset_ids], axis=1).astype(np.float64), 3)
        allfp += [hash(r.tobytes()) for r in keys]
    check("finite", finite_ok, "NaN/Inf in tensors")
    check("physical_bounds", bounds_ok, "values outside declared bounds")
    check("mask_consistency", mask_ok, "slot masks / asset ids inconsistent")
    check("rotations_valid_so3", rot_ok, "invalid rotation representation")
    check("severity_recomputes", sev_ok, "stored severity differs from f(params)")
    check("no_duplicates", len(allfp) == len(set(allfp)), "duplicate scenarios across dataset")
    check("counts_match_manifest", all(len(splits[s]) == man["counts"][s] for s in SPLITS), "counts differ from manifest")
    if check_stats:
        st = read_json(d / "preprocessing_stats.json")
        check("stats_computed_from_train", st["source"].get("computed_from") == "train" and
              st["source"].get("train_tensor_sha256") == man["files"]["tensors_train.npz"], "stats source mismatch")
        tr = splits["train"]
        norm = Normalizer.fit(tr.phys.astype(np.float64), tr.slot_mask.astype(np.float64))
        saved = Normalizer.from_json(st)
        check("stats_reproducible_from_train_only", np.allclose(norm.mean, saved.mean, atol=1e-5) and
              np.allclose(norm.std, saved.std, atol=1e-5), "stats do not match a refit on the train split")
    return {"ok": not fails, "failures": fails, "checks": checks, "fingerprint": man["fingerprint"],
            "counts": man["counts"]}
