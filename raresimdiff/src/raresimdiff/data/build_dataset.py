"""Build the simulation dataset: procedural scenarios -> validation -> MuJoCo rollout (baseline controller) -> files."""
from __future__ import annotations
import argparse, json, multiprocessing as mp, os, platform, time
from pathlib import Path
from typing import Dict, List
import numpy as np

from .. import ROBOT_VERSION, SIM_VERSION, __version__
from ..scenarios import schema as S
from ..scenarios.codec import Normalizer, pack_spec, env_vector
from ..scenarios.generator import variants_for_parent_index
from ..simulation.controllers import ScriptedBaseline
from ..simulation.mjcf import SimConfig
from ..simulation.mujoco_backend import MAX_SPEED, MuJoCoBackend, STATE_DIM
from ..simulation.rollout import run_episode
from ..utils.config import load_config
from ..utils.hashing import sha256_file, stable_json_hash
from ..utils.io import open_gzip_text_deterministic, save_npz_deterministic, write_json
from ..utils.seeding import derive_seed
from ..validation import reasons as R
from ..validation.geometry import validate_geometry
from ..validation.pipeline import scenario_fingerprint
from .splits import SPLITS, assign_split

TERM_CODES = {"success": 0, "grasp_failed": 1, "object_dropped": 2, "collision_obstacle": 3, "timeout": 4,
              "numerical_instability": 5, "max_steps": 6, "running": 7}
LABEL_COLS = ("max_penetration", "robot_obstacle_contact_steps", "robot_clutter_contact_steps",
              "finger_target_contact_steps", "max_object_height", "event_triggered", "steps", "sim_time", "max_speed",
              "initial_penetration")
TRAJ_T = {0: 46, 1: 101}


def _sim_cfg(d: dict) -> SimConfig:
    c = SimConfig()
    for k, v in (d or {}).items():
        if hasattr(c, k):
            setattr(c, k, v)
    return c


def process_chunk(args):
    (parent_idx, vpp, base_seed, ood_frac, weights, sim_d, fracs, split_fracs, rep_thr, pen_tol) = args
    backend = MuJoCoBackend(_sim_cfg(sim_d))
    ctl = ScriptedBaseline()
    recs = []
    for i in parent_idx:
        for spec in variants_for_parent_index(i, vpp, base_seed, ood_frac, weights):
            ood = bool(spec.provenance.get("ood_parent", False))
            split = assign_split(spec.parent_id, ood, split_fracs)
            rec = {"spec": spec.to_dict(), "split": split, "reasons": [], "label": None, "traj": None}
            g = validate_geometry(spec)
            if g:
                rec["reasons"] = g
                recs.append(rec)
                continue
            try:
                res = run_episode(backend, spec, ctl)
            except Exception as e:  # pragma: no cover - defensive
                rec["reasons"] = [R.MJCF_COMPILE_ERROR]
                rec["error"] = str(e)[:200]
                recs.append(rec)
                continue
            st = backend.settle_stats
            reasons = []
            if not st["finite"]:
                reasons.append(R.NAN_STATE)
            if st["max_penetration"] > pen_tol:
                reasons.append(R.INITIAL_PENETRATION)
            if st["robot_contacts"] > 0:
                reasons.append(R.INITIAL_ROBOT_CONTACT)
            if st["max_obj_speed"] > 0.05:
                reasons.append(R.UNSTABLE_SETTLE)
            if not st["on_support"]:
                reasons.append(R.OFF_SUPPORT)
            if res.metrics["nan_detected"] or res.metrics["max_speed"] > MAX_SPEED:
                reasons.append(R.EPISODE_UNSTABLE)
            if reasons:
                rec["reasons"] = reasons
                recs.append(rec)
                continue
            m = res.metrics
            lab = [float(m["max_penetration"]), m["robot_obstacle_contact_steps"], m["robot_clutter_contact_steps"],
                   m["finger_target_contact_steps"], m["max_object_height"], float(m["event_triggered"]), res.steps,
                   res.sim_time, m["max_speed"], m["initial_penetration"]]
            rec["label"] = {"success": bool(res.success), "term": TERM_CODES.get(res.termination_reason, 7),
                            "term_name": res.termination_reason, "cols": lab}
            keep = (derive_seed("traj", spec.scenario_id) % 10_000) / 10_000.0 < fracs.get(split, 0.0)
            if keep:
                rec["traj"] = (res.traj_states, res.traj_actions, res.traj_rewards)
            recs.append(rec)
    return recs


def build_dataset(cfg_dir: str, out_dir: str | None = None, n_parents: int | None = None, variants: int | None = None,
                  workers: int | None = None, base_seed: int | None = None, quiet: bool = False) -> dict:
    cfg = load_config(cfg_dir)
    ds = dict(cfg.dataset)
    if n_parents is not None:
        ds["n_parents"] = n_parents
    if variants is not None:
        ds["variants_per_parent"] = variants
    if workers is not None:
        ds["workers"] = workers
    if base_seed is not None:
        ds["base_seed"] = base_seed
    out = Path(out_dir or ds["out_dir"])
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; refusing to overwrite an existing dataset")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    npar, vpp, nw = int(ds["n_parents"]), int(ds["variants_per_parent"]), int(ds["workers"])
    chunk = max(1, min(50, npar // max(1, nw * 4)))
    chunks = [list(range(i, min(i + chunk, npar))) for i in range(0, npar, chunk)]
    common = (vpp, int(ds["base_seed"]), float(ds["ood_parent_fraction"]), ds.get("event_weights"), cfg.simulation,
              ds["store_trajectories"], ds["split_fractions"], float(cfg.validation.get("repair_threshold", 0.35)),
              float(cfg.simulation.get("penetration_tol", 0.004)))
    jobs = [(c,) + common for c in chunks]
    recs: List[dict] = []
    if nw <= 1:
        for j in jobs:
            recs += process_chunk(j)
    else:
        with mp.get_context("fork").Pool(nw) as pool:
            for k, r in enumerate(pool.imap(process_chunk, jobs)):
                recs += r
                if not quiet and (k % 10 == 0):
                    print(f"  chunk {k + 1}/{len(jobs)}  scenarios={len(recs)}", flush=True)
    sim_seconds = time.time() - t0
    # ---- dedupe (first occurrence wins) and reject bookkeeping
    seen, kept, rejects = set(), [], []
    for r in recs:
        spec = S.ScenarioSpec.from_dict(r["spec"])
        if r["reasons"]:
            rejects.append({"scenario_id": spec.scenario_id, "split": r["split"], "reasons": r["reasons"]})
            continue
        fp = scenario_fingerprint(spec)
        if fp in seen:
            rejects.append({"scenario_id": spec.scenario_id, "split": r["split"], "reasons": [R.DUPLICATE]})
            continue
        seen.add(fp)
        r["spec_obj"] = spec
        kept.append(r)
    files: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    manifests = {}
    (out / "manifests").mkdir(exist_ok=True)
    (out / "trajectories").mkdir(exist_ok=True)
    for split in SPLITS:
        rs = [r for r in kept if r["split"] == split]
        counts[split] = len(rs)
        n = len(rs)
        phys = np.zeros((n, S.L, S.D), np.float32)
        mask = np.zeros((n, S.L), np.uint8)
        aid = np.zeros((n, S.K_OBJ), np.int8)
        task = np.zeros(n, np.int8)
        event = np.zeros(n, np.int8)
        robot = np.zeros(n, np.int8)
        sev = np.zeros(n, np.float32)
        env = np.zeros((n, S.E), np.float32)
        succ = np.zeros(n, np.uint8)
        term = np.zeros(n, np.int8)
        lab = np.zeros((n, len(LABEL_COLS)), np.float32)
        ids, parents = [], []
        for k, r in enumerate(rs):
            sp = r["spec_obj"]
            p, m, a = pack_spec(sp)
            phys[k], mask[k], aid[k] = p, m, a
            task[k], event[k], robot[k], sev[k] = sp.task, sp.event, sp.robot_profile, sp.severity
            env[k] = env_vector(sp.env)
            succ[k], term[k] = r["label"]["success"], r["label"]["term"]
            lab[k] = r["label"]["cols"]
            ids.append(sp.scenario_id)
            parents.append(sp.parent_id)
        f = out / f"tensors_{split}.npz"
        save_npz_deterministic(f, phys=phys, slot_mask=mask, asset_ids=aid, task=task, event=event, robot=robot,
                            severity=sev, env=env, success=succ, term=term, labels=lab,
                            scenario_ids=np.array(ids, dtype="U40"), parent_ids=np.array(parents, dtype="U40"))
        files[f.name] = sha256_file(f)
        # human-readable full specs + labels (jsonl.gz)
        jf = out / f"scenarios_{split}.jsonl.gz"
        with open_gzip_text_deterministic(jf) as fh:
            for r in rs:
                d = dict(r["spec"])
                d["validation"] = {"ok": True, "reasons": []}
                d["label"] = {"success": r["label"]["success"], "termination": r["label"]["term_name"],
                              **dict(zip(LABEL_COLS, r["label"]["cols"]))}
                d["provenance"] = {**d.get("provenance", {}), "simulator": SIM_VERSION, "robot": ROBOT_VERSION,
                                   "raresimdiff": __version__, "split": split}
                fh.write(json.dumps(d, sort_keys=True) + "\n")
        files[jf.name] = sha256_file(jf)
        # trajectories (subset)
        tr = [(r["spec_obj"].scenario_id, r["spec_obj"].task, r["traj"]) for r in rs if r["traj"] is not None]
        shard = int(ds["trajectory_shard_size"])
        for si in range(0, len(tr), shard):
            part = tr[si:si + shard]
            T = max(TRAJ_T[t] for _, t, _ in part)
            st = np.zeros((len(part), T, STATE_DIM), np.float32)
            ac = np.zeros((len(part), T, 6), np.float32)
            rw = np.zeros((len(part), T), np.float32)
            ln = np.zeros(len(part), np.int32)
            for q, (_, _, (s_, a_, r_)) in enumerate(part):
                n_ = min(len(s_), T)
                st[q, :n_], ac[q, :n_], rw[q, :n_], ln[q] = s_[:n_], a_[:n_], r_[:n_], n_
            tf = out / "trajectories" / f"traj_{split}_{si // shard:04d}.npz"
            save_npz_deterministic(tf, states=st, actions=ac, rewards=rw, lengths=ln,
                                scenario_ids=np.array([i for i, _, _ in part], dtype="U40"))
            files[f"trajectories/{tf.name}"] = sha256_file(tf)
        manifests[split] = {"split": split, "n": n, "tensor_sha256": files[f"tensors_{split}.npz"],
                            "scenario_ids": ids, "parent_ids": sorted(set(parents))}
        write_json(out / "manifests" / f"{split}.manifest.json", manifests[split])
        files[f"manifests/{split}.manifest.json"] = sha256_file(out / "manifests" / f"{split}.manifest.json")
    # ---- preprocessing statistics: TRAIN split only
    tr = np.load(out / "tensors_train.npz")
    norm = Normalizer.fit(tr["phys"].astype(np.float64), tr["slot_mask"].astype(np.float64),
                          source={"computed_from": "train", "train_tensor_sha256": files["tensors_train.npz"],
                                  "n": int(len(tr["phys"]))})
    write_json(out / "preprocessing_stats.json", norm.to_json())
    files["preprocessing_stats.json"] = sha256_file(out / "preprocessing_stats.json")
    with open_gzip_text_deterministic(out / "rejects.jsonl.gz") as fh:
        for r in rejects:
            fh.write(json.dumps(r) + "\n")
    files["rejects.jsonl.gz"] = sha256_file(out / "rejects.jsonl.gz")
    reason_counts: Dict[str, int] = {}
    for r in rejects:
        for c in r["reasons"]:
            reason_counts[c] = reason_counts.get(c, 0) + 1
    total = len(recs)
    manifest = {
        "dataset_name": ds["name"], "raresimdiff_version": __version__, "simulator": SIM_VERSION, "robot": ROBOT_VERSION,
        "config": {"dataset": ds, "simulation": cfg.simulation, "validation": cfg.validation},
        "counts": counts, "generated_total": total, "rejected_total": len(rejects), "reject_reasons": reason_counts,
        "throughput": {"workers": nw, "wall_seconds": sim_seconds, "scenarios_per_second": total / max(sim_seconds, 1e-9),
                       "host": platform.platform(), "cpus": os.cpu_count()},
        "label_columns": list(LABEL_COLS), "termination_codes": TERM_CODES, "files": files,
    }
    manifest["fingerprint"] = stable_json_hash({"files": {k: v for k, v in files.items() if not k.startswith("trajectories/")},
                                                "name": ds["name"]})
    write_json(out / "dataset_manifest.json", manifest)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-parents", type=int, default=None)
    ap.add_argument("--variants", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--base-seed", type=int, default=None)
    a = ap.parse_args()
    m = build_dataset(a.config_dir, a.out, a.n_parents, a.variants, a.workers, a.base_seed)
    print(json.dumps({k: m[k] for k in ("counts", "generated_total", "rejected_total", "reject_reasons", "throughput", "fingerprint")}, indent=2))


if __name__ == "__main__":
    main()
