"""The one-shot campaign: everything the project needs, in ONE launch, resumable per stage.

    python -m raresimdiff.campaign --data-dir data/raresimdiff_v1 --estimate-only    # measure + time estimate, no training
    python -m raresimdiff.campaign --data-dir data/raresimdiff_v1 --preflight-only   # all checks, no training
    python -m raresimdiff.campaign --data-dir data/raresimdiff_v1                    # THE run
    python -m raresimdiff.campaign --data-dir data/raresimdiff_v1 --resume           # continue the same campaign

Stages: diffusion (official run, unchanged identity) -> pools -> ppo (arms x seeds) -> policy_eval -> report.
"""
from __future__ import annotations
import argparse, json, os, shutil, signal, sys, time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from .utils.hashing import stable_json_hash
from .utils.io import read_json, write_json

STAGES = ("diffusion", "pools", "ppo", "policy_eval", "report")
_STOP = {"flag": False}


def _on_signal(*_):
    _STOP["flag"] = True


def load_campaign_cfg(config_dir: Path) -> dict:
    with open(config_dir / "campaign.yaml") as f:
        return yaml.safe_load(f)


def cpu_workers(v) -> int:
    return max(1, (os.cpu_count() or 2) - 1) if v in (None, "auto") else int(v)


def ppo_config(c: dict):
    from .rl.ppo import PPOConfig
    names = {f.name for f in fields(PPOConfig)}
    d = {k: v for k, v in c["ppo"].items() if k in names}
    d["n_workers"] = cpu_workers(c["ppo"].get("n_workers"))
    return PPOConfig(**d)


def run_names(c: dict) -> List[str]:
    return [f"{arm}_s{s}" for arm in c["arms"] for s in c["seeds"]]


# ------------------------------------------------------------------------------------------- estimate
def measure(c: dict, data_dir: Path, seconds: float = 20.0) -> Dict:
    """Measure the quantities the time estimate depends on, on THIS machine (no training)."""
    import torch
    from .rl.pools import pool_from_split, procedural_candidates, request_plan
    from .rl.vec_env import SubprocVecEnv
    from .rl.ppo import Agent, RunningMeanStd
    from .evaluation.sim_eval import simulate_candidates
    from .validation.pipeline import Candidate
    out: Dict = {"cpu_count": os.cpu_count(), "cuda": torch.cuda.is_available()}
    pc = ppo_config(c)
    base = pool_from_split(data_dir, "train", max_n=4000, seed=1)
    v = SubprocVecEnv({"b": base}, {"b": 1.0}, pc.n_workers, pc.envs_per_worker, seed=1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent, rms = Agent(pc.hidden).to(dev), RunningMeanStd(34)
    o = v.reset()
    t0, n, ep_len, n_ep = time.time(), 0, 0, 0
    while time.time() - t0 < seconds:
        rms.update(o)
        with torch.no_grad():
            a, *_ = agent.act(torch.from_numpy(rms.normalize(o)).to(dev))
        o, r, te, tr, final, eps = v.step(a.cpu().numpy())
        n += v.num_envs
        for e in eps:
            ep_len += e["length"]; n_ep += 1
    v.close()
    out["rollout_env_steps_per_s"] = n / (time.time() - t0)
    out["avg_episode_len"] = ep_len / max(n_ep, 1)
    # real PPO throughput (rollout + GAE + update epochs), measured with the configured workers on a short run
    import tempfile
    from .rl.ppo import train_ppo
    pc2 = ppo_config(c)
    pc2.total_steps = 3 * pc2.n_workers * pc2.envs_per_worker * pc2.rollout_len
    with tempfile.TemporaryDirectory() as td:
        r = train_ppo(pc2, {"b": base}, {"b": 1.0}, seed=1, run_dir=td, log=lambda *_: None)
    out["ppo_train_env_steps_per_s"] = r["global_step"] / max(r["wall_s"], 1e-9)
    reqs = request_plan(60, c["pools"]["extra_event_weights"], *c["pools"]["extra_severity"], seed=5)
    cands = [Candidate(s, 0.0, r[1]) for s, r in zip(procedural_candidates(reqs, 5), reqs)]
    t0 = time.time()
    simulate_candidates(cands, workers=cpu_workers("auto"), rollout=False)
    out["validation_scenarios_per_s"] = len(cands) / (time.time() - t0)
    return out


def estimate(c: dict, m: Dict, diffusion_s_per_microbatch: Optional[float], diffusion_micro_batches: int) -> Dict:
    n_runs = len(c["arms"]) * len(c["seeds"])
    sps = m["ppo_train_env_steps_per_s"]
    est = {}
    est["diffusion_train_h"] = None if diffusion_s_per_microbatch is None else diffusion_s_per_microbatch * diffusion_micro_batches / 3600
    est["diffusion_eval_h"] = (2 * 4 * 4 * 200 * 1.3) / max(m["validation_scenarios_per_s"], 1e-9) / 3600 * 1.6
    n_val = 2 * c["pools"]["extra_n"] * 1.35
    est["pools_h"] = n_val / max(m["validation_scenarios_per_s"], 1e-9) / 3600
    est["ppo_h"] = n_runs * c["ppo"]["total_steps"] / sps / 3600
    eval_eps = (n_runs + 1) * (c["pools"]["eval_test_n"] + c["pools"]["eval_ood_n"])
    est["policy_eval_h"] = eval_eps * m["avg_episode_len"] / (m["rollout_env_steps_per_s"] * 0.9) / 3600
    est["total_h"] = sum(v for v in est.values() if v is not None)
    est["n_ppo_runs"] = n_runs
    return est


# ------------------------------------------------------------------------------------------- stages
def stage_diffusion(args, c, camp: Path, log) -> Dict:
    from .training import run_official
    from .training.run_official import build_identity
    from .utils.config import load_config
    cfg = load_config(args.config_dir)
    ident = build_identity(cfg, Path(args.data_dir))
    run = Path(args.runs_root) / ident["run_id"]
    if not (run / "COMPLETED").exists():
        argv = ["--config-dir", str(args.config_dir), "--data-dir", str(args.data_dir), "--runs-root", str(args.runs_root),
                "--eval-workers", str(cpu_workers("auto"))]
        if args.allow_cpu:
            argv.append("--allow-cpu")
        if args.smoke:
            argv += ["--max-steps", "6", "--eval-n", "3"]
        if run.exists():
            argv.append("--resume")
        try:
            run_official.main(argv)
        except SystemExit as e:
            if e.code not in (None, 0):
                raise RuntimeError(f"diffusion stage stopped with exit code {e.code} (see {run})")
        if args.smoke:  # smoke runs change the identity (max-steps); locate the run that was just made
            cands = sorted(Path(args.runs_root).glob("official_*/COMPLETED"))
            run = cands[-1].parent
    rep = read_json(run / "REPORT.json")
    return {"run_dir": str(run), "checkpoint": str(run / "best.safetensors"), "training": rep.get("training"),
            "generator_eval": rep.get("evaluation_summary")}


def stage_pools(args, c, camp: Path, log, ckpt: str) -> Dict:
    import torch
    from .rl.pools import build_extra_pool, pool_from_split, request_plan, save_pool
    p = c["pools"]
    pd = camp / "pools"
    pd.mkdir(exist_ok=True)
    seed = int(c["campaign"]["seed"])
    w = cpu_workers("auto")
    info = {}
    info["base"] = save_pool(pool_from_split(args.data_dir, "train", p.get("base_train_max"), seed), pd / "base.npz")
    info["eval_test"] = save_pool(pool_from_split(args.data_dir, "test", p["eval_test_n"], seed + 1), pd / "eval_test.npz")
    info["eval_ood"] = save_pool(pool_from_split(args.data_dir, "ood_test", p["eval_ood_n"], seed + 2), pd / "eval_ood.npz")
    reqs = request_plan(p["extra_n"], p["extra_event_weights"], p["extra_severity"][0], p["extra_severity"][1], seed)
    log(f"  procedural extra pool: {len(reqs)} requests")
    pool, st = build_extra_pool("procedural", reqs, w, seed + 10, max_rounds=p["max_rounds"])
    info["proc_extra"] = save_pool(pool, pd / "proc_extra.npz", {"generation": st})
    log(f"  diffusion extra pool: {len(reqs)} requests (checkpoint {ckpt})")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pool, st = build_extra_pool("diffusion", reqs, w, seed + 20, checkpoint=ckpt, device=dev, max_rounds=p["max_rounds"],
                                ddim_steps=p["ddim_steps"], cfg_scale=p["cfg_scale"])
    info["diff_extra"] = save_pool(pool, pd / "diff_extra.npz", {"generation": st})
    if info["diff_extra"]["n"] < 0.5 * p["extra_n"]:
        log("  WARNING: diffusion pool shortfall > 50 %; the arm is still run (sampling with replacement) and flagged in the report")
    return info


def stage_ppo(args, c, camp: Path, log) -> Dict:
    from .rl.pools import load_pool
    from .rl.ppo import train_ppo
    pd = camp / "pools"
    pools = {k: load_pool(pd / f"{k}.npz") for k in ("base", "proc_extra", "diff_extra")}
    pc = ppo_config(c)
    if args.smoke:
        pc.total_steps, pc.rollout_len, pc.n_workers, pc.envs_per_worker, pc.ckpt_every_updates = 512, 32, 2, 2, 1
    out = {}
    for arm, mix in c["arms"].items():
        for s in c["seeds"]:
            name = f"{arm}_s{s}"
            rd = camp / "ppo" / name
            if (rd / "final.pt").exists():
                out[name] = read_json(rd / "summary.json")
                continue
            log(f"  PPO {name}: {pc.total_steps:,} steps, mixture {mix}")
            res = train_ppo(pc, pools, mix, seed=int(c["campaign"]["seed"]) * 1000 + s, run_dir=rd,
                            resume=(rd / "last.pt").exists(), log=log, stop_flag=lambda: _STOP["flag"])
            out[name] = res
            if res["status"] != "completed":
                raise RuntimeError(f"PPO {name} ended with status {res['status']} (resumable)")
    return out


def stage_policy_eval(args, c, camp: Path, log) -> Dict:
    from .rl.evaluate import evaluate
    from .rl.pools import load_pool
    ed = camp / "eval"
    ed.mkdir(exist_ok=True)
    w = cpu_workers(c["evaluation"].get("workers"))
    pc = ppo_config(c)
    sets = {k: load_pool(camp / "pools" / f"{k}.npz") for k in ("eval_test", "eval_ood")}
    jobs = [("scripted_baseline", None)] + [(n, str(camp / "ppo" / n / "final.pt")) for n in run_names(c)]
    for name, path in jobs:
        for sname, pool in sets.items():
            f = ed / f"{name}__{sname}.json"
            if f.exists():
                continue
            log(f"  eval {name} on {sname} ({len(pool['phys'])} scenarios)")
            write_json(f, evaluate(pool, path, w, pc.residual_scale, pc.action_repeat))
            if _STOP["flag"]:
                raise KeyboardInterrupt
    return {"n_jobs": len(jobs) * len(sets)}


def stage_report(args, c, camp: Path, log, state: Dict) -> Dict:
    from .rl.evaluate import boot_ci, boot_diff, success_matrix, summarize
    ed = camp / "eval"
    nb = int(c["evaluation"].get("n_boot", 2000))
    thr = float(c["pools"]["rare_threshold"])
    rep: Dict = {"campaign_id": camp.name, "arms": {}, "comparisons": {}, "stages": state.get("stage_info", {}),
                 "timing_h": {k: round(v / 3600, 3) for k, v in state.get("stage_seconds", {}).items()}}
    runs = {}
    for sname in ("eval_test", "eval_ood"):
        base = read_json(ed / f"scripted_baseline__{sname}.json")
        sev = np.array([e["severity"] for e in base])
        masks = {"all": None, "rare": sev >= thr}
        runs[sname] = {"scripted_baseline": success_matrix([base])}
        rep["arms"].setdefault("scripted_baseline", {})[sname] = {
            "summary": summarize(base), **{f"success_{k}": boot_ci(runs[sname]["scripted_baseline"], nb, mask=m) for k, m in masks.items()}}
        for arm in c["arms"]:
            eps = [read_json(ed / f"{arm}_s{s}__{sname}.json") for s in c["seeds"]]
            M = success_matrix(eps)
            runs[sname][arm] = M
            rep["arms"].setdefault(arm, {})[sname] = {
                "per_seed_success": [float(x) for x in M.mean(1)],
                "summary_seed0": summarize(eps[0]),
                **{f"success_{k}": boot_ci(M, nb, mask=m) for k, m in masks.items()}}
        pairs = [("diffusion", "procedural"), ("procedural", "base_only"), ("diffusion", "base_only"),
                 ("base_only", "scripted_baseline")]
        for a, b in pairs:
            if a in runs[sname] and b in runs[sname]:
                for k, m in masks.items():
                    rep["comparisons"][f"{a}-vs-{b}__{sname}__{k}"] = boot_diff(runs[sname][a], runs[sname][b], nb, mask=m)
    write_json(camp / "REPORT.json", rep)
    (camp / "REPORT.md").write_text(render_report(rep, c))
    (camp / "CV_SUMMARY.md").write_text(render_cv(rep, c))
    return {"report": "REPORT.md"}


def _fmt(t):
    if not t or t[0] is None:
        return "n/a"
    return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"


def render_report(rep: Dict, c: Dict) -> str:
    L = [f"# Campaign report `{rep['campaign_id']}`", "",
         "Success rate (mean over seeds and scenarios) with 95 % hierarchical-bootstrap CI.", "",
         "| policy | TEST all | TEST rare | OOD all | OOD rare |", "|---|---|---|---|---|"]
    for arm, d in rep["arms"].items():
        L.append(f"| {arm} | {_fmt(d['eval_test']['success_all'])} | {_fmt(d['eval_test']['success_rare'])} | "
                 f"{_fmt(d['eval_ood']['success_all'])} | {_fmt(d['eval_ood']['success_rare'])} |")
    L += ["", "## Paired differences (A - B), percentage points, 95 % CI, P(diff <= 0)", "",
          "| comparison | set | subset | diff | CI | P(<=0) |", "|---|---|---|---|---|---|"]
    for k, v in rep["comparisons"].items():
        pair, s, sub = k.split("__")
        if v[0] is None:
            continue
        L.append(f"| {pair} | {s} | {sub} | {100 * v[0]:+.1f} | [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}] | {v[3]:.3f} |")
    L += ["", "## Stage timing (hours, measured)", "", "| stage | h |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in rep["timing_h"].items()]
    L += ["", "Reading rule: a difference is reported as an effect only if its 95 % CI excludes 0. All results are simulation-only "
          "(proxy robot, scripted-baseline-relative residual policies); no sim-to-real claim."]
    return "\n".join(L) + "\n"


def render_cv(rep: Dict, c: Dict) -> str:
    d = rep["comparisons"].get("diffusion-vs-procedural__eval_test__rare")
    b = rep["comparisons"].get("diffusion-vs-base_only__eval_test__rare")
    sb = rep["arms"].get("scripted_baseline", {}).get("eval_test", {}).get("success_rare")
    dr = rep["arms"].get("diffusion", {}).get("eval_test", {}).get("success_rare")
    sig = lambda x: x and x[1] is not None and (x[1] > 0 or x[2] < 0)  # noqa: E731
    lines = ["# CV lines generated from measured campaign results (edit wording, keep numbers)", ""]
    if dr and sb and dr[0] is not None and sb[0] is not None:
        lines.append(f"- Residual-PPO policies trained with diffusion-generated rare scenarios reached {100 * dr[0]:.1f}% success on "
                     f"held-out rare events (severity >= {c['pools']['rare_threshold']}) vs {100 * sb[0]:.1f}% for the scripted baseline "
                     f"({len(c['seeds'])} seeds, 95% CI [{100 * dr[1]:.1f}, {100 * dr[2]:.1f}]).")
    if d and d[0] is not None:
        verdict = "a statistically supported" if sig(d) else "no statistically supported"
        lines.append(f"- Against equal-budget procedural augmentation the diffusion arm showed {verdict} difference on rare held-out "
                     f"events ({100 * d[0]:+.1f} pp, 95% CI [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]).")
    if b and b[0] is not None:
        lines.append(f"- Rare-event augmentation vs no augmentation: {100 * b[0]:+.1f} pp (95% CI [{100 * b[1]:+.1f}, {100 * b[2]:+.1f}]).")
    lines += ["", "Caveats to keep: simulation only, proxy mobile manipulator (not a humanoid), residual policies on a scripted baseline."]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--root", default="campaigns")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke tests only")
    ap.add_argument("--smoke", action="store_true", help="tiny budgets for CI-style smoke tests (changes identity)")
    a = ap.parse_args(argv)
    a.config_dir, a.data_dir = Path(a.config_dir), Path(a.data_dir)
    c = load_campaign_cfg(a.config_dir)
    if a.smoke:
        c["pools"].update(extra_n=6, eval_test_n=4, eval_ood_n=4, max_rounds=2, ddim_steps=4, base_train_max=200)
        c["seeds"] = c["seeds"][:1]
    log = lambda s: print(s, flush=True)  # noqa: E731
    from .training.run_official import build_identity
    from .training.gpu_preflight import run_preflight
    from .utils.config import load_config
    cfg = load_config(a.config_dir)
    ident = build_identity(cfg, a.data_dir)
    camp_id = "campaign_" + stable_json_hash({"campaign": c, "diffusion": ident["identity_hash"], "smoke": a.smoke})[:10]
    camp = Path(a.root) / camp_id
    log(f"campaign_id={camp_id}  diffusion run={ident['run_id']}  dataset={ident['dataset_fingerprint'][:12]}")

    if a.estimate_only or a.preflight_only:
        pre = run_preflight(str(a.config_dir), str(a.data_dir), allow_cpu=a.allow_cpu, probe=True)
        for k, v in pre["checks"].items():
            log(f"[{'PASS' if v['ok'] else ('WARN' if v['warning_only'] else 'FAIL')}] {k}: {v['detail']}")
        m = measure(c, a.data_dir, seconds=8 if a.smoke else 20)
        spm = pre.get("probe", {}).get("probe_seconds_per_fwdbwd")
        on_gpu = pre.get("probe", {}).get("probe_device", "cpu").startswith("cuda")
        micro = cfg.train.max_steps * cfg.train.grad_accum_steps
        est = estimate(c, m, spm if on_gpu else None, micro)
        rep = {"measurements": m, "estimate_hours": est, "diffusion_probe_on_gpu": on_gpu, "preflight_ok": pre["ok"]}
        Path(a.root).mkdir(parents=True, exist_ok=True)
        write_json(Path(a.root) / "ESTIMATE.json", rep)
        log(json.dumps(rep, indent=2))
        if not on_gpu:
            log("NOTE: no GPU here -> diffusion training time not estimated from a GPU probe.")
        ok = pre["ok"] and (est["total_h"] <= float(c["campaign"]["max_hours"]))
        log(f"PREFLIGHT {'OK' if ok else 'FAILED'} (estimate {est['total_h']:.1f} h vs max_hours {c['campaign']['max_hours']})")
        sys.exit(0 if ok else 2)

    if (camp / "COMPLETED").exists():
        log(f"REFUSED: {camp} is completed; never overwritten.")
        sys.exit(3)
    if camp.exists() and not a.resume:
        log(f"REFUSED: {camp} exists. Use --resume to continue the SAME campaign.")
        sys.exit(3)
    if not camp.exists():
        camp.mkdir(parents=True)
        write_json(camp / "CAMPAIGN_MANIFEST.json", {"campaign_id": camp_id, "config": c, "diffusion_identity": ident,
                                                     "created_at": time.time()})
        write_json(camp / "STATE.json", {"done": [], "stage_info": {}, "stage_seconds": {}})
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    state = read_json(camp / "STATE.json")
    ckpt = state["stage_info"].get("diffusion", {}).get("checkpoint")
    for st in STAGES:
        if st in state["done"]:
            continue
        log(f"== stage {st} ==")
        t0 = time.time()
        try:
            if st == "diffusion":
                info = stage_diffusion(a, c, camp, log)
                ckpt = info["checkpoint"]
            elif st == "pools":
                info = stage_pools(a, c, camp, log, ckpt)
            elif st == "ppo":
                info = stage_ppo(a, c, camp, log)
            elif st == "policy_eval":
                info = stage_policy_eval(a, c, camp, log)
            else:
                info = stage_report(a, c, camp, log, state)
        except (KeyboardInterrupt, RuntimeError) as e:
            state["stage_seconds"][st] = state["stage_seconds"].get(st, 0) + time.time() - t0
            state["last_error"] = repr(e)
            write_json(camp / "STATE.json", state)
            log(f"STOPPED in stage {st}: {e!r}. Progress kept; continue with --resume (same campaign).")
            sys.exit(130 if isinstance(e, KeyboardInterrupt) or _STOP["flag"] else 4)
        state["stage_seconds"][st] = state["stage_seconds"].get(st, 0) + time.time() - t0
        state["stage_info"][st] = info
        state["done"].append(st)
        write_json(camp / "STATE.json", state)
        if st == "report":  # re-render with final timings
            stage_report(a, c, camp, log, state)
    write_json(camp / "COMPLETED", {"completed_at": time.time()})
    log(f"CAMPAIGN COMPLETE: {camp / 'REPORT.md'}  |  CV lines: {camp / 'CV_SUMMARY.md'}")


if __name__ == "__main__":
    main()
