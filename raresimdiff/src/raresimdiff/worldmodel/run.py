"""One launch of the video world model: check -> measure this GPU -> encode -> decoder -> reader -> train -> evaluate -> report.

    python -m raresimdiff.worldmodel.run --config configs/worldmodel_4090.yaml --data data/worldmodel_v1 [--estimate-only] [--resume]

Every stage leaves a marker, so --resume continues an interrupted run exactly where it stopped. A finished run is never overwritten and a
failed one is never retrained automatically.
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
import yaml

from ..training.checkpoint import atomic_torch_save
from ..training.run_dir import code_revision, dependency_versions, gpu_info
from ..utils.hashing import sha256_file, stable_json_hash
from ..utils.io import read_json, write_json
from . import evaluate as E
from .choose import CANDIDATES, EVENTS as CHOICE_EVENTS, HORIZON, run_choose
from .audit import RobotAudit
from .autoencoder import FrameAE, finetune_decoder, from_int8, psnr
from .cache import CacheConfig, StepSkipper
from .data import LAT, Store, build_store, decode_mp4, read_rollouts, read_videos, rendered_shards, write_mp4
from .flow import FlowConfig, rollout
from .geometry import HEIGHT, WIDTH, robot_keypoints
from .model import CausalVideoDiT, WMConfig, count_params
from .monitor import FAULTS, NORMAL, SCENE, onset, run_monitor
from .reader import Reader, read_clip, train_reader
from .rollouts import FRAME_DT
from .train import WMTrainer, amp_dtype, probe

ROOT = Path(__file__).resolve().parents[3]


def load(path) -> Dict:
    c = yaml.safe_load(Path(path).read_text())
    c["mc"], c["fc"] = WMConfig(**c["model"]), FlowConfig(**{**c["flow"], "ev_drop": c["flow"].get("ev_drop", 0.25)})
    return c


def identity(c: Dict, data: Path) -> str:
    return stable_json_hash({"config": {k: v for k, v in c.items() if k not in ("mc", "fc", "gpu")}, "index": sha256_file(data / "index.json")})[:10]


# ---------------------------------------------------------------------------------------------------- checks and time plan
def preflight(c: Dict, data: Path, out: Path, allow_cpu: bool) -> Dict:
    rows, gi = [], gpu_info()
    need = lambda name, ok, msg: rows.append((name, bool(ok), msg))
    need("cuda", gi["cuda_available"] or allow_cpu, gi.get("name", "no CUDA device" + (" (allowed: CPU smoke test)" if allow_cpu else "")))
    if gi["cuda_available"]:
        need("vram", gi["total_memory_gb"] >= c["gpu"]["min_vram_gb"], f"{gi['total_memory_gb']} GB, need {c['gpu']['min_vram_gb']}")
    out.mkdir(parents=True, exist_ok=True)
    free, ram = shutil.disk_usage(out).free / 2 ** 30, os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    need("disk", free >= c["gpu"]["min_disk_gb"], f"{free:.0f} GB free, need {c['gpu']['min_disk_gb']}")
    need("ram", ram >= 0.9 * c["gpu"]["min_ram_gb"], f"{ram:.0f} GB, need {c['gpu']['min_ram_gb']}")
    idx, have = read_json(data / "index.json"), set(rendered_shards(data))
    want = {x["shard"].split(".")[0] for x in idx["clips"]}
    need("videos", want <= have or allow_cpu, f"{len(have)} of {len(want)} shards rendered")
    byp: Dict[str, set] = {}
    for x in idx["clips"]:
        byp.setdefault(x["parent"], set()).add(x["split"])
    need("no scenario in two splits", all(len(v) == 1 for v in byp.values()), f"{len(byp)} scenarios")
    for n, ok, m in rows:
        print(f"[{'PASS' if ok else 'FAIL'}] {n}: {m}", flush=True)
    return {"ok": all(r[1] for r in rows), "gpu": gi, "checks": rows}


def _time(f, n: int, dev) -> float:
    f()
    E._sync(dev)
    t = time.perf_counter()
    for _ in range(n):
        f()
    E._sync(dev)
    return (time.perf_counter() - t) / n


def plan(c: Dict, data: Path, dev, log=print) -> Dict:
    """Measures every stage on this machine and turns the hour budget into a number of steps. No weights are kept."""
    amp, idx, ec, mc, fc = amp_dtype(dev), read_json(data / "index.json"), c["eval"], c["mc"], c["fc"]
    cuda = torch.device(dev).type == "cuda"      # on a CPU the numbers only have to exist, so the samples are small
    sh = set(rendered_shards(data))
    clips = [x for x in idx["clips"] if x["shard"].split(".")[0] in sh]
    nf = lambda s: sum(x["frames"] for x in clips if x["split"] == s)
    ae = FrameAE().to(dev)
    s0 = rendered_shards(data)[0]
    v = read_videos(data / "video" / f"{s0}.tar")
    k = list(v)[:8]
    t = time.perf_counter()
    x = np.concatenate([decode_mp4(v[i]) for i in k])
    t_dec = (time.perf_counter() - t) / len(x) / min(8, os.cpu_count() or 1)
    x = torch.from_numpy(x[:128 if cuda else 4].copy()).to(dev)

    def enc():
        with torch.autocast(torch.device(dev).type, dtype=amp, enabled=amp is not None):
            return ae.encode(x)
    h = {"encode": (_time(enc, 5 if cuda else 1, dev) / len(x) + t_dec) * sum(q["frames"] for q in clips) / 3600}
    z = enc().float()
    from .autoencoder import to_int8
    zi, xc, dc, rc = to_int8(z).cpu(), x.cpu(), c["decoder"], c["reader"]
    ae2 = FrameAE().to(dev)
    quiet, k5 = lambda *_: None, 10 if cuda else 1
    h["decoder"] = _time(lambda: finetune_decoder(ae2, zi, xc, k5, dc["batch"], amp=amp, log=quiet), 1 + cuda, dev) / k5 * dc["steps"] / 3600
    net = Reader(rc["width"]).to(dev)
    y = torch.rand(rc["batch"], 3, HEIGHT, WIDTH, device=dev)
    zb, at = z[torch.arange(rc["batch"]) % len(z)], torch.ones(rc["batch"], 3, 2, device=dev)

    def rd():
        with torch.autocast(torch.device(dev).type, dtype=amp, enabled=amp is not None):
            with torch.no_grad():
                ae.decode(zb), ae.decode(zb)
            o = net(y, y, at, at[..., 0])
        (o["uv"].mean() + o["vis"].mean()).backward()
    h["reader"] = 1.15 * _time(rd, 20 if cuda else 1, dev) * rc["steps"] / 3600
    del ae2, net
    p = probe(mc, fc, c["train"], dev, log, n=40 if cuda else 2)
    steps = int(min(c["train"]["max_steps"], c["train"]["hours"] * 3600 / p["s_per_step"] / 1.04))     # 4 % for logging, validation, previews
    steps -= steps % 100 if steps >= 1000 else 0
    h["train"] = 1.04 * steps * p["s_per_step"] / 3600
    m = CausalVideoDiT(mc).to(dev).eval()

    def ms(B):
        F_ = 1 + 3 * fc.chunk
        def f():
            with torch.autocast(torch.device(dev).type, dtype=amp, enabled=amp is not None):
                rollout(m, torch.zeros(B, *LAT, device=dev), torch.zeros(B, F_, mc.act_dim, device=dev), torch.zeros(B, F_, mc.ev_dim, device=dev), fc)
        return _time(f, 1, dev) / (F_ - 1)
    b1, bb = ms(1), ms(ec["batch"])
    test = [q["frames"] for q in clips if q["split"] == "test"]
    test = test[:ec["max_clips"]] if ec["max_clips"] else test
    val = [q["frames"] for q in clips if q["split"] == "val"][:ec["tune_clips"]]
    h["evaluate"] = (1.25 * bb / ec["batch"] * sum(test) * (2 + ec["few_steps"] / fc.steps) + b1 * sum(val) * (1 + len(ec["dicache"]) + len(ec["worldcache"]))
                     + 3 * b1 * float(np.mean(test)) * min(len(test), ec["cache_clips"])) * 1.15 / 3600
    s_frame, mon = bb / ec["batch"], ec["monitor"]
    h["applications"] = 1.25 * s_frame / 3600 * (
        sum(q["frames"] for q in clips if q["split"] == "test" or q["split"] == "val" and q["event"] in NORMAL) * (mon["steps"] * mon["samples"] + mon["fast_steps"]) / fc.steps
        + len(CANDIDATES) * HORIZON * len({q["parent"] for q in clips if q["split"] != "train" and q["event"] in CHOICE_EVENTS}))
    e = {"hours": h, "total_hours": sum(h.values()), "steps": steps, "probe": p, "sampler_ms_per_frame": {"batch_1": 1000 * b1, f"batch_{ec['batch']}": 1000 * bb / ec["batch"]},
         "train_frames": nf("train"), "ok": steps >= c["train"]["min_steps"]}
    log(f"model {p['params'] / 1e6:.1f} M parameters, {p['s_per_step']:.3f} s/step measured here, micro-batches {p['micro']}, peak "
        + (f"{p['peak_gb']:.1f} GB" if p["peak_gb"] else "n/a (CPU)") + f", compiled {p['compiled']}")
    for a, b in h.items():
        log(f"  {a:9s} {b:6.2f} h")
    log(f"  TOTAL     {e['total_hours']:6.2f} h for {steps} training steps; would finish about {time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + 3600 * e['total_hours']))}")
    if not e["ok"]:
        log(f"ABORT: only {steps} steps fit in {c['train']['hours']} h, at least {c['train']['min_steps']} are required. This GPU is too slow for this config.")
    return e


# ---------------------------------------------------------------------------------------------------- evaluation
def paired(a: List[Dict], b: List[Dict], key: str, clips: Dict[str, Dict], keep=lambda m: True, n: int = 4000) -> Dict:
    """Mean of a - b over the same clips with a 95 % interval from resampling scenarios (not clips)."""
    bb = {m["id"]: m for m in b}
    g: Dict[str, List[float]] = {}
    for m in a:
        if key in m and m["id"] in bb and keep(m):
            g.setdefault(clips[m["id"]]["parent"], []).append(float(m[key]) - float(bb[m["id"]][key]))
    if len(g) < 5:
        return {"scenarios": len(g)}
    s, k = np.array([sum(v) for v in g.values()]), np.array([len(v) for v in g.values()])
    i = np.random.default_rng(0).integers(0, len(s), (n, len(s)))
    lo, hi = np.percentile(s[i].sum(1) / k[i].sum(1), [2.5, 97.5])
    return {"scenarios": len(g), "mean": round(float(s.sum() / k.sum()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def label(frames: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw
    bar = Image.new("RGB", (frames.shape[2], 18), (24, 26, 30))
    ImageDraw.Draw(bar).text((6, 3), text, fill=(235, 235, 235))
    return np.concatenate([np.repeat(np.asarray(bar)[None], len(frames), 0), frames], 1)


def side_by_side(path, parts: List) -> None:
    n = min(len(f) for _, f in parts)
    write_mp4(path, np.concatenate([label(f[:n], t) for t, f in parts], 2))


def evaluate_all(c: Dict, data: Path, run: Path, store: Store, ae: FrameAE, reader: Reader, model, amp, log=print) -> Dict:
    ec, fc, dev = c["eval"], c["fc"], next(model.parameters()).device
    by, test, val = {x["id"]: x for x in store.clips}, store.split("test"), store.split("val")
    if ec["max_clips"]:
        test = test[:ec["max_clips"]]
    audit = RobotAudit(FRAME_DT)
    rows_of = lambda cl, zs: [E.score(ae, reader, audit, store, x, zs[x["id"]], amp) for x in cl]
    rv = [(x["task"], read_clip(reader, E.real_video(ae, store, x, dev), x["camera"], store.truth(x, "tgt"), store.truth(x, "tro"), amp=amp)) for x in val]
    audit.calibrate([(t, q["P"], q["misfit"]) for t, q in rv])
    log(f"audit thresholds from {len(val)} real val clips: {audit.th}")
    info, keep = {}, {}
    for name, kw in (("world model", {}), ("world model, commands only", {"use_events": False}), (f"world model, {ec['few_steps']} steps", {"steps": ec["few_steps"]})):
        keep[name], info[name] = E.generate(model, store, test, fc, batch=ec["batch"], amp=amp, **kw)
        log(f"generated {len(test)} test clips: {name}, {info[name]['ms_per_frame']:.0f} ms/frame-batch")
    R: Dict[str, List[Dict]] = {k: [] for k in ("real video", "frozen first frame", *keep)}
    for x in test:                                                # clip by clip, so the real clip is decoded once
        for name in R:
            z = None if name == "real video" else store.latents(x)[:1].expand(x["frames"], -1, -1, -1) if name == "frozen first frame" else keep[name][x["id"]]
            R[name].append(E.score(ae, reader, audit, store, x, z, amp))
    for name in R:
        log(f"{name}: {json.dumps(E.summarise(R[name])['all'])}")
    tune = E.tune_cache(model, ae, reader, audit, store, [val[i] for i in sorted(np.random.default_rng(1).permutation(len(val))[:ec["tune_clips"]])], fc, {k: ec[k] for k in ("dicache", "worldcache")}, ec["tolerance"], amp, log)
    pick = np.random.default_rng(0).permutation(len(test))[:ec["cache_clips"]]
    sub, speed = [test[i] for i in sorted(pick)], {}
    for name, cc in [("full sampler", None)] + [(k, CacheConfig(method=k, **m["chosen"])) for k, m in tune["methods"].items() if m["chosen"]]:
        z, inf = E.generate(model, store, sub, fc, batch=1, cache=cc, amp=amp)
        r = rows_of(sub, z)
        speed[name] = {"timing": inf, "scores": E.summarise(r), "rows": r}
    for s in speed.values():
        s["speedup"] = round(speed["full sampler"]["timing"]["ms_per_frame"] / s["timing"]["ms_per_frame"], 3)
    rare = lambda m: m["event"] != "nominal"
    W, A = R["world model"], R["world model, commands only"]
    cmp = {f"{k}: with events minus commands only, {g}": paired(W, A, k, by, f) for k in ("obj_err_mm", "outcome", "robot_err_mm", "trolley_err_mm")
           for g, f in (("nominal", lambda m: not rare(m)), ("rare", rare))}
    for n, s in speed.items():
        if n != "full sampler":
            for k in ("obj_err_mm", "robot_err_mm", "outcome", "jerk_flagged"):
                for g, f in (("nominal", lambda m: not rare(m)), ("rare", rare)):
                    cmp[f"{k}: {n} minus full sampler, {g}"] = paired(s["rows"], speed["full sampler"]["rows"], k, by, f)
    res = {"scores": {k: E.summarise(v) for k, v in R.items()}, "timing": info, "follows_commands": {k: E.follows_commands(R[k], store) for k in ("real video", "world model")},
           "cache_tuning_on_val": tune, "step_skipping_on_test": {k: {q: w for q, w in s.items() if q != "rows"} for k, s in speed.items()}, "paired_differences": cmp,
           "audit_thresholds": audit.th, "test_clips": len(test)}
    res["applications"] = applications(c, data, run, store, ae, reader, model, test, val, by, amp, log)
    write_json(run / "evaluation" / "results.json", res)
    write_json(run / "evaluation" / "per_clip.json", {k: [{a: b for a, b in m.items() if a != "_P"} for m in v] for k, v in R.items()})
    (run / "evaluation" / "REPORT.md").write_text(report(c, res))
    seen: Dict[str, int] = {}
    for x in sorted(test, key=lambda q: -q["severity"]):
        if seen.get(x["event"], 0) < 3:
            seen[x["event"]] = seen.get(x["event"], 0) + 1
            u8 = lambda z: ae.decode_u8(z.to(dev)).cpu().numpy()
            side_by_side(run / "evaluation" / "videos" / f"{x['event']}_{seen[x['event']]}.mp4",
                         [("MuJoCo render", u8(store.latents(x))), ("World model", u8(keep["world model"][x["id"]])), ("Commands only", u8(keep["world model, commands only"][x["id"]]))])
    return res


def applications(c: Dict, data: Path, run: Path, store: Store, ae: FrameAE, reader: Reader, model, test, val, by, amp, log) -> Dict:
    """Two uses of the same trained network: a runtime monitor (monitor.py) and choosing a safe command (choose.py)."""
    ec, fc, dev, out, vd = c["eval"], c["fc"], next(model.parameters()).device, {}, run / "evaluation" / "videos"
    u8 = lambda z: ae.decode_u8(z.to(dev)).cpu().numpy()
    if any(x["event"] in NORMAL for x in val):
        m = run_monitor(model, store, test, val, fc, ec["monitor"], ec["batch"], amp, log)
        out["monitor"], s, th = m["table"], m["scores"][m["camera"]], m["th"][m["camera"]]
        write_json(run / "evaluation" / "monitor_scores.json", {k: {i: np.round(q, 3).tolist() for i, q in v.items()} for k, v in m["scores"].items()})
        for e in FAULTS + SCENE:
            x = max((q for q in test if q["event"] == e and onset(store, q) > 0), key=lambda q: s[q["id"]].max(), default=None)
            if x is not None:
                real, exp = u8(store.latents(x)), u8(m["pred"][x["id"]])
                diff = np.clip(np.abs(real.astype(int) - exp).max(-1, keepdims=True) * 3, 0, 255).astype(np.uint8).repeat(3, -1)
                on = onset(store, x)
                tag = lambda k: f"score {s[x['id']][k]:.1f} of {th:.1f}" + ("  ALARM" if s[x["id"]][:k + 1].max() > th else "") + ("  event active" if k >= on else "")
                write_mp4(vd / f"monitor_{e}.mp4", np.concatenate([label(real, "Camera"), label(exp, "Expected from the commands"),
                                                                   np.concatenate([label(diff[k:k + 1], tag(k)) for k in range(len(diff))])], 2))
    else:
        log("monitor: no normal validation clip, skipped")
    r = run_choose(model, ae, reader, store, data, read_json(data / "index.json")["clips"], fc, ec["batch"], amp, log, ec["choose"]["limit"], ec["choose"].get("horizon", HORIZON))
    if r:
        w, clips = r["rows"]["world model"], by
        r["paired"] = {f"{k}: world model minus {o}": paired(w, r["rows"][o], k, clips) for o in ("constant velocity", "always go", "scripted controller") for k in ("utility", "collided")}
        for i, (x, cand, chosen) in enumerate(r.pop("demo")):
            hit = lambda b: "hits" if b else "clear"
            write_mp4(vd / f"choice_{i + 1}_{x['event']}.mp4", np.concatenate([label(v, f"{n}: imagined {hit(p)}, MuJoCo {hit(t)}" + ("  <- chosen" if n == chosen else "")) for n, (v, p, t) in cand.items()], 2))
        out["choice"] = r
    return out


def applications_report(a: Dict) -> List[str]:
    L, pc = [], lambda v: "" if v is None else f"{100 * v:.0f} %"
    if "monitor" in a:
        ev = [e for e in FAULTS + SCENE if any(e in t for t in a["monitor"].values())]
        L += ["## Application 1: does the monitor notice that something is wrong?", "",
              "Each cell: detected / median delay after the onset. Thresholds are set on normal validation clips for about 5 % false alarms per clip.",
              "The wheel encoder is emulated: inside a puddle it reports the commanded motion.", "",
              "| method | false alarms (normal clips) | " + " | ".join(ev) + " |", "|---|---:|" + "---:|" * len(ev)]
        for n, t in a["monitor"].items():
            cell = lambda q: "" if q is None else pc(q["detected"]) + ("" if q["median_delay_s"] is None else f" / {q['median_delay_s']:.2f} s")
            L.append(f"| {n} | {pc(t['normal']['false_alarms'])} | " + " | ".join(cell(t.get(e)) for e in ev) + " |")
        L += ["", "AUROC (threshold-free):", "", "| method | " + " | ".join(ev) + " |", "|---|" + "---:|" * len(ev)]
        L += [f"| {n} | " + " | ".join("" if t.get(e, {}).get("auroc") is None else f"{t[e]['auroc']:.2f}" for e in ev) + " |" for n, t in a["monitor"].items()] + [""]
    if "choice" in a:
        r = a["choice"]
        L += ["## Application 2: choosing a command by imagining its outcome", "", f"One decision per scenario ({r['scenarios']}); every choice is executed in MuJoCo for {HORIZON * 0.08:.1f} s. Utility = progress in m "
              "minus 3 per collision. The scripted controller reacts continuously, all others commit to one command.", "", "| decision | collisions | progress (m) | utility |", "|---|---:|---:|---:|"]
        L += [f"| {k} | {pc(v['collision_rate'])} | {v['progress_m']:.2f} | {v['utility']:.2f} |" for k, v in r["groups"]["all"].items()]
        L += ["", f"Imagined collisions that agree with MuJoCo: {({k: round(v, 3) for k, v in r['imagined_collision_is_right'].items()})}", "", "| paired difference | mean | 95 % interval |", "|---|---:|---:|"]
        L += [f"| {k} | {v['mean']} | {v['ci95'][0]} to {v['ci95'][1]} |" for k, v in r["paired"].items() if "mean" in v] + [""]
    return L


def report(c: Dict, r: Dict) -> str:
    cols = [("robot_err_mm", "robot err (mm)"), ("obj_err_mm", "object err (mm)"), ("outcome", "object ends right"), ("trolley_err_mm", "obstacle err (mm)"),
            ("jerk_flagged", "jerk flagged"), ("shape_flagged", "robot shape flagged"), ("psnr_moving", "PSNR moving (dB)")]
    fmt = lambda v: "" if v is None else f"{v:.3g}" if abs(v) < 10 else f"{v:.0f}"
    L = ["# RareWorld: held-out results", "", f"{r['test_clips']} test clips from scenarios never seen in training. Errors are against the MuJoCo state, read from the video.",
         "The row `real video` is the measurement floor of the reader; `frozen first frame` is what a model that generates no motion would score.", ""]
    for g in ("nominal", "rare, all"):
        if not any(g in x for x in r["scores"].values()):
            continue
        L += [f"## {g}", "", "| video | " + " | ".join(b for _, b in cols) + " |", "|---|" + "---:|" * len(cols)]
        L += [f"| {k} | " + " | ".join(fmt(s[g].get(a)) for a, _ in cols) + " |" for k, s in r["scores"].items() if g in s] + [""]
    ev, S_ = sorted({g for s in r["scores"].values() for g in s if g.startswith("event: ")}), r["scores"]
    who = [w for w in ("real video", "world model", "world model, commands only") if w in S_]
    L += ["## Every event", "", "Each cell: " + " / ".join(who) + ".", "", "| event | clips | robot err (mm) | object err (mm) | object ends right | obstacle err (mm) |", "|---|---:|---:|---:|---:|---:|"]
    for g in ev:
        cell = lambda a: " / ".join(fmt(S_[w].get(g, {}).get(a)) for w in who) if any(a in S_[w].get(g, {}) for w in who) else ""
        L.append(f"| {g[7:]} | {S_[who[0]][g]['clips']} | " + " | ".join(cell(a) for a in ("robot_err_mm", "obj_err_mm", "outcome", "trolley_err_mm")) + " |")
    f = r["follows_commands"]
    L += ["", "## Does the video follow the commands?", "", f"Two test clips with the same first frame but different commands: the generated robot is closer to its own true motion in "
          f"{f['world model']['own_motion_closer']} of {f['world model']['clips']} clips (0.5 = commands ignored; real video: {f['real video']['own_motion_closer']}).", "",
          "## Step skipping (batch 1, settings chosen on val)", "", "| sampler | ms/frame | speedup | blocks run | robot err | object err | object ends right |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, s in r["step_skipping_on_test"].items():
        a = s["scores"]["all"]
        L.append(f"| {k} | {s['timing']['ms_per_frame']:.1f} | {s['speedup']}x | {s['timing'].get('blocks_run', 1):.2f} | {fmt(a.get('robot_err_mm'))} | {fmt(a.get('obj_err_mm'))} | {fmt(a.get('outcome'))} |")
    L += ["", "## Paired differences (95 % interval over scenarios)", "", "| comparison | mean | 95 % interval | scenarios |", "|---|---:|---:|---:|"]
    L += [f"| {k} | {v['mean']} | {v['ci95'][0]} to {v['ci95'][1]} | {v['scenarios']} |" for k, v in r["paired_differences"].items() if "mean" in v]
    L += [""] + applications_report(r.get("applications", {}))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- stages
def export(model, run: Path, c: Dict, limit: int = 90_000_000) -> None:
    """EMA weights as float16 safetensors in parts below GitHub's 100 MB file limit."""
    from safetensors.torch import save_file
    parts, size = [{}], 0
    for k, v in model.state_dict().items():
        v = v.half().contiguous().cpu()
        if size + v.numel() * 2 > limit:
            parts.append({})
            size = 0
        parts[-1][k] = v
        size += v.numel() * 2
    for i, p in enumerate(parts):
        save_file(p, str(run / "export" / f"rareworld_{i + 1}of{len(parts)}.safetensors"))
    write_json(run / "export" / "config.json", {"model": c["model"], "flow": c["flow"]})


def execute(c: Dict, data: Path, run: Path, dev, est: Dict, log) -> Dict:
    amp, steps = amp_dtype(dev), est["steps"]
    done = lambda s: (run / "stages" / s).exists()
    mark = lambda s, t: write_json(run / "stages" / s, {"seconds": round(time.time() - t, 1)})
    for d in ("stages", "ckpt", "export", "evaluation", "previews"):
        (run / d).mkdir(parents=True, exist_ok=True)
    ae = FrameAE().to(dev)
    if not done("encode"):
        t = time.time()
        inf = build_store(data, run / "store", ae, dev, keep_rgb=c["decoder"]["frames"], workers=min(8, os.cpu_count() or 1), amp=amp, log=log)
        log(f"encoded {inf['frames']} frames, {100 * inf['clipped_fraction']:.4f} % of latent values clipped")
        mark("encode", t)
    store = Store(run / "store")
    dp = run / "export" / "decoder.pth"
    if not done("decoder"):
        t = time.time()
        ld = lambda n: (torch.from_numpy(np.load(run / "store" / f"ft_{n}_z.npy")), torch.from_numpy(np.load(run / "store" / f"ft_{n}_rgb.npy")))
        (z, x), (vz, vx) = ld("train"), ld("val")
        q = lambda: float(torch.cat([psnr(ae.decode(from_int8(vz[i:i + 64]).to(dev)).clamp(0, 1), vx[i:i + 64].to(dev).permute(0, 3, 1, 2).float() / 255) for i in range(0, min(len(vz), 512), 64)]).mean())
        with torch.no_grad():
            before = q()
        finetune_decoder(ae, z, x, c["decoder"]["steps"], c["decoder"]["batch"], seed=c["seed"], amp=amp, log=log)
        with torch.no_grad():
            after = q()
        log(f"decoder on val frames: {before:.2f} dB -> {after:.2f} dB")
        write_json(run / "evaluation" / "decoder.json", {"val_psnr_pretrained": before, "val_psnr_finetuned": after})
        atomic_torch_save({k: v.half().cpu() for k, v in ae.decoder.state_dict().items()}, dp)
        mark("decoder", t)
    ae = FrameAE(dp).to(dev).eval()
    rp, reader = run / "export" / "reader.pth", Reader(c["reader"]["width"]).to(dev)
    if not done("reader"):
        t = time.time()
        reader = train_reader(store, ae, c["reader"]["steps"], c["reader"]["batch"], seed=c["seed"], amp=amp, width=c["reader"]["width"], log=log)
        atomic_torch_save({k: v.cpu() for k, v in reader.state_dict().items()}, rp)
        mark("reader", t)
    reader.load_state_dict(torch.load(rp, map_location=dev, weights_only=True))
    reader.eval()
    tr = WMTrainer(c["mc"], c["fc"], c["train"], c["seed"], dev, run / "ckpt", micro=est["probe"]["micro"], total=steps, log=log)
    if not done("train"):
        t = time.time()
        if (run / "ckpt" / "last.pt").exists():
            tr.load()
            log(f"resuming training at step {tr.step} of {tr.total}")
        if c["train"]["compile"] and torch.device(dev).type == "cuda":
            tr.compile()
        val, evs = store.split("val"), {}
        for x in val:
            evs.setdefault(x["event"], x)

        def preview(model, step):
            cl = list(evs.values())
            z, _ = E.generate(model, store, cl, c["fc"], batch=len(cl), steps=c["eval"]["few_steps"], amp=amp)
            u8 = lambda q: ae.decode_u8(q.to(dev)).cpu().numpy()
            for x in cl:
                side_by_side(run / "previews" / f"{x['event']}_{step:06d}.mp4", [("MuJoCo render", u8(store.latents(x))), (f"World model, step {step}", u8(z[x["id"]]))])
        if tr.train(store, preview) == "interrupted":
            log("interrupted: checkpoint saved, continue with --resume")
            sys.exit(130)
        export(tr.best(), run, c)
        write_json(run / "evaluation" / "val_history.json", tr.hist)
        mark("train", t)
    if not done("evaluate"):
        t = time.time()
        evaluate_all(c, data, run, store, ae, reader, tr.best(), amp, log)
        mark("evaluate", t)
    return {s: read_json(run / "stages" / s)["seconds"] for s in ("encode", "decoder", "reader", "train", "evaluate")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "worldmodel_4090.yaml"))
    ap.add_argument("--data", default=str(ROOT / "data" / "worldmodel_v1"))
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke tests only")
    a = ap.parse_args(argv)
    c, data = load(a.config), Path(a.data)
    run = Path(a.runs) / f"{c['name']}_{identity(c, data)}"
    if (run / "COMPLETED").exists():
        print(f"{run} is complete; a finished run is never overwritten. Report: {run}/evaluation/REPORT.md")
        return
    if (run / "PLAN.json").exists() and not a.resume and not a.estimate_only:
        sys.exit(f"{run} already exists and is not finished. Continue it with --resume.")
    pf = preflight(c, data, Path(a.runs), a.allow_cpu)
    if not pf["ok"]:
        sys.exit("ABORT: preflight failed, nothing was trained")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    if a.resume and (run / "PLAN.json").exists():
        est = read_json(run / "PLAN.json")["estimate"]        # the length of a run is fixed once, a resume never changes it
    else:
        est = plan(c, data, dev)
        write_json(Path(a.runs) / "WORLDMODEL_ESTIMATE.json", {"estimate": est, "preflight": pf})
        if not est["ok"]:
            sys.exit(3)
    if a.estimate_only:
        print("Stopping after the estimate as requested; nothing was trained.")
        return
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "PLAN.json").exists():
        write_json(run / "PLAN.json", {"estimate": est, "preflight": pf, "code": code_revision(ROOT), "versions": dependency_versions(), "config": {k: v for k, v in c.items() if k not in ("mc", "fc")}})

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, flush=True)
        with open(run / "log.txt", "a") as f:
            f.write(line + "\n")
    took = execute(c, data, run, dev, est, log)
    write_json(run / "COMPLETED", {"seconds": took, "estimated_hours": est["total_hours"]})
    log(f"done, {sum(took.values()) / 3600:.2f} h (estimated {est['total_hours']:.2f} h). Report: {run}/evaluation/REPORT.md")


if __name__ == "__main__":
    main()
