"""Plot a campaign's results (success with CIs, paired differences, PPO learning curves, generator quality).

    python scripts/plot_campaign_results.py ../results/campaign_6989f29631 docs/media/results_overview.png
Needs matplotlib. Reads campaign/REPORT.json, campaign/ppo/*/train.jsonl, run/evaluation/evaluation_report.json.
"""
import glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = sys.argv[1], sys.argv[2]
R = json.load(open(f"{root}/campaign/REPORT.json"))
pol = ["scripted_baseline", "base_only", "procedural", "diffusion"]
lab = {"scripted_baseline": "Scripted baseline", "base_only": "PPO: base only", "procedural": "PPO: + procedural", "diffusion": "PPO: + diffusion"}
col = {"scripted_baseline": "#8a8a8a", "base_only": "#2b6cb0", "procedural": "#dd8a2b", "diffusion": "#2f9e6e"}
fig, ax = plt.subplots(2, 2, figsize=(15, 10.5))
a = ax[0, 0]
groups = [("eval_test", "all", "TEST\nall"), ("eval_test", "rare", "TEST\nrare (sev>=0.7)"), ("eval_ood", "all", "OOD\nall"), ("eval_ood", "rare", "OOD\nrare")]
for i, p in enumerate(pol):
    ms, lo, hi = [], [], []
    for s, sub, _ in groups:
        m, l, h = R["arms"][p][s][f"success_{sub}"]
        ms.append(100 * m); lo.append(100 * (m - l)); hi.append(100 * (h - m))
    x = np.arange(len(groups)) + (i - 1.5) * 0.2
    a.bar(x, ms, 0.2, yerr=[lo, hi], capsize=3, color=col[p], label=lab[p])
    for xx, mm in zip(x, ms):
        a.text(xx, mm + 2.2, f"{mm:.1f}", ha="center", fontsize=7.5)
a.set_xticks(np.arange(len(groups))); a.set_xticklabels([g[2] for g in groups]); a.set_ylabel("Task success (%)"); a.set_ylim(0, 75)
a.set_title("Held-out success (mean of seeds, 95% bootstrap CI)"); a.legend(fontsize=8); a.grid(axis="y", alpha=.3)
a = ax[0, 1]
cmp = [("base_only-vs-scripted_baseline", "PPO base only - scripted"), ("procedural-vs-base_only", "+procedural - base only"),
       ("diffusion-vs-base_only", "+diffusion - base only"), ("diffusion-vs-procedural", "+diffusion - +procedural")]
for sub, mk in (("all", "o"), ("rare", "s")):
    for i, (k, l) in enumerate(cmp):
        d, lo, hi, _ = R["comparisons"][f"{k}__eval_test__{sub}"]
        y = i + (0.15 if sub == "rare" else -0.15)
        sig = lo > 0 or hi < 0
        a.errorbar(100 * d, y, xerr=[[100 * (d - lo)], [100 * (hi - d)]], fmt=mk, color="#c0392b" if sig else "#555", capsize=3)
        a.text(100 * hi + 0.3, y, f"{100 * d:+.1f} pp ({sub}){' *' if sig else ''}", va="center", fontsize=8)
a.axvline(0, color="k", lw=.8); a.set_yticks(range(len(cmp))); a.set_yticklabels([c[1] for c in cmp]); a.invert_yaxis()
a.set_xlabel("Difference on TEST (percentage points)"); a.set_xlim(-5, 12); a.grid(axis="x", alpha=.3)
a.set_title("Paired differences, 95% CI (red * = CI excludes 0)")
a = ax[1, 0]
for arm in ["base_only", "procedural", "diffusion"]:
    curves = []
    for f in sorted(glob.glob(f"{root}/campaign/ppo/{arm}_s*/train.jsonl")):
        h = [json.loads(l) for l in open(f)]
        curves.append(([x["global_step"] for x in h], [x.get("success_rate", np.nan) for x in h]))
    n = min(len(c[0]) for c in curves)
    xs = np.array(curves[0][0][:n]) / 1e6
    Y = np.array([c[1][:n] for c in curves]) * 100
    a.plot(xs, np.nanmean(Y, 0), color=col[arm], label=lab[arm])
    a.fill_between(xs, np.nanmin(Y, 0), np.nanmax(Y, 0), color=col[arm], alpha=.15)
a.set_xlabel("Policy decisions (millions)"); a.set_ylabel("Training-episode success (%)"); a.grid(alpha=.3); a.legend(fontsize=8)
a.set_title("Residual-PPO learning curves (mean, min-max over seeds; mixtures differ per arm)")
a = ax[1, 1]
sm = json.load(open(f"{root}/run/evaluation/evaluation_report.json"))["summary"]
mets = [("valid_ratio", "Valid %"), ("condition_severity_mae", "Severity MAE x100"), ("coverage_cells_fraction", "Coverage cells %"),
        ("rare_cell_coverage", "Rare-cell coverage %"), ("memorization_rate", "Memorization %"), ("sim_instability_rate", "Sim instability %")]
x = np.arange(len(mets))
for i, (g, c) in enumerate((("learned", "#2f9e6e"), ("procedural", "#dd8a2b"))):
    v = [sm[g][m] * 100 for m, _ in mets]
    a.bar(x + (i - .5) * .38, v, .38, color=c, label="diffusion (learned)" if g == "learned" else "procedural")
a.set_xticks(x); a.set_xticklabels([m[1] for m in mets], rotation=20, fontsize=8); a.set_yscale("symlog", linthresh=1)
a.set_title("Generator quality"); a.legend(fontsize=8); a.grid(axis="y", alpha=.3)
fig.suptitle(f"RareSimDiff - {R['campaign_id']} (simulation only, proxy robot)", fontsize=13)
fig.tight_layout(); fig.savefig(out, dpi=130)
print("wrote", out)
