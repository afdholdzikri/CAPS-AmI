"""Generate figures and LaTeX table from CAPS-AmI simulation results.
Usage: python make_figures.py results figs
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res_dir, fig_dir = sys.argv[1], sys.argv[2]
os.makedirs(fig_dir, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
COL = {"CV-only": "#8c8c8c", "Wearable-only": "#c9a227", "Rule-OR": "#a05195",
       "Bayes-fusion": "#2f6fb0", "CAPS (evidential)": "#d1495b"}

main = json.load(open(os.path.join(res_dir, "main_results.json")))

# ---- Table
rows = []
for key, v in main.items():
    m, loop = key.split(" | ")
    rows.append((m, loop.replace("-loop", ""), v))
with open(os.path.join(fig_dir, "table_main.tex"), "w") as f:
    for m, loop, v in rows:
        def fmt(k, d=1):
            mu, sd = v[k]
            return f"{mu:.{d}f}$\\pm${sd:.{d}f}"
        f.write(f"{m} & {loop} & {fmt('exposure_s_per_worker_h')} & {fmt('alarms_per_worker_h')} & "
                f"{fmt('false_alert_s_per_worker_h')} & {fmt('switches_per_worker_h')} & {fmt('f1', 2)} \\\\\n")

# ---- Fig: exposure vs alarm burden (main)
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for m, loop, v in rows:
    ax.scatter(v["alarms_per_worker_h"][0], v["exposure_s_per_worker_h"][0], s=30 + v["false_alert_s_per_worker_h"][0] / 15,
               marker="o" if loop == "closed" else "^", color=COL[m], alpha=0.85, edgecolor="k", linewidth=0.4)
for m in COL:
    ax.scatter([], [], color=COL[m], label=m, s=20)
ax.scatter([], [], marker="^", color="w", edgecolor="k", label="open loop")
ax.scatter([], [], marker="o", color="w", edgecolor="k", label="closed loop")
ax.set_xscale("log")
ax.set_xlabel("Alarm burden (alarms / worker-h, log)")
ax.set_ylabel("Protection-gap exposure (s / worker-h)")
ax.legend(fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "fig_main_tradeoff.pdf"), bbox_inches="tight")

# ---- Fig: sensitivity
sens_p = os.path.join(res_dir, "sensitivity.json")
if os.path.exists(sens_p):
    sens = json.load(open(sens_p))
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.0), sharex="col")
    for c, (name, lab) in enumerate((("occl_on", "Occlusion onset rate (1/s)"), ("drop_on", "Wearable dropout onset rate (1/s)"))):
        for r, (met, ylab) in enumerate((("false_alert_s_per_worker_h", "False-alert time (s / worker-h)"), ("exposure_s_per_worker_h", "Exposure (s / worker-h)"))):
            ax = axs[r, c]
            for m in ("CV-only", "Bayes-fusion", "CAPS (evidential)"):
                pts = sorted((float(k.split("|")[1]), v[met]) for k, v in sens.items()
                             if k.startswith(name + "|") and k.endswith("|" + m))
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", ms=3, color=COL[m], label=m)
            ax.set_xscale("log"); ax.set_ylabel(ylab)
            if r == 1: ax.set_xlabel(lab)
    axs[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_sensitivity.pdf"), bbox_inches="tight")

# ---- Fig: Pareto
par_p = os.path.join(res_dir, "pareto.json")
if os.path.exists(par_p):
    par = json.load(open(par_p))
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in ("Bayes-fusion", "CAPS (evidential)"):
        pts = [(v["alarms_per_worker_h"], v["exposure_s_per_worker_h"]) for k, v in par.items() if k.endswith("|" + m)]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color=COL[m], label=m, alpha=0.8)
        pts.sort()
        front, best = [], float("inf")
        for x, y in pts:
            if y < best:
                front.append((x, y)); best = y
        ax.step([p[0] for p in front], [p[1] for p in front], where="post", color=COL[m], lw=1)
    ax.set_xlabel("Alarm burden (alarms / worker-h)")
    ax.set_ylabel("Exposure (s / worker-h)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_pareto.pdf"), bbox_inches="tight")
print("figures written to", fig_dir)
