"""Generate figures (Elsevier-compliant PNG) and the main LaTeX table from CAPS-AmI results.

Usage: python make_figures.py results figs

Elsevier artwork compliance:
  * PNG, lossless, RGB, white background, 1000 dpi (meets the line-art minimum of
    1000 dpi and the combination-art minimum of 500 dpi).
  * Widths: single column 90 mm, double column 190 mm.
  * Fonts: Arial/Helvetica (falls back to the metric-compatible Liberation Sans),
    at least 7 pt; line weights 0.5-1.5 pt.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
SINGLE, DOUBLE = 90 * MM, 190 * MM
DPI = 1000

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.2, "lines.markersize": 4,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": DPI, "savefig.facecolor": "white", "figure.facecolor": "white",
    "savefig.pad_inches": 0.02,
}
COL = {"CV-only": "#7f7f7f", "Wearable-only": "#c9a227", "Rule-OR": "#a05195",
       "Bayes-fusion": "#2f6fb0", "CAPS (evidential)": "#d1495b"}


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name + ".png")
    fig.savefig(path, format="png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    from PIL import Image                      # flatten to RGB (no alpha channel), keep 1000 dpi tag
    Image.open(path).convert("RGB").save(path, dpi=(DPI, DPI), optimize=True)
    return path


def main(res_dir, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update(STYLE)
    main_res = json.load(open(os.path.join(res_dir, "main_results.json")))

    # ---- LaTeX table
    rows = []
    for key, v in main_res.items():
        m, loop = key.split(" | ")
        rows.append((m, loop.replace("-loop", ""), v))
    with open(os.path.join(fig_dir, "table_main.tex"), "w") as f:
        for m, loop, v in rows:
            def fmt(k, d=1):
                mu, sd = v[k]
                return f"{mu:.{d}f}$\\pm${sd:.{d}f}"
            f.write(f"{m} & {loop} & {fmt('exposure_s_per_worker_h')} & {fmt('alarms_per_worker_h')} & "
                    f"{fmt('false_alert_s_per_worker_h')} & {fmt('switches_per_worker_h')} & {fmt('f1', 2)} \\\\\n")

    # ---- Fig: exposure vs alarm burden
    fig, ax = plt.subplots(figsize=(SINGLE, 70 * MM), layout="constrained")
    for m, loop, v in rows:
        ax.scatter(v["alarms_per_worker_h"][0], v["exposure_s_per_worker_h"][0],
                   s=20 + v["false_alert_s_per_worker_h"][0] / 20,
                   marker="o" if loop == "closed" else "^", color=COL[m], alpha=0.85,
                   edgecolor="k", linewidth=0.5)
    handles = [ax.scatter([], [], color=COL[m], s=20, label=m.replace(" (evidential)", "")) for m in COL]
    handles += [ax.scatter([], [], marker="^", color="w", edgecolor="k", linewidth=0.5, label="Open loop"),
                ax.scatter([], [], marker="o", color="w", edgecolor="k", linewidth=0.5, label="Closed loop")]
    ax.set_xscale("log")
    ax.set_xlabel("Alarm burden (alarms per worker-hour)")
    ax.set_ylabel("Exposure (s per worker-hour)")
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False,
               handletextpad=0.2, columnspacing=0.8)
    save(fig, fig_dir, "fig_main_tradeoff")

    # ---- Fig: sensitivity (2 x 2)
    sens_p = os.path.join(res_dir, "sensitivity.json")
    if os.path.exists(sens_p):
        sens = json.load(open(sens_p))
        fig, axs = plt.subplots(2, 2, figsize=(DOUBLE, 110 * MM), sharex="col", layout="constrained")
        for c, (name, lab) in enumerate((("occl_on", "Occlusion onset rate (1/s)"),
                                          ("drop_on", "Wearable dropout onset rate (1/s)"))):
            for r, (met, ylab) in enumerate((("false_alert_s_per_worker_h", "False-alert time (s per worker-hour)"),
                                             ("exposure_s_per_worker_h", "Exposure (s per worker-hour)"))):
                ax = axs[r, c]
                for m in ("CV-only", "Bayes-fusion", "CAPS (evidential)"):
                    pts = sorted((float(k.split("|")[1]), v[met]) for k, v in sens.items()
                                 if k.startswith(name + "|") and k.endswith("|" + m))
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=COL[m],
                            label=m.replace(" (evidential)", ""))
                ax.set_xscale("log"); ax.set_ylabel(ylab)
                ax.text(-0.02, 1.04, "(" + "abcd"[2 * r + c] + ")", transform=ax.transAxes, fontweight="bold")
                if r == 1:
                    ax.set_xlabel(lab)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
        save(fig, fig_dir, "fig_sensitivity")

    # ---- Fig: Pareto
    par_p = os.path.join(res_dir, "pareto.json")
    if os.path.exists(par_p):
        par = json.load(open(par_p))
        fig, ax = plt.subplots(figsize=(SINGLE, 65 * MM), layout="constrained")
        for m in ("Bayes-fusion", "CAPS (evidential)"):
            pts = [(v["alarms_per_worker_h"], v["exposure_s_per_worker_h"]) for k, v in par.items() if k.endswith("|" + m)]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color=COL[m], alpha=0.85,
                       label=m.replace(" (evidential)", ""))
            pts.sort()
            front, best = [], float("inf")
            for x, y in pts:
                if y < best:
                    front.append((x, y)); best = y
            ax.step([p[0] for p in front], [p[1] for p in front], where="post", color=COL[m], lw=1.0)
        ax.set_xlabel("Alarm burden (alarms per worker-hour)")
        ax.set_ylabel("Exposure (s per worker-hour)")
        ax.legend(frameon=False)
        save(fig, fig_dir, "fig_pareto")
    # ---- Fig: parameter study (lambda, u*, detector accuracy)
    prm_p = os.path.join(res_dir, "params.json")
    if os.path.exists(prm_p):
        prm = json.load(open(prm_p))
        fig, axs = plt.subplots(2, 3, figsize=(DOUBLE, 105 * MM), sharex="col", layout="constrained")
        specs = (("lam", "Forgetting factor $\\lambda$"), ("u_verify", "Ignorance threshold $u^\\star$"),
                 ("vis_acc", "Detector accuracy $a_v$"))
        for c, (name, lab) in enumerate(specs):
            for r, (met, ylab) in enumerate((("false_alert_s_per_worker_h", "False-alert time (s per worker-hour)"),
                                             ("exposure_s_per_worker_h", "Exposure (s per worker-hour)"))):
                ax = axs[r, c]
                for m in ("Bayes-fusion", "CAPS (evidential)"):
                    pts = sorted((float(k.split("|")[1]), v[met][0]) for k, v in prm.items()
                                 if k.startswith(name + "|") and k.endswith("|" + m))
                    if pts:
                        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=COL[m],
                                label=m.replace(" (evidential)", ""))
                if name == "vis_acc":
                    pts = sorted((float(k.split("|")[1]), v[met][0]) for k, v in prm.items()
                                 if k.startswith("remedy|") and k.endswith("|0.7"))
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], "--s", color=COL["CAPS (evidential)"],
                            mfc="white", label="CAPS, $\\lambda=0.7$")
                if met == "false_alert_s_per_worker_h" and name != "u_verify":
                    ax.set_yscale("log")
                elif met == "false_alert_s_per_worker_h":
                    ax.set_ylim(0, 80)
                else:
                    ax.set_ylim(0, 230)
                ax.set_ylabel(ylab if c == 0 else "")
                ax.text(-0.02, 1.04, "(" + "abcdef"[3 * r + c] + ")", transform=ax.transAxes, fontweight="bold")
                if r == 1:
                    ax.set_xlabel(lab)
        h, l = axs[0, 2].get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
        save(fig, fig_dir, "fig_params")

    # ---- Fig: runtime scalability
    rt_p = os.path.join(res_dir, "runtime.json")
    if os.path.exists(rt_p):
        rt = {int(k): v for k, v in json.load(open(rt_p)).items()}
        fig, ax = plt.subplots(figsize=(SINGLE, 55 * MM), layout="constrained")
        ns = sorted(rt)
        ax.plot(ns, [rt[n] for n in ns], "-o", color=COL["CAPS (evidential)"], label="CAPS update (5 items)")
        ax.axhline(1000, color="k", ls="--", lw=0.8, label="1-s real-time budget")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Number of workers $N$"); ax.set_ylabel("Time per step (ms)")
        ax.legend(frameon=False)
        save(fig, fig_dir, "fig_runtime")
    # ---- Fig: per-seed distributions
    ps_p = os.path.join(res_dir, "per_seed.json")
    if os.path.exists(ps_p):
        ps = json.load(open(ps_p))
        order = ("CV closed", "Bayes closed", "CAPS open", "CAPS closed")
        cols = (COL["CV-only"], COL["Bayes-fusion"], "#f4a3ad", COL["CAPS (evidential)"])
        fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 60 * MM), layout="constrained")
        for ax, (met, lab) in zip(axs, (("exposure_s_per_worker_h", "Exposure (s per worker-hour)"),
                                        ("alarms_per_worker_h", "Alarms per worker-hour"),
                                        ("false_alert_s_per_worker_h", "False-alert time (s per worker-hour)"))):
            bp = ax.boxplot([ps[o][met] for o in order], patch_artist=True, widths=0.6,
                            medianprops=dict(color="k", lw=1.0), flierprops=dict(markersize=3))
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c); patch.set_linewidth(0.6)
            ax.set_xticks(range(1, 5), ["CV\nclosed", "Bayes\nclosed", "CAPS\nopen", "CAPS\nclosed"])
            ax.set_ylabel(lab)
            if met == "alarms_per_worker_h":
                ax.set_yscale("log")
        save(fig, fig_dir, "fig_boxplots")
    print("PNG figures (%d dpi) written to %s" % (DPI, fig_dir))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
