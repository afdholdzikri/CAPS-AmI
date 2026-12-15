"""Illustrative single-worker trace (scripted, deterministic sensing) for CAPS-AmI.
Scenario: worker on a scaffold (helmet + harness required).
 t=100      helmet removed
 t=40-260   camera occlusion (re-observation possible on request)
 t=90-260   helmet wearable dropout
 worker corrects 10 s after the intervention level reaches 2.
Usage: python trace_example.py figs
Output: Elsevier-compliant PNG (1000 dpi, 90 mm wide, Arial/Helvetica >= 7 pt).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from caps_sim import (A, I, W, THETA, SimConfig, Estimator, SupervisoryPolicy, wearable_obs, betp)
from make_figures import STYLE, SINGLE, MM, save

out = sys.argv[1] if len(sys.argv) > 1 else "figs"
os.makedirs(out, exist_ok=True)
cfg = SimConfig(wear_acc=1.0)
rng = np.random.default_rng(0)
T = 300
caps, bayes = Estimator("CAPS (evidential)", cfg), Estimator("Bayes-fusion", cfg)
pol = SupervisoryPolicy(cfg)
state, corrected_at, reobs, log_verify = W, None, 0, []
log = {k: [] for k in ("mA", "mTheta", "pA_bayes", "risk", "level", "true")}
w_helmet, w_harness = 1.0, 1.0
for t in range(T):
    if t == 100:
        state = A
    if pol.level >= 2 and state == A and corrected_at is None:
        corrected_at = t + 10          # worker complies 10 s after supervisor alert
    if corrected_at is not None and t >= corrected_at:
        state = W
    visible = (not (40 <= t < 260)) or reobs > 0
    online = not (90 <= t < 260)
    reobs = max(0, reobs - 1)
    lab, conf = (state, 0.8) if visible else (None, 0.0)
    m_w = wearable_obs(rng, state, online, "helmet", cfg)
    p, u = caps.update(lab, conf, m_w)
    pb, _ = bayes.update(lab, conf, m_w)
    g = p[A] + 0.7 * p[I]
    risk = w_helmet * g     # harness assumed correctly worn
    level, verify = pol.step(risk, u)
    if verify and reobs == 0:
        reobs = 15                    # PTZ camera re-targets the worker for 15 s
        log_verify.append(t)
    log["mA"].append(caps.m[1]); log["mTheta"].append(caps.m[THETA])
    log["pA_bayes"].append(pb[A]); log["risk"].append(risk); log["level"].append(level)
    log["true"].append(1 if state == A else 0)

plt.rcParams.update(STYLE)
fig, axs = plt.subplots(3, 1, figsize=(SINGLE, 95 * MM), sharex=True, layout="constrained")
t = np.arange(T)
for ax in axs:
    ax.axvspan(40, 260, color="#bbbbbb", alpha=0.30, lw=0)
    ax.axvspan(90, 260, color="#f2c14e", alpha=0.25, lw=0)
for v in log_verify:
    axs[1].axvline(v, color="#2a9d8f", lw=0.6)
axs[0].plot(t, log["true"], "k:", lw=1, label="true absent")
axs[0].plot(t, log["mA"], color="#d1495b", label="CAPS $m(\\{A\\})$")
axs[0].plot(t, log["pA_bayes"], color="#2f6fb0", label="Bayes $P(A)$")
axs[0].set_ylabel("Belief")
fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False, handlelength=1.5, columnspacing=0.8)
axs[1].plot(t, log["mTheta"], color="#6a4c93", label="CAPS $m(\\Theta)$")
axs[1].axhline(cfg.u_verify, color="#6a4c93", ls="--", lw=0.8)
axs[1].set_ylabel("Ignorance")
axs[2].plot(t, log["risk"], color="#333333", label="risk $r_i$")
ax2 = axs[2].twinx()
ax2.step(t, log["level"], where="post", color="#d1495b", lw=1)
ax2.set_ylabel("Level $a$", color="#d1495b"); ax2.set_yticks([0, 1, 2, 3])
axs[2].set_ylabel("Risk"); axs[2].set_xlabel("Time (s)")
save(fig, out, "fig_trace")
print("violation onset 100; level>=1 at", next(i for i, l in enumerate(log["level"]) if l >= 1),
      "; level>=2 at", next(i for i, l in enumerate(log["level"]) if l >= 2), "; corrected at", corrected_at,
      "; verify at", log_verify[:5], "; bayes P(A) at t=99", round(log["pA_bayes"][99], 3),
      "; bayes max P(A) 100-130", round(max(log["pA_bayes"][100:130]), 3))
