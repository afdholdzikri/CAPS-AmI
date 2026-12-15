"""
CAPS-AmI: Context-Aware Protective-State framework for Ambient Intelligence.
Reproducible lightweight simulation (no field experiment, no human subjects).

Usage:
    python caps_sim.py --seeds 30 --out results
Requires: numpy, matplotlib.
"""
import argparse
import json
import os
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# 1. Representation: frame of discernment, PPE items, hazards, requirement map
# ---------------------------------------------------------------------------
A, I, W = 0, 1, 2                      # Absent, Improperly worn, Worn correctly
STATES = ("A", "I", "W")
# Focal sets over Theta={A,I,W} encoded as bitmasks: A=1, I=2, W=4
FOCAL = [1, 2, 4, 3, 5, 6, 7]           # all non-empty subsets
THETA = 7
PPE = ("helmet", "vest", "gloves", "goggles", "harness")
HAZARDS = ("falling_object", "vehicle", "sharp_material", "chemical_splash", "work_at_height")
# Requirement map R: hazard -> required PPE (derived from public OSHA/ISO guidance categories)
REQ = {
    "falling_object": {"helmet"},
    "vehicle": {"vest"},
    "sharp_material": {"gloves"},
    "chemical_splash": {"goggles", "gloves"},
    "work_at_height": {"harness", "helmet"},
}
# Hazard severity weights (normalised consequence classes, ordinal 1-3 -> weights)
SEVERITY = {"helmet": 1.0, "vest": 0.6, "gloves": 0.4, "goggles": 0.6, "harness": 1.0}
ZONES = {                                  # zone -> active hazards
    "office": set(),
    "storage": {"vehicle"},
    "fabrication": {"falling_object", "sharp_material", "vehicle"},
    "chemical": {"chemical_splash", "vehicle"},
    "scaffold": {"work_at_height", "falling_object"},
}
ZONE_NAMES = list(ZONES)


def required_ppe(zone):
    out = set()
    for h in ZONES[zone]:
        out |= REQ[h]
    return out


# ---------------------------------------------------------------------------
# 2. Evidential operators (Dempster-Shafer)
# ---------------------------------------------------------------------------
def vacuous():
    m = np.zeros(8)
    m[THETA] = 1.0
    return m


def discount(m, alpha):
    """Shafer discounting with reliability alpha in [0,1]."""
    out = alpha * m
    out[THETA] += 1.0 - alpha
    return out


def combine(m1, m2):
    """Dempster's rule with Yager fallback when conflict is high."""
    out = np.zeros(8)
    k = 0.0
    for a in FOCAL:
        if m1[a] == 0:
            continue
        for b in FOCAL:
            if m2[b] == 0:
                continue
            c = a & b
            p = m1[a] * m2[b]
            if c == 0:
                k += p
            else:
                out[c] += p
    if k > 0.95:                     # near-total conflict: Yager rule, move conflict to ignorance
        out[THETA] += k
        return out
    return out / (1.0 - k)


def betp(m):
    """Pignistic probability over singletons A, I, W."""
    p = np.zeros(3)
    for s in FOCAL:
        members = [i for i in range(3) if s & (1 << i)]
        for i in members:
            p[i] += m[s] / len(members)
    return p


# ---------------------------------------------------------------------------
# 3. Sensor models (vision + wearable)
# ---------------------------------------------------------------------------
@dataclass
class SimConfig:
    n_workers: int = 20
    horizon: int = 3600                     # seconds (1 Hz)
    p_move: float = 1 / 300                 # zone change per second
    p_violate: float = 1 / 900              # PPE removal / misuse onset per item per second
    p_self_correct: float = 1 / 600         # spontaneous correction
    p_correct_nudge: float = 1 / 20         # correction rate under level-1 nudge
    p_correct_alert: float = 1 / 8          # under level-2 supervisor alert
    p_correct_lock: float = 1 / 3           # under level-3 interlock
    occl_on: float = 1 / 60                 # occlusion process (vision)
    occl_off: float = 1 / 15
    vis_acc: float = 0.90                   # vision accuracy when visible
    drop_on: float = 1 / 1200               # wearable dropout process
    drop_off: float = 1 / 120
    wear_acc: float = 0.97
    lam: float = 0.85                       # temporal forgetting (reliability of previous belief)
    # supervisory policy
    theta_up: tuple = (0.35, 0.55, 0.75)
    theta_down: float = 0.20
    dwell: int = 5                          # seconds above threshold before escalation
    u_verify: float = 0.6                   # ignorance level that triggers active re-observation
    fatigue_beta: float = 0.15              # alarm-fatigue: response decays with recent alarm count
    fatigue_window: int = 600               # seconds
    use_verify: bool = True                 # ablation: uncertainty-triggered re-observation
    use_context: bool = True                # ablation: context-conditioned requirements
    seed: int = 0


def vision_obs(rng, true_s, visible, cfg):
    """Returns (label or None, confidence). Vision distinguishes A/I/W but confuses I<->W."""
    if not visible:
        return None, 0.0
    if rng.random() < cfg.vis_acc:
        lab = true_s
    else:
        lab = {A: rng.choice([I, W]), I: W, W: I}[true_s]
    conf = float(np.clip(rng.normal(0.8, 0.1), 0.3, 0.99))
    return lab, conf


def wearable_obs(rng, true_s, online, item, cfg):
    """Wearable (BLE tag + strap/clip contact) senses donning, but only some items expose fit.
    Returns mass function directly over 2^Theta."""
    m = vacuous()
    if not online:
        return m
    fit_sensing = item in ("helmet", "harness")      # chin-strap / buckle sensors
    ok = rng.random() < cfg.wear_acc
    if true_s == A:
        obs = A if ok else W
    else:
        obs = (true_s if fit_sensing else W) if ok else A
    m = np.zeros(8)
    if obs == A:
        m[1] = 1.0
    elif fit_sensing:
        m[1 << obs] = 1.0
    else:
        m[2 | 4] = 1.0                 # "worn" but fit unknown: {I, W}
    return discount(m, cfg.wear_acc)


def vision_mass(lab, conf, cfg):
    if lab is None:
        return vacuous()
    m = np.zeros(8)
    m[1 << lab] = 1.0
    return discount(m, conf * cfg.vis_acc)


# ---------------------------------------------------------------------------
# 4. Estimators (baselines + proposed)
# ---------------------------------------------------------------------------
METHODS = ("CV-only", "Wearable-only", "Rule-OR", "Bayes-fusion", "CAPS (evidential)")


class Estimator:
    def __init__(self, method, cfg):
        self.method, self.cfg = method, cfg
        self.m = vacuous()                  # evidential state
        self.p = np.array([1 / 3] * 3)      # Bayesian state
        self.last_cv = W
        self.last_wear = W

    def update(self, lab, conf, m_w):
        cfg = self.cfg
        if self.method == "CV-only":
            if lab is not None:
                self.last_cv = lab
            p = np.full(3, 0.0); p[self.last_cv] = 1.0
            return p, 0.0
        if self.method == "Wearable-only":
            if m_w[THETA] < 1.0:
                b = betp(m_w); self.last_wear = int(np.argmax(b))
            p = np.full(3, 0.0); p[self.last_wear] = 1.0
            return p, 0.0
        if self.method == "Rule-OR":       # violation if any modality says violation
            if lab is not None:
                self.last_cv = lab
            if m_w[THETA] < 1.0:
                self.last_wear = int(np.argmax(betp(m_w)))
            s = A if A in (self.last_cv, self.last_wear) else (I if I in (self.last_cv, self.last_wear) else W)
            p = np.full(3, 0.0); p[s] = 1.0
            return p, 0.0
        if self.method == "Bayes-fusion":  # naive Bayes HMM-style filter, ignores missingness semantics
            prior = cfg.lam * self.p + (1 - cfg.lam) / 3
            lik = np.ones(3)
            if lab is not None:
                lik *= np.where(np.arange(3) == lab, cfg.vis_acc, (1 - cfg.vis_acc) / 2)
            if m_w[THETA] < 1.0:
                lik *= np.clip(betp(m_w), 0.02, 1.0)
            post = prior * lik
            self.p = post / post.sum()
            return self.p, 0.0
        # CAPS: evidential temporal filter
        m_prev = discount(self.m, cfg.lam)
        m = combine(m_prev, vision_mass(lab, conf, cfg))
        m = combine(m, m_w)
        self.m = m
        # decision uses belief (lower probability) of singletons: no alarm without supporting evidence
        return np.array([m[1], m[2], m[4]]), float(m[THETA] + m[2 | 4] * 0.5)


# ---------------------------------------------------------------------------
# 5. Supervisory policy
# ---------------------------------------------------------------------------
class OpenLoopPolicy:
    """Immediate alarm whenever risk exceeds the first threshold (typical in literature)."""
    def __init__(self, cfg):
        self.cfg, self.level = cfg, 0

    def step(self, r, u):
        self.level = 2 if r > self.cfg.theta_up[0] else 0
        return self.level, False


class SupervisoryPolicy:
    """Hysteresis + dwell-time escalation with uncertainty-triggered verification."""
    def __init__(self, cfg):
        self.cfg, self.level, self.cnt, self.down = cfg, 0, 0, 0

    def step(self, r, u):
        cfg = self.cfg
        verify = u > cfg.u_verify
        if self.level < 3 and r > cfg.theta_up[self.level]:
            self.cnt += 1
            if self.cnt >= cfg.dwell:
                self.level += 1; self.cnt = 0
            self.down = 0
        elif r < cfg.theta_down:
            self.down += 1; self.cnt = 0
            if self.down >= cfg.dwell:          # de-escalate only after sustained low risk
                self.level, self.down = 0, 0
        else:
            self.cnt, self.down = 0, 0
        return self.level, verify


# ---------------------------------------------------------------------------
# 6. Simulation loop
# ---------------------------------------------------------------------------
def run(cfg, method, closed_loop):
    rng = np.random.default_rng(cfg.seed)
    N, T, K = cfg.n_workers, cfg.horizon, len(PPE)
    zone = rng.integers(0, len(ZONE_NAMES), N)
    state = np.full((N, K), W)
    visible = np.ones((N,), bool)
    online = np.ones((N, K), bool)
    est = [[Estimator(method, cfg) for _ in range(K)] for _ in range(N)]
    pol = [(SupervisoryPolicy(cfg) if closed_loop else OpenLoopPolicy(cfg)) for _ in range(N)]
    prev_level = np.zeros(N, int)
    alarm_times = [[] for _ in range(N)]   # for alarm-fatigue model

    exposure = 0.0          # severity-weighted seconds of true protection gap while unattended (level 0)
    total_exposure = 0.0    # severity-weighted seconds of true protection gap (safety outcome)
    alarms = 0              # transitions into an alert level >= 2
    false_alarm_s = 0       # seconds at level>=1 while truly no gap
    switches = 0
    tti, onset = [], np.full(N, -1)
    tp = fp = fn = tn = 0
    verifications = 0

    for t in range(T):
        # --- environment dynamics
        mv = rng.random(N) < cfg.p_move
        zone[mv] = rng.integers(0, len(ZONE_NAMES), mv.sum())
        visible = np.where(visible, rng.random(N) > cfg.occl_on, rng.random(N) < cfg.occl_off)
        online = np.where(online, rng.random((N, K)) > cfg.drop_on, rng.random((N, K)) < cfg.drop_off)
        for i in range(N):
            lvl = prev_level[i]
            pc = [cfg.p_self_correct, cfg.p_correct_nudge, cfg.p_correct_alert, cfg.p_correct_lock][lvl]
            if lvl > 0:   # alarm fatigue: responsiveness decays with recent alarm onsets
                alarm_times[i] = [a for a in alarm_times[i] if t - a < cfg.fatigue_window]
                pc = max(cfg.p_self_correct, pc / (1.0 + cfg.fatigue_beta * len(alarm_times[i])))
            for k in range(K):
                if state[i, k] == W and rng.random() < cfg.p_violate:
                    state[i, k] = A if rng.random() < 0.6 else I
                elif state[i, k] != W and rng.random() < pc:
                    state[i, k] = W
        # --- sensing, estimation, risk, control
        for i in range(N):
            req = required_ppe(ZONE_NAMES[zone[i]])
            req_est = req if cfg.use_context else set(PPE)
            r_hat, u_hat, true_gap = 0.0, 0.0, 0.0
            wsum = sum(SEVERITY[p] for p in req) or 1.0
            wsum_est = sum(SEVERITY[p] for p in req_est) or 1.0
            vis_i = visible[i]
            for k, item in enumerate(PPE):
                s = state[i, k]
                lab, conf = vision_obs(rng, s, vis_i, cfg)
                m_w = wearable_obs(rng, s, online[i, k], item, cfg)
                p, u = est[i][k].update(lab, conf, m_w)
                if item in req_est:            # risk = severity-weighted worst-case gap
                    g_hat = p[A] + 0.7 * p[I]
                    r_hat = max(r_hat, SEVERITY[item] * g_hat)
                    u_hat = max(u_hat, u)
                if item in req:                # exposure = severity-weighted sum of gaps
                    g = 1.0 if s == A else (0.7 if s == I else 0.0)
                    true_gap += SEVERITY[item] * g
            level, verify = pol[i].step(r_hat, u_hat)
            if verify and cfg.use_verify:
                verifications += 1
                visible[i] = True                      # active re-observation (PTZ / alternate camera)
            if level >= 1 and prev_level[i] == 0:
                alarm_times[i].append(t)
            if level >= 2 and prev_level[i] < 2:
                alarms += 1
            if level != prev_level[i]:
                switches += 1
            gap_true = true_gap > 0.0
            if gap_true and onset[i] < 0:
                onset[i] = t
            if gap_true and level >= 1 and onset[i] >= 0:
                tti.append(t - onset[i]); onset[i] = -2      # -2: already intervened in this episode
            if not gap_true:
                onset[i] = -1
            total_exposure += true_gap
            if gap_true and level == 0:
                exposure += true_gap
            if not gap_true and level >= 1:
                false_alarm_s += 1
            flag = r_hat > cfg.theta_up[0]
            tp += gap_true and flag; fp += (not gap_true) and flag
            fn += gap_true and not flag; tn += (not gap_true) and not flag
            prev_level[i] = level

    hours = N * T / 3600
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {
        "exposure_s_per_worker_h": total_exposure / hours,
        "unattended_exposure_s_per_worker_h": exposure / hours,
        "alarms_per_worker_h": alarms / hours,
        "false_alert_s_per_worker_h": false_alarm_s / hours,
        "switches_per_worker_h": switches / hours,
        "time_to_intervention_s": float(np.mean(tti)) if tti else float("nan"),
        "f1": 2 * prec * rec / max(prec + rec, 1e-9),
        "verifications_per_worker_h": verifications / hours,
    }


def _job(args):
    cfg_kwargs, method, cl = args
    return run(SimConfig(**cfg_kwargs), method, cl)


def batch(pool, method, cl, seeds, **kw):
    runs = pool.map(_job, [(dict(seed=s, **kw), method, cl) for s in range(seeds)])
    return {m: (float(np.nanmean([r[m] for r in runs])), float(np.nanstd([r[m] for r in runs]))) for m in runs[0]}


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=1800)
    ap.add_argument("--out", default="results")
    ap.add_argument("--sweep", action="store_true", help="also run sensitivity and Pareto sweeps")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    H = args.horizon
    with Pool() as pool:
        results = {}
        for method in METHODS:
            for cl in (False, True):
                key = f"{method} | {'closed' if cl else 'open'}-loop"
                results[key] = batch(pool, method, cl, args.seeds, horizon=H)
                print(key, {m: round(v[0], 2) for m, v in results[key].items()}, flush=True)
        with open(os.path.join(args.out, "main_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        abl = {}
        for name, kw in (("full", {}), ("no re-observation", {"use_verify": False}),
                         ("no context map", {"use_context": False})):
            r = batch(pool, "CAPS (evidential)", True, args.seeds, horizon=H, **kw)
            abl[name] = r
            print("ablation", name, {m: round(v[0], 2) for m, v in r.items()}, flush=True)
        with open(os.path.join(args.out, "ablation.json"), "w") as f:
            json.dump(abl, f, indent=2)
        if not args.sweep:
            return
        sens = {}
        for name, grid in (("occl_on", (1 / 240, 1 / 60, 1 / 20, 1 / 8)), ("drop_on", (1 / 2400, 1 / 600, 1 / 150, 1 / 40))):
            for v in grid:
                for method in ("CV-only", "Bayes-fusion", "CAPS (evidential)"):
                    r = batch(pool, method, True, max(5, args.seeds // 2), horizon=H, **{name: v})
                    sens[f"{name}|{v:.5f}|{method}"] = {m: x[0] for m, x in r.items()}
                    print("sens", name, round(v, 5), method, round(r["exposure_s_per_worker_h"][0], 1),
                          round(r["false_alert_s_per_worker_h"][0], 1), round(r["f1"][0], 3), flush=True)
        with open(os.path.join(args.out, "sensitivity.json"), "w") as f:
            json.dump(sens, f, indent=2)
        pareto = {}
        for scale in (0.6, 0.8, 1.0, 1.2):
            for dwell in (1, 3, 5, 10):
                th = tuple(min(0.95, x * scale) for x in SimConfig().theta_up)
                for method in ("Bayes-fusion", "CAPS (evidential)"):
                    r = batch(pool, method, True, max(5, args.seeds // 2), horizon=H, theta_up=th, dwell=dwell)
                    pareto[f"{scale}|{dwell}|{method}"] = {m: x[0] for m, x in r.items()}
                    print("pareto", scale, dwell, method, round(r["exposure_s_per_worker_h"][0], 1),
                          round(r["alarms_per_worker_h"][0], 2), flush=True)
        with open(os.path.join(args.out, "pareto.json"), "w") as f:
            json.dump(pareto, f, indent=2)


if __name__ == "__main__":
    main()
