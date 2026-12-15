"""Paired statistical comparison of estimators/policies over common random seeds.

Usage: python stats_tests.py --seeds 20 --out results
Writes results/per_seed.json and results/stats.json.
Test: exact paired sign-flip permutation test on per-seed differences (two-sided),
with 95% bootstrap confidence interval of the mean difference.
"""
import argparse
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np

from caps_sim import _job

METRICS = ("exposure_s_per_worker_h", "alarms_per_worker_h", "false_alert_s_per_worker_h", "f1")
CONFIGS = {"CAPS closed": ("CAPS (evidential)", True), "Bayes closed": ("Bayes-fusion", True),
           "CAPS open": ("CAPS (evidential)", False), "CV closed": ("CV-only", True)}
PAIRS = (("CAPS closed", "Bayes closed"), ("CAPS closed", "CAPS open"), ("CAPS closed", "CV closed"))


def sign_flip_p(d):
    d = np.asarray(d, float)
    n = len(d)
    obs = abs(d.mean())
    signs = np.array(list(itertools.product((-1, 1), repeat=n)), dtype=np.int8) if n <= 20 else None
    if signs is None:
        rng = np.random.default_rng(0)
        signs = rng.choice((-1, 1), size=(200000, n))
    means = np.abs((signs * d).mean(axis=1))
    return float((means >= obs - 1e-12).mean())


def boot_ci(d, B=10000):
    rng = np.random.default_rng(0)
    d = np.asarray(d, float)
    bs = rng.choice(d, size=(B, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=1800)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    per_seed = {}
    with Pool() as pool:
        for name, (m, cl) in CONFIGS.items():
            runs = pool.map(_job, [(dict(seed=s, horizon=args.horizon), m, cl) for s in range(args.seeds)])
            per_seed[name] = {k: [r[k] for r in runs] for k in METRICS}
            print(name, "done", flush=True)
    stats = {}
    for a, b in PAIRS:
        for k in METRICS:
            d = np.array(per_seed[a][k]) - np.array(per_seed[b][k])
            lo, hi = boot_ci(d)
            stats[f"{a} vs {b}|{k}"] = {"mean_diff": float(d.mean()), "ci95": [lo, hi], "p": sign_flip_p(d),
                                        "rel_change_pct": float(100 * d.mean() / np.mean(per_seed[b][k]))}
            print(a, "vs", b, k, round(d.mean(), 2), [round(lo, 2), round(hi, 2)], stats[f"{a} vs {b}|{k}"]["p"], flush=True)
    os.makedirs(args.out, exist_ok=True)
    json.dump(per_seed, open(os.path.join(args.out, "per_seed.json"), "w"), indent=1)
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
