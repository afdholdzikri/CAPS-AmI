"""Additional parameter studies and runtime benchmark for CAPS-AmI.

Usage: python extra_sweeps.py --seeds 10 --out results
Writes results/params.json and results/runtime.json.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from caps_sim import PPE, Estimator, SimConfig, SupervisoryPolicy, batch, vacuous, wearable_obs, vision_obs


def runtime_benchmark(n_list=(10, 50, 100, 500, 1000), steps=50):
    """Wall-clock time of one reasoning+regulation update for N workers x 5 items (single core)."""
    out = {}
    rng = np.random.default_rng(0)
    cfg = SimConfig()
    for n in n_list:
        est = [[Estimator("CAPS (evidential)", cfg) for _ in PPE] for _ in range(n)]
        pol = [SupervisoryPolicy(cfg) for _ in range(n)]
        t0 = time.perf_counter()
        for _ in range(steps):
            for i in range(n):
                r = u = 0.0
                for k, item in enumerate(PPE):
                    lab, conf = vision_obs(rng, 2, True, cfg)
                    p, uu = est[i][k].update(lab, conf, wearable_obs(rng, 2, True, item, cfg))
                    r = max(r, p[0]); u = max(u, uu)
                pol[i].step(r, u)
        dt = (time.perf_counter() - t0) / steps
        out[n] = dt * 1000.0
        print(f"runtime N={n}: {dt * 1000:.2f} ms per step", flush=True)
    return out


def main(remedy_only=False):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=1800)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {}
    with Pool() as pool:
        for name, grid, methods in (("lam", (0.6, 0.75, 0.85, 0.95), ("CAPS (evidential)",)),
                                    ("u_verify", (0.4, 0.6, 0.8, 0.95), ("CAPS (evidential)",)),
                                    ("vis_acc", (0.75, 0.85, 0.9, 0.95), ("Bayes-fusion", "CAPS (evidential)"))):
            for v in grid:
                for m in methods:
                    r = batch(pool, m, True, args.seeds, horizon=args.horizon, **{name: v})
                    res[f"{name}|{v}|{m}"] = {k: x for k, x in r.items()}
                    print(name, v, m, {k: round(x[0], 2) for k, x in r.items()}, flush=True)
        # remedy for weak detectors: shorter memory (lower lambda) limits reinforcement of repeated errors
        for va in (0.75, 0.85):
            for lam in (0.6, 0.7):
                r = batch(pool, "CAPS (evidential)", True, args.seeds, horizon=args.horizon, vis_acc=va, lam=lam)
                res[f"remedy|{va}|{lam}"] = {k: x for k, x in r.items()}
                print("remedy", va, lam, {k: round(x[0], 2) for k, x in r.items()}, flush=True)
    with open(os.path.join(args.out, "params.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(args.out, "runtime.json"), "w") as f:
        json.dump(runtime_benchmark(), f, indent=2)


if __name__ == "__main__":
    main()
