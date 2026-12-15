# CAPS-AmI

Reproducible simulation code for the paper:

**Context-Aware Protective-State Framework: Evidential Vision–Wearable Fusion for Closed-Loop PPE Compliance in Ambient Intelligence**

A. Dzikri, R. F. Rachmadi, D. E. Kurniawan, M. Hariadi (submitted to *Journal of Automation and Intelligence*).

CAPS-AmI formulates PPE compliance in ambient-intelligence environments as context-conditioned protective-state estimation (Dempster–Shafer evidential fusion of camera and wearable evidence) plus supervisory regulation (hysteresis/dwell-time intervention policy with uncertainty-triggered re-observation).

## Requirements
Python >= 3.9

```bash
pip install -r requirements.txt
```

## Reproduce the results
```bash
python caps_sim.py --seeds 20 --horizon 1800 --out results --sweep   # main comparison, ablation, sensitivity, Pareto (~30 min on 4 cores)
python make_figures.py results figs                                  # Elsevier-compliant PNG figures (1000 dpi) + LaTeX table
python extra_sweeps.py --seeds 10 --out results                     # parameter study (lambda, u*, detector accuracy) + runtime benchmark
python stats_tests.py --seeds 20 --out results                       # paired permutation tests + bootstrap CIs
python trace_example.py figs                                         # illustrative single-worker trace
```

| File | Content |
|---|---|
| `caps_sim.py` | Site context, evidential operators, sensor models, estimators (CV-only, Wearable-only, Rule-OR, Bayes-fusion, CAPS), policies, simulation loop |
| `make_figures.py` | Figures and main table |
| `extra_sweeps.py` | Parameter study and runtime benchmark |
| `stats_tests.py` | Paired statistical tests over common seeds |
| `trace_example.py` | Scripted illustrative trace |
| `results/` | JSON results used in the paper |

All randomness is seeded (seed = 0..N-1). Default parameters are in `SimConfig` and the simulation-parameter table of the paper. Figures are exported as Elsevier-compliant PNG (1000 dpi, 90/190 mm wide, Arial/Helvetica >= 7 pt). No human-subject data are used.

## License
MIT
