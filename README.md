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
python trace_example.py figs                                         # illustrative single-worker trace
```

| File | Content |
|---|---|
| `caps_sim.py` | Site context, evidential operators, sensor models, estimators (CV-only, Wearable-only, Rule-OR, Bayes-fusion, CAPS), policies, simulation loop |
| `make_figures.py` | Figures and main table |
| `trace_example.py` | Scripted illustrative trace |
| `results/` | JSON results used in the paper |

All randomness is seeded (seed = 0..N-1). Default parameters are in `SimConfig` and Table 4 of the paper. No human-subject data are used.

## License
MIT
