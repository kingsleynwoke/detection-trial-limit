# Minimum inspection counts under rolling annual risk limits for hydrogen pipelines

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/hydrogen-inspection-windows/blob/main/notebooks/colab_runner.ipynb)

Computational companion to **Minimum inspection counts under rolling annual risk limits for hydrogen pipelines** (K.C. Nwokebirinwa & D. Peschka).

## Run in Google Colab

Click the **Open in Colab** badge above to launch [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) (automatically compiles `growth.cpp` on Linux Colab with exact NumPy fallback, runs all 20 unit tests and article checks).

## Structure

- `manuscript/` — LaTeX source (`Paper_3.tex`), vector figures (`figures/`), and Overleaf submission bundle (`Paper_3_Overleaf_Submission.zip`).
- `model.py` & `growth.cpp` — Two-axis X65 fatigue crack growth and BS 7910 FAD engine (auto-compiles `growth.cpp` with `g++` when available, with an exact vectorized NumPy fallback for Windows/compiler-free environments).
- `decisions.py`, `schedule.py`, `minimax.py`, `audit.py`, `followup.py`, `lifetime.py` — Fixed vs. rolling annual windows, Proposition 1 greedy witness certificates, minimax bisection, betting-martingale intersection–union certification, and 6M-path paired lifetime comparisons.
- `pareto_and_freq.py` — Joint rolling-annual vs. 40-year cumulative Pareto optimization (validated on 1,048,576 fresh Sobol paths, seeds 125100–125115, with dependence tolerance $\rho_*$ and 30/90-day delays) and dual-anchored phase-field Damköhler ramp-frequency bridge to Nwokebirinwa & Peschka (2026) (`kingsleynwoke/h2-phasefield-paris`).
- `r2_checks.py` — Independent 2,000,000-path i.i.d. betting-martingale certification for Pareto 10/12/14, conditional annual hazard & open-population flaw arrival sensitivity, and embrittled-weld FAD + residual stress & $\Delta K_{\rm th}$ checks.
- `notebooks/colab_runner.ipynb` — Paper-6-style Google Colab runner with Google Drive output saving and inline 600 DPI figure previews.
- `results/` — All CSV outputs verified by `check_article.py`.
- `test_schedule.py`, `test_decisions.py`, `test_audit.py`, `test_lifetime.py` — 20 automated unit tests covering exhaustive certificate enumeration, boundary ties, adaptive ODE integration, betting-martingale bounds, and paired lifetime differences.

## Quick Verification

```bash
python -m unittest test_schedule.py test_decisions.py test_audit.py test_lifetime.py -v
python check_article.py
python pareto_and_freq.py --plot-only
```

## Full Reproduction of Joint Pareto & Frequency Bridge

```bash
python pareto_and_freq.py
```
