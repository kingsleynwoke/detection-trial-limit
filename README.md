# Hydrogen pipeline inspection windows

Companion calculation for *How annual risk windows change inspection intervals for hydrogen pipelines*, Kingsley Chimezie Nwokebirinwa and Dirk Peschka. This is a simulation study of a model limit per initial flaw. It cannot determine inspection dates for a real asset.

## Check the article from existing results

Run the following command in this directory with Python 3.12. It uses only the standard library, checks the main decisions, the repeated-sample counts, integration errors and archive comparisons, and regenerates results/article_summary.csv. Keep assertions enabled.

~~~sh
python check_article.py
~~~

## Rebuild from simulated inputs

Tested on Linux x86-64 with CPython 3.12.16 and GCC 14.2.0. Use a Linux environment with a C++17 compiler and OpenMP support. Windows users can use WSL with the Linux toolchain. Allow several minutes and at least 4 GB of free disk space per run. The script preserves earlier nonempty caches as cache-before-* and replaces the results and figure files.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OMP_NUM_THREADS=6 bash reproduce.sh
~~~

On a configured system the 10 unit tests alone can be run with the following command.

~~~sh
python -m unittest -v test_decisions
~~~

The C++ library builds locally in cache on the first import of model.py. No simulation input is downloaded. The output files in results and figures were reproduced in a clean working directory. Recompilation on other platforms can change the last digits, figure metadata or rare event assignments near bin edges.

## Trace a result

| Question | Code | Output |
|---|---|---|
| How are lifetimes computed? | model.py and growth.cpp | cache/*.npz, generated locally |
| How do different schedules perform? | decisions.py | decisions.csv, annual.csv |
| Which first returns can be excluded? | precision.py | prefix.csv, scrambles.csv |
| What changes when the response is reinterpreted? | paired.py | paired.csv, critical.csv, pooled.csv, pooled_annual.csv |
| How do sizing and detection affect the result? | supplemental.py | sizing.csv, windows.csv, surface.csv, repair_check.csv |
| Do two solvers agree? | ode_check.py | ode.csv |
| Does the calculation reproduce earlier results? | verify.py | archive_comparison.csv, paths.csv |
| Are the main article values consistent? | check_article.py | article_summary.csv |
| How are the four plots made? | figures.py | figures/*.pdf |

All CSV files are in results. Table 1 specifies the distributions in model.py. Table 2 uses nominal rows of pooled.csv. Table 3 gives the first five rows of article_summary.csv. Table 4 uses the independent EMAT rows of decisions.csv at period 2. Figure 1 illustrates the window convention. Figure 2 evaluates the equations. Figure 3 uses pooled and pooled_annual. Figure 4 uses windows and surface.

## Reading the data

- Raw probabilities are per initial flaw. Multiply by 1,000 for the article tables except where article_summary.csv gives an explicit unit. Time is in years. Period -1 denotes baseline alone and 0 denotes no inspection. Year j covers [j-1,j). The horizon excludes exactly 40 years. A tie goes to the event.
- The first sample has 300,000 paths with seed 61. The air sample is shifted and requires likelihood weights. The mean_40 field of paths.csv is an unweighted raw diagnostic and must not be used for the air probability. Use the period 0 row in decisions.csv.
- In paths.csv the reference is the archived air or hydrogen array for air, legacy and main. Other rows compare with the current main case. The unmodified legacy array is only a comparison input. The principal hydrogen calculation enforces the air floor.
- Scenario labels a1 and a3 change median initial depth, xcs02 and xcs05 change logarithmic rate scatter, nopress omits the fugacity reduction and fine doubles the steps. Outside, stress and plate isolate changes in diameter, hoop stress and intensity correction. The nominal response uses 1.2816 for each normal score. Joint90 uses the normal quantile of the square root of 0.90.
- The first 16 Sobol scrambles estimate the baseline bounds. The second 16 use paired responses. In paired.csv year2 and pre_year3 use analytical conditioning on the growth multiplier. Year3 is the sampled whole third year including any inspections in that year. The pooled maximum is calculated after combining the paths, so averaging individual maxima will give a different value.
- The reference model applies the 80% wall cutoff. No pressure history, detection calibration or time of failure from an operating line is supplied.

## Provenance

The original archive is 3_paper2_inspection_intervals.zip, SHA-256 3eb50a34f678dfe179d500738daa78d1b39b190befc6dcb3dc535187c10790c2. The internal numbering predates the current paper sequence. The inputs directory retains numerical checks from the original D6 deliverable. The d6_partial_dependence file is retained for provenance only. All primary estimates are regenerated from the distributions and seeds. The earlier array of hydrogen lifetimes used a different growth convention, documented in Appendix B.

This separate local project has no remote. The original source materials remain with their authors. No public redistribution licence has been selected.
