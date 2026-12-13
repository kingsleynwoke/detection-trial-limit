# Hydrogen pipeline inspection windows

Companion calculation for *Minimum inspection counts under rolling annual risk limits for hydrogen pipelines*, Kingsley Chimezie Nwokebirinwa and Dirk Peschka. This is a simulation study of a model limit per initial flaw. It cannot determine inspection dates for a real asset.

## Check the article from existing results

Run the following command in this directory with Python 3.12. It uses only the standard library, checks the main decisions, the repeated-sample counts, integration errors and archive comparisons, and regenerates results/article_summary.csv. Keep assertions enabled.

~~~sh
python check_article.py
~~~

## Rebuild from simulated inputs

Tested on Linux x86-64 with CPython 3.12.16 and GCC 14.2.0. Use a Linux environment with a C++17 compiler and OpenMP support. Windows users can use WSL with the Linux toolchain. Allow tens of minutes depending on processor speed, 8 GB of available memory and at least 9 GB of free disk space per run. The script preserves earlier nonempty caches as cache-before-* and replaces the results and figure files.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OMP_NUM_THREADS=6 bash reproduce.sh
~~~

On a configured system the 20 unit tests alone can be run with the following command.

~~~sh
python -m unittest -v test_decisions test_schedule test_audit test_lifetime
~~~

The C++ library builds locally in cache on the first import of model.py. No simulation input is downloaded. The rolling-window calculation uses extended precision. Use a platform with at least 62 fraction bits in NumPy longdouble, such as the tested Linux x86-64 system. Recompilation on other platforms can change the last digits, figure metadata or rare event assignments near bin edges.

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
| How are the eight plots made? | figures.py, new_figures.py and audit_figures.py | figures/*.pdf |

All CSV files are in results. Table 1 specifies the distributions in model.py. Table 2 uses nominal rows of pooled.csv. Table 3 gives the first five rows of article_summary.csv. Table 8 uses the independent EMAT rows of decisions.csv at period 2. Figure 1 illustrates the window convention. Figure 2 evaluates the equations. Figure 3 uses pooled and pooled_annual. Figure 6 uses windows and surface. The new tables and figures are described below.

## Reading the data

- Raw probabilities are per initial flaw. Multiply by 1,000 for the article tables except where article_summary.csv gives an explicit unit. Time is in years. Period -1 denotes baseline alone and 0 denotes no inspection. Year j covers [j-1,j). The horizon excludes exactly 40 years. A tie goes to the event.
- The first sample has 300,000 paths with seed 61. The air sample is shifted and requires likelihood weights. The mean_40 field of paths.csv is an unweighted raw diagnostic and must not be used for the air probability. Use the period 0 row in decisions.csv.
- In paths.csv the reference is the archived air or hydrogen array for air, legacy and main. Other rows compare with the current main case. The unmodified legacy array is only a comparison input. The principal hydrogen calculation enforces the air floor.
- Scenario labels a1 and a3 change median initial depth, xcs02 and xcs05 change logarithmic rate scatter, nopress omits the fugacity reduction and fine doubles the steps. Outside, stress and plate isolate changes in diameter, hoop stress and intensity correction. The nominal response uses 1.2816 for each normal score. Joint90 uses the normal quantile of the square root of 0.90.
- The first 16 Sobol scrambles estimate the baseline bounds. The second 16 use paired responses. In paired.csv year2 and pre_year3 use analytical conditioning on the growth multiplier. Year3 is the sampled whole third year including any inspections in that year. The pooled maximum is calculated after combining the paths, so averaging individual maxima will give a different value.
- The reference model applies the 80% wall cutoff. No pressure history, detection calibration or time of failure from an operating line is supplied.

## Provenance

The original archive is 3_paper2_inspection_intervals.zip, SHA-256 3eb50a34f678dfe179d500738daa78d1b39b190befc6dcb3dc535187c10790c2. The internal numbering predates the current paper sequence. The inputs directory retains numerical checks from the original D6 deliverable. The d6_partial_dependence file is retained for provenance only. All simulated paths are regenerated from the distributions and seeds. The external seam sizing data have separate provenance below. The earlier array of hydrogen lifetimes used a different growth convention, documented in Appendix B.

This separate local project has no remote. The original source materials remain with their authors. No public redistribution licence has been selected.

## Variable inspection schedules and validation

The design and comparison stages use three numerical experiments. Each includes the mandatory baseline in the schedule but excludes it from return counts.

1. schedule.py uses the original 300,000 paths for the design and 16 new Sobol scrambles of 65,536 paths for the first check. The original periodic comparisons used different seeds. Files design.csv, certificates.csv, schedule_replications.csv and schedule_test.csv give the design and fixed-date evaluations. Files redesign.csv and redesign_certificates.csv result from optimising anew on the pooled check sample.
2. minimax.py searches for the best worst-year probability with seven returns on the design sample. The final row of minimax_search.csv is a lower-bound test with eight returns. Use the last row with bound equal to 7 for the selected dates. Table 4 uses certificates.csv for cap100 and minimax_lower.csv for the minimax witnesses. Times in those files are the first and last included event times, both included. Only the mass in a window of width strictly less than one is used as a witness. The last mass equals the achieved peak. Run python certificate_check.py after the cache is built to check the masses directly from dimensions. It scans by right endpoints independently of the search.
3. Table 5 and Figure 4 use confirmation.csv and confirmation_runs.csv. These four schedules were evaluated on 16 further Sobol scrambles of 262,144 paths. Period2, cap100, best7 and cap80 correspond respectively to periodic, latest, minimax and eight returns. The column over counts smaller replicates that exceed the illustrative target. Never average sample maxima to reproduce the peak of the pooled sample. Delays affect every visit including baseline.

The deterministic certificates for count and peak in these three experiments are conditional on the empirical paths, the finite date grid and the assumptions in Proposition 1. The algorithm only certifies a count when the lower bound is attained by a separately verified schedule. An unsuccessful upper check does not imply a globally infeasible problem. test_schedule.py enumerates 128 schedules in each of 64 small examples. Keep the 40-year horizon, quarter-year grid and reference parameters intact when reproducing the article. The application-specific tests intentionally check those inputs.

## Testing the count on independent samples

Table 6 and Figure 5 distinguish the original seven-return design (best7) from the revised seven dates (NEW in followup.py). Keep AUDIT_PLAN.md and FOLLOWUP.md with this code. These are internal records of the decision rules. Neither was registered externally.

1. independent.py generates 6,400,000 draws with seed 83071564. audit.py writes audit_families.csv, audit_witnesses.csv, audit_windows.csv, dependence_curves.csv and dependence_limits.csv. In family A, 35 enlarged windows gave insufficient evidence. This does not imply 35 violations of the risk target. The eight-return dependence test and the other original claims are separate families.
2. refine.py evaluates 70 candidates on that same sample. Treat refinement.csv as exploratory. The chosen return times in years are 1.75, 5.25, 9.25, 14, 19.5, 25.75 and 32.5.
3. followup.py uses 6,000,000 fresh draws with seed 51092387. Results in followup.csv, followup_lower.csv and followup_cover.csv test the chosen schedule and exclude fewer visits under the stated assumptions. The seven lower tests and 39,001 upper tests must all pass for the single follow-up claim. The combined bound on the chance of any false joint conclusion is 0.06 for the original families and follow-up together. It covers simulation sampling error only.
4. verify_audit.py computes the decisive log products directly from crack dimensions. It checks the weakest component in each original family, the weakest follow-up upper test and all seven lower tests. The new dates support the minimum count under the numerical law. Only the original empirical search establishes a minimum peak on its design sample.

## External growth comparison

Figure 7 uses growth_check.py and scale_check.py, which produce growth_trace.csv and rate_sensitivity.csv. The latter varies a common growth factor on the design sample. The graphical comparison uses inputs/x65_trace.csv derived from slide 24 of the [2017 DOE presentation](https://www.hydrogen.energy.gov/docs/hydrogenprogramlibraries/pdfs/review17/pd025_ronevich_2017_o.pdf). The source is a plotted trace at 21 MPa. Values from adjacent strips do not represent independent experimental observations. The analysis uses the supplied trace and requires no network access.

To check extraction separately, obtain the source PDF, install PyMuPDF 1.26.6 in the environment and run the commands below. The extraction script checks the source hash before interpreting the pixels.

~~~sh
python extract_trace.py pd025_ronevich_2017_o.pdf trace-check.csv
cmp inputs/x65_trace.csv trace-check.csv
~~~

## External EMAT measurements

The derived data in inputs/emat.csv come from Jennifer M. O'Brian, Battelle Memorial Institute, August 2017, US DOT PHMSA contract DTPH56-11-T-000003, [Phase II Task 2 report](https://primis.phmsa.dot.gov/rd/FileGet/11628/Ph2Task2_FINAL.pdf). SHA-256 of the consulted PDF is 627d617d7d2b0f66fa435ca1d11a394532ce66b78d71fd90dea4893ebed90722.

The source is Table 5 on report page 20, PDF page 29, and Appendix A, Table 1 for nominal and measured thickness. Appendix A was prepared by P. Tomar and B. Nestleroth. The primary table gives averages of the two slowest pulls. The data are manually transcribed and aggregated by anomaly ID. For IDs with multiple components the reference is the largest reported fracture depth associated with that identifier. CW denotes cold weld and HC hook crack. Features 3, 4, 7, 16 and 18 belong to the long lamination. Features 11 and 12 lack a numerical reference and 13 and 14 are stringers. Missing values for N on IDs 5, 6 and 9 are excluded from sizing. They do not signify zero depth. The retrospective reassessment in Table 6 was excluded. The correspondence between nominal and measured thickness follows the source footnote. Keep the reported thickness in inches before taking the ratio.

field_check.py generates emat_pairs.csv, emat_thresholds.csv and bias.csv. Rounding checks vary the integer depths by half a point and measured thickness by half its last reported unit. Nominal thickness is fixed. The X52 group consists only of joint 16-38. The single sensitivity subset drops IDs 5, 6, 10 and 19. Figure 8 uses the original numerical calls and a separate hypothetical bias study. Neither the signed errors nor the flag counts are used to fit the X65 inspection surface. They do not validate inspection timing.

All eight figures are PDFs. new_figures.py generates Figures 4 and 8. The test suite checks the selection counts, the rounded threshold sensitivity and the inspection-date tie rule. The computational reconstruction and manuscript revision were assisted by ChatGPT. See the article declarations for the history of the original study.

## Paired 40-year probabilities

Table 7 uses results/lifetime.csv. After followup.py, run python lifetime.py. It replays the same six million paths using the union of inspection dates and checks exact agreement of the retained event times and every common dimension against the follow-up cache. No additional independent paths are claimed. This is a descriptive reanalysis after the original test. It leaves the original and revised test protocols unchanged.

The four decade columns cover consecutive half-open intervals starting at 0, 10, 20 and 30 years and ending at 10, 20, 30 and 40. They all use the initial cohort as denominator. The 40-year probability is their sum. Excess is the average within-path difference relative to two-year inspection. The associated standard error includes zero differences for paths outside the horizon. Ratio uncertainty uses the delta method with the paired covariance. These standard errors quantify simulation error only.

Table 5 studies earlier dates with a separate scrambled sample. Do not mix the original minimax result in that table with the revised dates in Table 7.
