# How much risk reduction can repeated inspections claim?

Programs and data for **How much risk reduction can repeated inspections claim? A limit set by the detection trial** (K.C. Nwokebirinwa and D. Peschka). Draft manuscript.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/detection-trial-limit/blob/main/notebooks/colab_runner.ipynb)

A trial in which all n cracks are found justifies, at 95% confidence, a risk reduction of at most about n/3, whatever the inspection interval. The numbers come from exact formulas, published examples and measured NASA crack records.

## Contents
- `manuscript/`: LaTeX source, figures and PDF.
- `data/`: crack records of Rummel et al. (1975 and 1974) and of a second laboratory (Anderson et al. 1973).
- `make_paper.py`: all numbers (`paper_numbers.json`) and figures.
- `second_experiment.py`: the 1974 cracks and the later inspection (`second_experiment.json`).
- `check_paper.py`: recounts the records and compares the manuscript with the results.

## Run
```bash
pip install -r requirements.txt
python make_paper.py
python second_experiment.py
python check_paper.py
```

## Earlier paper
This repository held a different paper until 22 December 2026, on rolling annual risk limits for hydrogen pipelines. It is kept on the branch `archive-old-version`.
