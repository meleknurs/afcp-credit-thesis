# AFCP Credit Thesis

> **Status:** Work in progress (MSc thesis, 2026)

This repository contains the code, result files and documentation for the
MSc thesis

**Fairness-Aware Conformal Prediction in Credit Scoring:
Comparing Coverage Equalization Methods Across Demographic Groups Under
Controlled Label Bias**

Meleknur Özgü — Lucerne University of Applied Sciences and Arts (HSLU),
MSc in Applied Information and Data Science, 2026

**Start here:** the thesis reports the results of the main experiments in
Chapter 6, lists every tracked run in Appendix C and refers to this repository
in Appendix D. To regenerate the reported tables and figures, follow
[Reproducing the thesis results](#reproducing-the-thesis-results) below.

The documents in `docs/` are working notes written during the project and last
updated in October 2026. They record the pilot study and the intermediate
analyses in the order in which they were run; they do not summarise the final
thesis. Files that are not needed to reproduce the thesis are listed under
[Pilot study and intermediate analyses](#pilot-study-and-intermediate-analyses).

---

## Research questions and hypotheses

The thesis examines coverage disparities across demographic groups in credit
scoring and evaluates equalized-coverage methods on unmodified data and under
controlled group-dependent label changes. The label changes are injected in a
controlled way: recorded outcome labels of one
demographic group are flipped with a chosen probability (the dose ε), either
in the training set only or in the training and calibration sets; test labels
are never modified.

- **RQ1.** How close is marginal conformal prediction to the nominal level
  within each demographic group on unmodified credit-scoring data?
- **RQ2.** Which equalized-coverage methods — partial equalized coverage,
  exhaustive equalized coverage or AFCP — reduce the target group's coverage
  shortfall relative to marginal conformal prediction, and how does this
  depend on corrupted labels in the calibration set and on the calibration
  regime?
- **RQ3.** When coverage improves for the target group, how does the average
  set size change? How does the average set size vary across methods,
  calibration regimes and nonconformity scores?
- **RQ4.** How do reported coverage gaps change under alternative demographic
  group definitions?
- **RQ5a.** How do the direction, dose and scope of the bias injection affect
  coverage and average set size?
- **RQ5b.** How often does AFCP select the attribute targeted by the injection
  across doses, sample sizes, significance levels and candidate sets? What
  changes when the two-attribute extension is used?

Hypotheses tested in Chapter 6:

- **H1.** Marginal CP produces meaningful coverage disparities across groups,
  particularly for small minority groups.
- **H2.** AFCP outperforms exhaustive equalized coverage on large data sets,
  where there is enough statistical power to detect a disparity, but fails to
  select any attribute on small data sets.
- **H3.** Equalized-coverage methods improve coverage for disadvantaged groups
  at the cost of larger prediction sets for those groups.
- **H4.** Equalized-coverage methods reduce the target group's coverage
  shortfall more when the corrupted labels are confined to the training set
  than when they also enter the calibration set.

---

## Base method

The thesis builds on Adaptively Fair Conformal Prediction (AFCP):

Zhou, Y., & Sesia, M. (2024). *Conformal Classification with Equalized
Coverage for Adaptively Selected Groups.* Advances in Neural Information
Processing Systems (NeurIPS).
Paper: https://arxiv.org/abs/2405.15106 ·
Code: https://github.com/FionaZ3696/Adaptively-Fair-Conformal-Prediction

The original implementation is included unchanged in `AFCP/`. All
thesis-specific code is kept outside that directory, so that the original
work and the contributions of this thesis remain clearly separated. The
two-attribute extension of AFCP (Appendix A2 of the paper) is implemented as
a subclass in `thesis_experiments/v2/afcp_a2.py` without modifying the
original selection logic.

---

## Repository structure

```
afcp-credit-thesis/
├── AFCP/                          # Original Zhou & Sesia implementation (unchanged)
├── thesis_experiments/
│   ├── v2/                        # Main experiments reported in the thesis
│   │   ├── data.py                #   loading, preprocessing and group definitions (three data sets)
│   │   ├── models.py              #   neural network with early stopping; logistic regression
│   │   ├── meter.py               #   bias injection (direction, dose, scope) and a fast disparity meter
│   │   │                          #   used for screening configurations
│   │   ├── run_afcp.py            #   one full run: split, training, calibration, evaluation of
│   │   │                          #   Marginal, Partial, Exhaustive, AFCP (and Adaptive1); one result file per run
│   │   ├── afcp_a2.py             #   two-attribute extension of AFCP (subclass of the original)
│   │   ├── aggregate.py           #   builds the tables of Chapter 6 and Appendix A from the result files
│   │   ├── check_thesis_tables.py #   checks the numbers in the thesis tables against the aggregated CSVs
│   │   ├── figures/make_thesis_figures.py   # the data figures of the thesis
│   │   ├── make_cell_tables.py    #   group and label counts (Table 4.2, Table B.1)
│   │   ├── eda_taiwan.py          #   earlier exploratory analysis (not needed for the thesis)
│   │   └── analysis/              #   intermediate analyses (not needed for the thesis)
│   ├── mc_*.py, eda_*.py,         # Pilot study (July 2026) scripts
│   │   combine_*.py, bias_meter.py
│   └── results/
│       ├── v2/afcp/<dataset>/     # Result files of the v2 runs (one per run; file name encodes the configuration)
│       ├── v2/tables/             # Aggregated tables (CSV) behind the thesis tables and figures
│       ├── v2/cell_counts_*.csv   # Group and label counts (Table 4.2, Table B.1)
│       ├── v2/*.csv, v2/screening/  # Intermediate summaries and screening runs (not needed for the thesis)
│       ├── south_german_credit/   # Pilot study results
│       └── give_me_credit/        # Pilot study results
├── archive/phase0_early_trials/   # Earliest trials (March–July 2026), kept for transparency
├── docs/                          # Working notes (October 2026); figures/thesis/ holds the thesis figures
├── tools/                         # Helper scripts for running batches (not part of the analysis)
├── data/                          # Data sets (see below)
├── .github/workflows/             # GitHub Actions workflow used for the large v2 run grids
└── requirements.txt
```

---

## Working notes

These documents were written during the project and were last updated in
October 2026. These notes describe earlier stages of the project and may use
superseded research questions, settings or table numbers. Refer to the thesis
for the final design and reported findings.

| Document | Content |
|---|---|
| [`docs/RESEARCH_SUMMARY.md`](docs/RESEARCH_SUMMARY.md) | Chronological record of the experiments, from the pilot study to the intermediate v2 analyses |
| [`docs/V2_DESIGN.md`](docs/V2_DESIGN.md) | Experimental design of v2: data sets, classifiers, conformal setup, bias injection, metrics |
| [`docs/CREDIT_TAIWAN.md`](docs/CREDIT_TAIWAN.md) | Taiwan credit-card data: EDA, preprocessing and v2 experiments (main data set) |
| [`docs/CREDIT_GMSC.md`](docs/CREDIT_GMSC.md) | Give Me Some Credit: EDA, preprocessing, pilot and v2 experiments |
| [`docs/CREDIT_SOUTH_GERMAN.md`](docs/CREDIT_SOUTH_GERMAN.md) | South German Credit: EDA, preprocessing, pilot and v2 experiments |
| [`docs/SETUP_LOG.md`](docs/SETUP_LOG.md) | Replication of the original AFCP implementation before any thesis-specific changes |

Tracked files include the results supporting the thesis tables and selected
pilot and intermediate analyses documented below; the comments in `.gitignore`
document which files are kept.

---

## Data sets

| Data set | Source | Licence | In repository |
|---|---|---|---|
| Default of Credit Card Clients (Taiwan) | Yeh & Lien (2009), [UCI ML Repository id 350](https://doi.org/10.24432/C55S3H) | CC BY 4.0 | Yes: `data/default_credit_card_clients.csv` (converted from the UCI `.xls`; checksum in `.sha256`) |
| South German Credit | Grömping (2019), [UCI ML Repository id 522](https://archive.ics.uci.edu/dataset/522) | CC BY 4.0 | No: download `SouthGermanCredit.asc` and place it in `data/` |
| Give Me Some Credit | [Kaggle competition](https://www.kaggle.com/c/GiveMeSomeCredit) | Kaggle competition rules | No: download `cs-training.csv` and place it in `data/` |

Preprocessing is performed inside each run, so no derived data files are
needed.

---

## Installation

Tested with Python 3.11.

```bash
pip install -r requirements.txt
```

---

## Running the experiments

One v2 run (one data set × classifier × seed × bias configuration × regime):

```bash
python thesis_experiments/v2/run_afcp.py <dataset> <model> <seed> <config> <conditional> [key=value ...]
#   dataset      taiwan | gmsc | sgc
#   model        nn | lr
#   config       <bias_type>:<group_col>:<level>:<eps>:<scope>
#                e.g. none:sex_female:1:0:train          (unmodified labels)
#                     labelneg:sex_female:1:0.7:traincal  (hidden defaults, ε = 0.7, training and calibration)
#   conditional  True | False   (label-conditional vs marginal calibration regime)
#   options      n_train n_calib n_test ttest_delta sig_level adaptive1 score(aps|thr) afcp(main|a2)
```

Example — the reference bias case of the thesis (Taiwan, neural network,
seed 2023):

```bash
python thesis_experiments/v2/run_afcp.py taiwan nn 2023 labelneg:sex_female:1:0.7:traincal False n_test=500
```

The main runs use 6,000 training, 6,000 calibration and 500 test observations
on Taiwan and GMSC and 350/350/300 on SGC; `n_test=500` is passed explicitly
because the script's default test size differs.

Each run writes one result file to `thesis_experiments/results/v2/afcp/<dataset>/`;
the file name encodes the full configuration. Large grids were run with the
GitHub Actions workflow in `.github/workflows/afcp_runs.yml`. Seeds 2023–2032
(2023–2122 for the 100-seed sample-size analysis) fix the data split, the
model initialisation and the randomisation of the APS score. Neural-network
training is not bit-identical across machines, so reruns may differ slightly
from the tracked results. The tracked result files provide the reference
values reported in the thesis.

Replication of the original AFCP experiments (no thesis-specific changes):

```bash
cd AFCP/experiments
python mc_sim.py 1000 0.0001 500 2023 0 0.1 0.9 True 0.2   # synthetic data
python mc_real.py 1000 0.0001 500 2023 0 True              # Nursery data
```

The expected outputs are documented in `docs/SETUP_LOG.md`.

---

## Reproducing the thesis results

### Tables

The numerical results reported in Tables 6.1–6.4 and A.1–A.12 are derived
from aggregated result files. Tables 6.5 and 6.6 summarise the findings and
hypothesis assessments.

```bash
# 1. aggregate the result files into thesis_experiments/results/v2/tables/*.csv
#    (also runs the consistency checks C1–C5 listed in the script's docstring)
python thesis_experiments/v2/aggregate.py

# 2. check the numbers printed in the thesis against those CSVs
python thesis_experiments/v2/check_thesis_tables.py path/to/thesis.docx
```

The checker tests numerical value membership at the reported precision in the
corresponding source CSVs and checks caption seed counts. It does not establish
row-by-row correspondence or validate the analyses or their interpretation.

The CSV file names follow an earlier table numbering. They correspond to the
tables of the thesis as follows:

| CSV in `results/v2/tables/` | Thesis tables | Thesis figures |
|---|---|---|
| `table_6_1_baseline.csv` | 6.1, 6.2, A.1 | |
| `table_6_2_hidden_dose.csv` | 6.2, 6.3, A.2 | 6.2, A.1, A.3 |
| `table_6_3_stigma_dose.csv` | A.3 | 6.2, A.1 |
| `table_6_4_scope.csv` | 6.3, 6.4, A.4 | |
| `table_6_5_intersection.csv` | A.5 | |
| `table_6_6_regime.csv` | 6.3, A.6 | 6.4, A.3 |
| `table_6_7_siglevel.csv` | A.7 | |
| `table_6_7_samplesize.csv` | A.8 | 6.3, A.2 |
| `table_6_9_classifier.csv` | A.9 | |
| `table_6_10_score.csv` | 6.3, A.10 | |
| `table_6_8_a2.csv` | A.11 | |
| `table_6_11_groupdef.csv` | A.12 | |

Table mappings follow the aggregation definitions; figure mappings follow the
input files used by the plotting script.

The group sizes and expected calibration defaults of Table 4.2 and the counts
of Table B.1 are based on `thesis_experiments/results/v2/cell_counts_*.csv`,
written by `python thesis_experiments/v2/make_cell_tables.py`.

### Figures

The data figures of the thesis (Figures 4.1–4.3, 6.2–6.4, A.1–A.3 and
E.1–E.3) are drawn by one script from the data files in `data/` and the
aggregated tables above:

```bash
python thesis_experiments/v2/figures/make_thesis_figures.py        # writes docs/figures/thesis/fig_*.png
python thesis_experiments/v2/figures/make_thesis_figures.py --only 6.2,A.3
```

Figures 5.1 and 6.1 are diagrams and are not generated from data. Both are in
`docs/figures/thesis/` as `fig_5_1.png` and `fig_6_1.png`; the editable source
of Figure 5.1 is `fig_5_1.svg`.

---

## Pilot study and intermediate analyses

The following files are not needed to reproduce the tables and figures of the
thesis. They are kept as a record of how the work developed.

- **Pilot study (July 2026):** the scripts `thesis_experiments/mc_*.py`,
  `eda_*.py`, `combine_*.py` and `bias_meter.py`, with their results in
  `thesis_experiments/results/south_german_credit/` and
  `thesis_experiments/results/give_me_credit/`. Earlier trials are in
  `archive/phase0_early_trials/`.
- **Intermediate v2 analyses:** the scripts in `thesis_experiments/v2/analysis/`
  and `thesis_experiments/v2/eda_taiwan.py`, and the summary files directly in
  `thesis_experiments/results/v2/` (`*_summary*.csv`, `meter_baseline*.csv`,
  `eda_taiwan_tables.md`). The results of the GMSC sample-size sweep listed in
  Table 5.2 are summarised in `gmsc_sweep_summary.csv`, written by
  `analysis/sweep_tables.py`.
- **Screening runs:** `thesis_experiments/results/v2/screening/`, written with
  the disparity meter in `thesis_experiments/v2/meter.py` while the bias
  configurations were chosen.
- **Figures of the working notes:** the PNG files directly in `docs/figures/`.

---

## References

- Grömping, U. (2019). *South German Credit Data: Correcting a Widely Used
  Data Set.* Reports in Mathematics, Physics and Chemistry 4/2019, Beuth
  University of Applied Sciences Berlin.
- Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques
  for the predictive accuracy of probability of default of credit card
  clients. *Expert Systems with Applications*, 36(2), 2473–2480.
- Zhou, Y., & Sesia, M. (2024). Conformal classification with equalized
  coverage for adaptively selected groups. *NeurIPS 2024*.
