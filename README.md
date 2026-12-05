# DSC 291 Final Project

Tanvi Jambhale, Xuanming Jia, Jessica Fowler.

We combine two papers:

- Kulesza et al. (2015), *Principles of Explanatory Debugging*
- Ustun, Spangher & Liu (2019), *Actionable Recourse in Linear Classification*

Two-class Naive Bayes is a linear classifier, so the recourse tools apply to it. We test three hypotheses on German credit and GiveMeSomeCredit, with logistic regression and Naive Bayes.

| Hypothesis | Question | Script | Output |
|---|---|---|---|
| H-A1 | Do the top-k features of an explanation overlap with a person's minimum-cost flipset? | `experiments/h_a1.py` | `results/h_a1.csv` |
| H-A2 | Does editing immutable-feature weights beat stronger regularization (accuracy and cost of recourse)? | `experiments/h_a2.py` | `results/h_a2.csv`, `results/h_a2_folds.csv` |
| H-A3 | Does a virtual-count edit persist as labeled data grows? | `experiments/h_a3.py` | `results/h_a3.csv`, `results/h_a3_summary.csv` |

## Main findings

- **H-A1:** explanations beat chance in every setting, but miss many needed changes. Many flipset changes add a feature the person does not have, which an explanation of present features cannot show
- **H-A2:** stronger regularization lowers AUC and raises the cost of recourse. Editing immutable weights keeps AUC (within 0.005 of baseline) and does not raise cost
- **H-A3:** a fixed virtual-count edit erodes back to the unedited model as data grows. Rescaling slows this but costs AUC

## Repository layout

```
src/            data loading, Naive Bayes with real/virtual counts (CountNB), recourse audit, explanations, edits
experiments/    h_a1.py, h_a2.py, h_a3.py  (run from the project root)
tests/          test_smoke.py  (9 tests)
results/        CSV outputs of the experiments
external/       the authors' actionable-recourse package and processed data (git submodule)
```

## Setup

```
git clone --recurse-submodules https://github.com/jyfowler/DSC-291-Final-Project.git
cd DSC-291-Final-Project
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn scipy prettytable seaborn tqdm pytest cplex
```

The recourse package needs the `cplex` Python package (CPLEX Community Edition, free; limited to 1,000 variables, which both datasets fit under)

## Run

```
python -m pytest -q tests            # expect: 9 passed
python experiments/h_a1.py           # a few minutes
python experiments/h_a2.py           # a few minutes
python experiments/h_a3.py           # longest
```
