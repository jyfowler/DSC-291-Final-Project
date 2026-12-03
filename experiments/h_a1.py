"""H-A1: do Paper 9-style top-k explanations overlap with minimum-cost flipsets?

Datasets: German credit (main) and givemecredit (extension).
Models:   logistic regression (L2) and Naive Bayes with explicit real/virtual counts (CountNB).
Headline setting for the paper: centered explanation, k = 3.  Everything else is a sensitivity check.

Run from the project root:  python experiments/h_a1.py
Writes results/h_a1.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.data import load_german, load_givemecredit, thermometer, GMC_FIXED
from src.audit import german_action_set, givemecredit_action_set, IMMUTABLE, GMC_IMMUTABLE
from src.models import CountNB
from src.explain import overlap_table

N_PEOPLE = 100
KS = (1, 3, 5)


def boot_ci(v, n_boot=2000, seed=0):
    """95% bootstrap confidence interval for the mean, resampling people."""
    rng = np.random.RandomState(seed)
    v = np.asarray(v, float)
    means = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def specs(X, y01, enc_cols, immutable_orig):
    """Models to compare: (name, feature matrix, coef, intercept, immutable columns, AUC).
    Logistic regression uses the original features. Naive Bayes needs count-like features, so it
    uses binary 'x >= threshold' columns (quantile thresholds) for the continuous ones."""
    lr = LogisticRegression(C=0.1, max_iter=5000).fit(X, y01)
    Z, src = thermometer(X, enc_cols, fixed=GMC_FIXED)
    nb = CountNB(alpha=1.0).fit(Z.values, y01.values)
    imm_nb = [c for c in Z.columns if src[c] in immutable_orig]
    return [
        ("logreg", X, lr.coef_[0], lr.intercept_[0], list(immutable_orig),
         roc_auc_score(y01, lr.decision_function(X))),
        ("naive_bayes", Z, nb.weights, nb.bias, imm_nb,
         roc_auc_score(y01, nb.decision_function(Z.values))),
    ]


def run(dataset, X, y01, enc_cols, immutable_orig, make_action_set, approve_top=None):
    rows = []
    for model, M, coef, b, imm, auc in specs(X, y01, enc_cols, immutable_orig):
        if approve_top is None:                      # approve when the model's score is positive
            intercept = b
        else:                                        # approve only the top share of scores
            thr = np.quantile(M.values @ coef + b, 1 - approve_top)
            intercept = b - thr
        for center in (True, False):
            for k in KS:
                t = overlap_table(M, make_action_set(M, imm), coef, intercept, k=k, n=N_PEOPLE,
                                  center=center, immutable=imm)
                lo, hi = boot_ci(t.overlap)
                rows.append(dict(dataset=dataset, model=model, auc=auc, n_features=M.shape[1],
                                 centered=center, k=k, people=len(t), flip_size=t.flip_size.mean(),
                                 overlap=t.overlap.mean(), overlap_lo=lo, overlap_hi=hi,
                                 overlap_random=t.overlap_random.mean(),
                                 n_changes_on=int(t.n_on.sum()), overlap_on=t.hit_on.sum() / max(t.n_on.sum(), 1),
                                 n_changes_off=int(t.n_off.sum()), overlap_off=t.hit_off.sum() / max(t.n_off.sum(), 1),
                                 immutable_share=t.top_immutable_share.mean(),
                                 immutable_chance=len(imm) / M.shape[1]))
                print(dataset, model, "centered" if center else "raw", "k=%d" % k, "done", flush=True)
    return rows


df, Xg, yg = load_german()
rows = run("german", Xg, (yg == 1).astype(int),
           ["Age", "LoanDuration", "LoanAmount", "LoanRateAsPercentOfIncome", "YearsAtCurrentHome"],
           IMMUTABLE, lambda M, imm: german_action_set(df, M, immutable=imm))

Xm, ym = load_givemecredit()
rows += run("givemecredit", Xm, ym, list(Xm.columns), GMC_IMMUTABLE,
            lambda M, imm: givemecredit_action_set(M, immutable=imm), approve_top=0.9)

out = pd.DataFrame(rows).round(3)
Path("results").mkdir(exist_ok=True)
out.to_csv("results/h_a1.csv", index=False)
print("\nHEADLINE (centered, k=3):")
print(out[(out.centered) & (out.k == 3)].to_string(index=False))
print("\nFULL TABLE saved to results/h_a1.csv")
