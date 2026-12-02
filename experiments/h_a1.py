"""H-A1: do Paper 9-style top-k explanations overlap with minimum-cost flipsets?
Run from the project root:  python experiments/h_a1.py
Writes results/h_a1.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data import load_german
from src.audit import german_action_set
from src.explain import overlap_table

N_PEOPLE = 100


def boot_ci(v, n_boot=2000, seed=0):
    """95% bootstrap confidence interval for the mean, resampling people."""
    rng = np.random.RandomState(seed)
    v = np.asarray(v, float)
    means = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])

rows = []
df, X, y = load_german()
for C in (0.01, 0.1, 1.0):
    clf = LogisticRegression(C=C, max_iter=5000).fit(X, y)
    coef, b = clf.coef_[0], clf.intercept_[0]
    nz = int((coef != 0).sum())
    for center in (False, True):
        for k in (1, 3, 5):
            t = overlap_table(X, german_action_set(df, X), coef, b, k=k, n=N_PEOPLE, center=center)
            lo, hi = boot_ci(t.overlap)
            rows.append(dict(C=C, nonzero=nz, centered=center, k=k, people=len(t),
                             flip_size=t.flip_size.mean(), overlap=t.overlap.mean(),
                             overlap_lo=lo, overlap_hi=hi,
                             overlap_random=t.overlap_random.mean(),
                             top_immutable_share=t.top_immutable_share.mean(),
                             top_has_actionable=t.top_has_actionable.mean()))

out = pd.DataFrame(rows).round(3)
Path("results").mkdir(exist_ok=True)
out.to_csv("results/h_a1.csv", index=False)
print(out.to_string(index=False))
