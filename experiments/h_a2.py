"""H-A2: does editing the weights of immutable features lower the cost of recourse with a smaller
loss in accuracy than changing the regularization penalty?   (German credit, 10-fold CV)

Two ways to change the model:
  edit:           take the baseline model (L2, C=1) and shrink its immutable-feature weights by a factor;
                  the intercept is re-set so the share of approved training people stays the same as the baseline's
  regularization: refit with a stronger L2 penalty (smaller C), using the refit model's own intercept
Accuracy is measured by AUC on the held-out fold (cutoff-free, the main measure). Test error uses each
model's own intercept as described above, so it is a secondary column, not a fixed 30% cutoff.
Cost of recourse: the median maximum percentile shift over sampled denied people in the training fold,
where "denied" means outside the top 30% of scores (APPROVE_TOP).

Run from the project root:  python experiments/h_a2.py      Writes results/h_a2.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data import load_german
from src.audit import german_action_set, IMMUTABLE
from src.edits import match_rate, edit_immutable, test_error, recourse_stats

APPROVE_TOP = 0.30           # operating point: approve the top 30% of scores
N_AUDIT = 40                 # denied people audited per model and fold
C_BASE = 1.0
C_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
FACTORS = [0.75, 0.5, 0.25, 0.0]

df, X, y = load_german()
y01 = (y == 1).astype(int)
imm = [i for i, c in enumerate(X.columns) if c in IMMUTABLE]
A = german_action_set(df, X)

rows = []
for fold, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=0).split(X, y01)):
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y01.iloc[tr], y01.iloc[te]
    base = LogisticRegression(C=C_BASE, max_iter=10000).fit(Xtr, ytr)
    pos_rate = float((base.decision_function(Xtr) > 0).mean())     # keep this positive rate when editing

    models = [("baseline", "none", 1.0, base.coef_[0], base.intercept_[0])]
    for f in FACTORS:
        c = edit_immutable(base.coef_[0], imm, f)
        models.append(("edit", "shrink immutable weights", f, c, match_rate(Xtr, c, pos_rate)))
    for C in C_GRID:
        m = LogisticRegression(C=C, max_iter=10000).fit(Xtr, ytr)
        models.append(("regularization", "L2 penalty", C, m.coef_[0], m.intercept_[0]))

    for arm, what, setting, coef, b in models:
        feas, cost, n = recourse_stats(A, Xtr, coef, APPROVE_TOP, n=N_AUDIT, seed=fold)
        rows.append(dict(fold=fold, arm=arm, setting=setting, test_error=test_error(Xte, yte, coef, b),
                         auc=roc_auc_score(yte, Xte.values @ coef),
                         feasible=feas, median_cost=cost, audited=n,
                         immutable_weight_share=float(np.abs(coef[imm]).sum() / np.abs(coef).sum())))
    print("fold", fold, "done", flush=True)

res = pd.DataFrame(rows)
res.to_csv("results/h_a2_folds.csv", index=False)
g = res.groupby(["arm", "setting"], sort=False)
summ = g.agg(auc=("auc", "mean"), test_error=("test_error", "mean"), test_error_se=("test_error", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
             feasible=("feasible", "mean"), median_cost=("median_cost", "mean"),
             cost_se=("median_cost", lambda v: v.std(ddof=1) / np.sqrt(v.notna().sum())),
             immutable_weight_share=("immutable_weight_share", "mean")).reset_index()
base_err = summ.loc[summ.arm == "baseline", "test_error"].iloc[0]
summ["error_change"] = summ.test_error - base_err
# paired AUC change vs the baseline on the same folds (95% CI = 1.96 * standard error)
bauc = res[res.arm == "baseline"].set_index("fold").auc
ch = {k: (v.set_index("fold").auc - bauc) for k, v in g}
summ["auc_change"] = [ch[(a, s)].mean() for a, s in zip(summ.arm, summ.setting)]
summ["auc_change_ci"] = [1.96 * ch[(a, s)].std(ddof=1) / np.sqrt(len(ch[(a, s)])) for a, s in zip(summ.arm, summ.setting)]
Path("results").mkdir(exist_ok=True)
summ.round(4).to_csv("results/h_a2.csv", index=False)
print(summ.round(3).to_string(index=False))
