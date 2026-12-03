"""H-A3: does a virtual-count edit persist as real counts grow?

A simulated user edits the Naive Bayes virtual counts p of the immutable features (making them equally
likely in both classes, so their weights are about 0) after seeing n0 labeled examples. We then add labeled
data in steps and track the model under four policies:
  no_edit            never edited (reference)
  edit_fixed         edited, p never changes                        (Paper 9's problem)
  edit_rescale_all   edited, ALL p rescaled so sum(p)/sum(F) stays constant (Paper 9's rule, literal)
  edit_rescale_edited edited, only the edited features' p rescaled        (variant)
At each size we record: share of |weight| on immutable features, held-out AUC, and recourse
(feasibility and median cost for sampled denied held-out people, approving the top 30% of scores).

Run from the project root:  python experiments/h_a3.py      Writes results/h_a3.csv, results/h_a3_summary.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data import load_german, load_givemecredit, thermometer, GMC_FIXED
from src.audit import german_action_set, givemecredit_action_set, IMMUTABLE, GMC_IMMUTABLE
from src.models import CountNB
from src.edits import recourse_stats

APPROVE_TOP = 0.30
ARMS = {"no_edit": ("fixed", False), "edit_fixed": ("fixed", True),
        "edit_rescale_all": ("rescale", True), "edit_rescale_edited": ("rescale_edited", True)}


def run(name, Z, y01, imm_idx, make_A, sizes, seeds, n_audit=40):
    rows = []
    A = make_A()
    for seed in range(seeds):
        Ztr, Zte, ytr, yte = train_test_split(Z, y01, test_size=0.3, random_state=seed, stratify=y01)
        order = np.random.RandomState(seed).permutation(len(Ztr))
        Ztr, ytr = Ztr.iloc[order], ytr.iloc[order]
        for arm, (policy, edit) in ARMS.items():
            nb = CountNB(alpha=1.0).fit(Ztr.values[:sizes[0]], ytr.values[:sizes[0]])
            if edit:
                nb.equalize(imm_idx)
            done = sizes[0]
            for n in sizes:
                if n > done:
                    nb.add_data(Ztr.values[done:n], ytr.values[done:n], policy=policy)
                    done = n
                w = nb.weights
                feas, cost, _ = recourse_stats(A, Zte, w, APPROVE_TOP, n=n_audit, seed=seed)
                rows.append(dict(dataset=name, seed=seed, n=n, arm=arm,
                                 auc=roc_auc_score(yte, nb.decision_function(Zte.values)),
                                 feasible=feas, median_cost=cost,
                                 immutable_weight_share=float(np.abs(w[imm_idx]).sum() / np.abs(w).sum())))
        print(name, "seed", seed, "done", flush=True)
    return rows


df, X, y = load_german()
Zg, src = thermometer(X, ["Age", "LoanDuration", "LoanAmount", "LoanRateAsPercentOfIncome", "YearsAtCurrentHome"])
imm_g = [i for i, c in enumerate(Zg.columns) if src[c] in IMMUTABLE]
rows = run("german", Zg, (y == 1).astype(int), imm_g,
           lambda: german_action_set(df, Zg, immutable=[Zg.columns[i] for i in imm_g]),
           sizes=[50, 100, 200, 400, 700], seeds=10)

Xm, ym = load_givemecredit()
Zm, srcm = thermometer(Xm, list(Xm.columns), fixed=GMC_FIXED)
imm_m = [i for i, c in enumerate(Zm.columns) if srcm[c] in GMC_IMMUTABLE]
rows += run("givemecredit", Zm, ym, imm_m,
            lambda: givemecredit_action_set(Zm, immutable=[Zm.columns[i] for i in imm_m]),
            sizes=[300, 1000, 5000, 20000, 105000], seeds=5)

res = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
res.to_csv("results/h_a3.csv", index=False)


def ci(v):
    v = v.dropna()
    return 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


summ = res.groupby(["dataset", "arm", "n"], sort=False).agg(
    auc=("auc", "mean"), auc_ci=("auc", ci), feasible=("feasible", "mean"),
    median_cost=("median_cost", "mean"), cost_ci=("median_cost", ci),
    immutable_weight_share=("immutable_weight_share", "mean"), share_ci=("immutable_weight_share", ci)).reset_index()
summ.round(4).to_csv("results/h_a3_summary.csv", index=False)
print(summ.round(3).to_string(index=False))
