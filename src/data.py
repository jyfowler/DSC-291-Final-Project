"""Load the processed German credit data that ships with the professor's repo."""
from pathlib import Path
import sys

import numpy as np

# Compatibility shim: the recourse package uses np.float_, which NumPy 2 removed.
if not hasattr(np, "float_"):
    np.float_ = np.float64

ROOT = Path(__file__).resolve().parents[1]
RECOURSE_DIR = ROOT / "external" / "actionable-recourse"
if str(RECOURSE_DIR) not in sys.path:
    sys.path.insert(0, str(RECOURSE_DIR))

import pandas as pd  # noqa: E402

# Compatibility shim: the recourse package's Flipset calls DataFrame.append, removed in pandas 2.
if not hasattr(pd.DataFrame, "append"):
    def _append(self, other, ignore_index=False, sort=False):
        if isinstance(other, list):
            other = pd.DataFrame(other)
        elif isinstance(other, (dict, pd.Series)):
            other = pd.DataFrame([other])
        return pd.concat([self, other], ignore_index=ignore_index, sort=sort)
    pd.DataFrame.append = _append

DATA_DIR = RECOURSE_DIR / "examples" / "paper" / "data"


def load_german():
    """Return (df, X, y). y is +1 (good customer) / -1 (bad customer)."""
    df = pd.read_csv(DATA_DIR / "german_processed.csv").reset_index(drop=True)
    y = df["GoodCustomer"]
    X = df.drop(columns=["GoodCustomer", "PurposeOfLoan", "Gender", "OtherLoansAtStore"])
    return df, X, y


DELINQ = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTimes90DaysLate",
          "NumberOfTime60-89DaysPastDueNotWorse"]


def load_givemecredit():
    """Return (X, y) for givemecredit. y is 1 = no serious delinquency (approve), 0 = delinquent."""
    raw = pd.read_csv(DATA_DIR / "givemecredit" / "cs-training.csv", index_col=0)
    y = 1 - raw["SeriousDlqin2yrs"].reset_index(drop=True)
    X = raw.drop(columns="SeriousDlqin2yrs").fillna(0).reset_index(drop=True)
    # 96 and 98 are special codes (not real counts) in the three delinquency columns. Cap them at the
    # largest real value in that column so they stay "very delinquent" without being 96 late payments.
    for c in DELINQ:
        real_max = X.loc[~X[c].isin([96, 98]), c].max()
        X[c] = X[c].where(~X[c].isin([96, 98]), real_max)
    return X, y


def thermometer(X, cols, n_bins=4, fixed=None):
    """Binary 'x >= threshold' columns (quantile thresholds) for the given columns; other columns
    are kept as they are. fixed={col: [thresholds]} overrides the quantile thresholds for a column. Returns (X_encoded, source) where source[new_col] = original column.
    Naive Bayes needs count-like features, and this keeps 'higher value' meaningful."""
    out, source = {}, {}
    for c in X.columns:
        if c not in cols:
            out[c], source[c] = X[c], c
            continue
        if fixed and c in fixed:       # count features: quartiles are all 0, so use fixed thresholds
            thr = fixed[c]
        else:
            thr = np.unique(np.quantile(X[c], np.linspace(0, 1, n_bins + 1)[1:-1]))
        for t in thr:
            if X[c].min() >= t:        # always true: a constant column carries no information
                continue
            name = "%s>=%g" % (c, t)
            out[name], source[name] = (X[c] >= t).astype(int), c
    return pd.DataFrame(out), source


GMC_FIXED = {c: [1, 2] for c in DELINQ}     # delinquency counts: "at least 1", "at least 2"
