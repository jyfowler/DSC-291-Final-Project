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

DATA_DIR = RECOURSE_DIR / "examples" / "paper" / "data"


def load_german():
    """Return (df, X, y). y is +1 (good customer) / -1 (bad customer)."""
    df = pd.read_csv(DATA_DIR / "german_processed.csv").reset_index(drop=True)
    y = df["GoodCustomer"]
    X = df.drop(columns=["GoodCustomer", "PurposeOfLoan", "Gender", "OtherLoansAtStore"])
    return df, X, y
