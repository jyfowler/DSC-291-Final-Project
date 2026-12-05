"""Recourse audit helpers: building the German action set and audit denied people"""

import numpy as np

from src.data import load_german  # also puts the recourse package on sys.path
import recourse as rs

IMMUTABLE = ["Age", "Single", "JobClassIsSkilled", "ForeignWorker", "OwnsHouse", "RentsHouse"]


def german_action_set(df, X, immutable=IMMUTABLE):
    """Action set mirroring examples/paper/demo_script_german.py."""
    w = df.assign(c=1).groupby("Gender")["c"].transform(lambda s: s * 1.0 / len(s))
    Xb = X.sample(n=len(X) * 3, replace=True, weights=w, random_state=0)
    A = rs.ActionSet(X=Xb)
    for f in immutable:
        A[f].actionable = False
    A["CriticalAccountOrLoansElsewhere"].step_direction = -1
    A["CheckingAccountBalance_geq_0"].step_direction = 1
    return A


def audit_denied(A, X, coef, intercept, n=20):
    """Audit the first n people the model denies. Returns the auditor's DataFrame."""
    A.set_alignment(coefficients=coef)
    denied = np.flatnonzero(X.values @ coef + intercept <= 0)
    aud = rs.RecourseAuditor(A, coefficients=coef, intercept=intercept)
    return aud.audit(X.iloc[denied[:n]])


GMC_IMMUTABLE = ["age", "NumberOfDependents"]


def givemecredit_action_set(X, n_ref=20000, seed=0, immutable=GMC_IMMUTABLE):
    """Action set for givemecredit: age and number of dependents cannot change."""
    A = rs.ActionSet(X=X.sample(n=min(n_ref, len(X)), random_state=seed))
    for f in immutable:
        A[f].actionable = False
    return A
