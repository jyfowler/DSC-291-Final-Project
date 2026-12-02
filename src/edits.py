"""H-A2 helpers: operating point, recourse evaluation, and the 'edit' of a linear model."""
import numpy as np

import recourse as rs


def match_rate(X, coef, target_rate):
    """Intercept that makes a fraction target_rate of X score positive (score > 0)."""
    return -np.quantile(np.asarray(X) @ coef, 1 - target_rate)


def edit_immutable(coef, immutable_idx, factor):
    """The simulated auditor's edit: shrink the weights of immutable features by `factor`.
    Immutable features carry score that a person cannot change, so shrinking them leaves
    the actionable features to decide the outcome."""
    c = coef.copy()
    c[list(immutable_idx)] *= factor
    return c


def test_error(X, y01, coef, intercept):
    return float(((np.asarray(X) @ coef + intercept > 0).astype(int) != np.asarray(y01)).mean())


def recourse_stats(A, X, coef, approve_top, n=40, seed=0):
    """Approve the top `approve_top` share of scores; audit up to n sampled denied people.
    Returns (feasible share, median cost over feasible people, number audited)."""
    score = np.asarray(X) @ coef
    thr = np.quantile(score, 1 - approve_top)
    denied = np.flatnonzero(score <= thr)
    rng = np.random.RandomState(seed)
    pick = np.sort(rng.choice(denied, size=min(n, len(denied)), replace=False))
    A.set_alignment(coefficients=coef)
    out = rs.RecourseAuditor(A, coefficients=coef, intercept=-thr).audit(X.iloc[pick])
    f = out["feasible"].astype(bool)
    return float(f.mean()), (float(out.loc[f, "cost"].median()) if f.any() else float("nan")), len(out)
