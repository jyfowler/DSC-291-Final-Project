"""H-A1: Paper 9-style explanations vs. a person's minimal-cost flipset.

Explanation = the k features with the largest absolute contribution w_n * x_n to the
score (Paper 9's Why explanation sizes each word by its evidence for a class).
Flipset features = the features changed in the person's minimum-cost flipset.
"""
import numpy as np

from src.data import load_german  # noqa: F401  (also sets up the recourse import path)
import recourse as rs
from src.audit import IMMUTABLE


def top_k_features(x, coef, k=3, mean=None):
    """Indices of the k features with the largest |w_n * x_n| for this person.
    If mean is given, use |w_n * (x_n - mean_n)| so large-valued features do not dominate."""
    x = np.asarray(x) if mean is None else np.asarray(x) - np.asarray(mean)
    contrib = np.abs(np.asarray(coef) * x)
    return set(np.argsort(-contrib)[:k].tolist())


def min_cost_flipset_features(x, A, coef, intercept):
    """Feature indices changed in the minimum-cost flipset, or None if no recourse."""
    fs = rs.Flipset(x=x, action_set=A, coefficients=coef, intercept=intercept)
    fs.populate(total_items=1, enumeration_type="distinct_subsets")
    if len(fs.items) == 0:
        return None
    return set(int(i) for i in fs.df["feature_idx"].iloc[0])


def overlap_table(X, A, coef, intercept, k=3, n=50, seed=0, center=False, immutable=IMMUTABLE):
    """For up to n denied people: share of flipset features found in the explanation's
    top-k, the same share for a random k-subset (chance baseline), and whether the
    top-k contains any actionable feature."""
    A.set_alignment(coefficients=coef)
    actionable = set(i for i, c in enumerate(X.columns) if c not in immutable)
    rng = np.random.RandomState(seed)
    denied = np.flatnonzero(X.values @ coef + intercept <= 0)
    denied = np.sort(rng.choice(denied, size=min(n, len(denied)), replace=False))
    rows = []
    for i in denied:
        x = X.values[i]
        flip = min_cost_flipset_features(x, A, coef, intercept)
        if not flip:
            continue
        top = top_k_features(x, coef, k, mean=X.values.mean(axis=0) if center else None)
        rand = set(rng.choice(X.shape[1], size=k, replace=False).tolist())
        rows.append({
            "person": int(i),
            "flip_size": len(flip),
            "overlap": len(flip & top) / len(flip),
            "overlap_random": len(flip & rand) / len(flip),
            # direction split (meaningful for 0/1 features): changes that turn a feature ON (x=0 now)
            # vs OFF (x=1 now); an explanation built from present features can only show the latter
            "n_on": sum(1 for j in flip if x[j] == 0), "hit_on": sum(1 for j in flip & top if x[j] == 0),
            "n_off": sum(1 for j in flip if x[j] != 0), "hit_off": sum(1 for j in flip & top if x[j] != 0),
            "top_has_actionable": bool(top & actionable),
            "top_immutable_share": len(top - actionable) / k,
        })
    import pandas as pd
    return pd.DataFrame(rows)
