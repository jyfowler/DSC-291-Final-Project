"""Smoke tests. Run from the project root:  python -m pytest tests -q"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.data import load_german
from src.audit import german_action_set, audit_denied


def test_german_loads():
    df, X, y = load_german()
    assert X.shape[0] == 1000
    assert set(y.unique()) == {-1, 1}


def test_audit_runs_and_is_feasible():
    df, X, y = load_german()
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(X, y)
    A = german_action_set(df, X)
    out = audit_denied(A, X, clf.coef_[0], clf.intercept_[0], n=5)
    assert len(out) == 5
    assert out["feasible"].all()


def test_naive_bayes_is_linear():
    _, X, y = load_german()
    Z = X.clip(lower=0).values
    nb = MultinomialNB(alpha=1.0).fit(Z, (y == 1).astype(int))
    w = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    b = nb.class_log_prior_[1] - nb.class_log_prior_[0]
    ref = nb.predict_log_proba(Z)[:, 1] - nb.predict_log_proba(Z)[:, 0]
    assert np.abs(ref - (Z @ w + b)).max() < 1e-9
