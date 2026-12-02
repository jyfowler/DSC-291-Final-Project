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


def test_countnb_matches_sklearn_and_edit_is_local():
    from src.models import CountNB
    _, X, y = load_german()
    Z, t = X.clip(lower=0).values, (y == 1).astype(int).values
    nb = CountNB(alpha=1.0).fit(Z, t)
    ref = MultinomialNB(alpha=1.0).fit(Z, t)
    ref_score = ref.predict_log_proba(Z)[:, 1] - ref.predict_log_proba(Z)[:, 0]
    assert np.abs(nb.decision_function(Z) - ref_score).max() < 1e-9
    class0_before = nb._log_prob()[0].copy()
    w_before = nb.weights[0]
    nb.edit(feature=0, cls=1, new_p=50.0)
    assert np.allclose(nb._log_prob()[0], class0_before)   # class 0 untouched
    assert nb.weights[0] > w_before                         # more virtual evidence for class 1


def test_countnb_rescale_keeps_p_to_F_ratio():
    from src.models import CountNB
    _, X, y = load_german()
    Z, t = X.clip(lower=0).values, (y == 1).astype(int).values
    nb = CountNB().fit(Z[:300], t[:300]).edit(0, 1, 20.0)
    r0 = nb.p.sum(axis=1) / nb.F.sum(axis=1)
    nb.add_data(Z[300:600], t[300:600], policy="rescale")
    assert np.allclose(nb.p.sum(axis=1) / nb.F.sum(axis=1), r0)


def test_explain_overlap_runs():
    from src.explain import overlap_table
    df, X, y = load_german()
    clf = LogisticRegression(C=0.1, max_iter=5000).fit(X, y)
    A = german_action_set(df, X)
    t = overlap_table(X, A, clf.coef_[0], clf.intercept_[0], k=3, n=5)
    assert len(t) > 0
    assert t["overlap"].between(0, 1).all()


def test_flipsets_never_change_immutable_features():
    import numpy as np
    from src.audit import IMMUTABLE
    from src.explain import min_cost_flipset_features
    df, X, y = load_german()
    clf = LogisticRegression(C=0.1, max_iter=5000).fit(X, y)
    coef, b = clf.coef_[0], clf.intercept_[0]
    A = german_action_set(df, X)
    A.set_alignment(coefficients=coef)
    imm = {i for i, c in enumerate(X.columns) if c in IMMUTABLE}
    for i in np.flatnonzero(X.values @ coef + b <= 0)[:10]:
        flip = min_cost_flipset_features(X.values[i], A, coef, b)
        assert flip is None or not (flip & imm)


def test_edit_helpers():
    import numpy as np
    from src.edits import edit_immutable, match_rate
    coef = np.array([1.0, -2.0, 3.0])
    assert np.allclose(edit_immutable(coef, [0, 2], 0.5), [0.5, -2.0, 1.5])
    assert np.allclose(coef, [1.0, -2.0, 3.0])                       # original untouched
    X = np.random.RandomState(0).randn(1000, 3)
    b = match_rate(X, coef, 0.3)
    assert abs(((X @ coef + b) > 0).mean() - 0.3) < 0.01


def test_countnb_equalize_and_policies():
    from src.models import CountNB
    _, X, y = load_german()
    Z, t = X.values, (y == 1).astype(int).values
    nb = CountNB().fit(Z[:200], t[:200])
    feats = [0, 1, 2]
    assert np.abs(nb.weights[feats]).max() > 0.05                     # there is something to edit
    nb.equalize(feats)
    assert np.abs(nb.weights[feats]).max() < 0.02                     # edited weights are about 0
    fixed, resc = CountNB().fit(Z[:200], t[:200]).equalize(feats), CountNB().fit(Z[:200], t[:200]).equalize(feats)
    fixed.add_data(Z[200:900], t[200:900], policy="fixed")
    resc.add_data(Z[200:900], t[200:900], policy="rescale_edited")
    assert np.abs(resc.weights[feats]).max() < np.abs(fixed.weights[feats]).max()   # rescaling keeps the edit
