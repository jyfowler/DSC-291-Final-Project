"""Two-class Naive Bayes with explicit real counts F and virtual counts p (Paper 9, Eq. 3).

Pr(w_n | c) = (p_nc + F_nc) / (sum_x p_xc + sum_x F_xc)
Classes are 0 and 1; the score is the log-odds of class 1 over class 0, which is linear:
    score(x) = x . w + b,  w_n = log Pr(w_n|1) - log Pr(w_n|0),  b = log prior ratio.
Features must be non-negative counts (one-hot or binned columns).
"""
import numpy as np


class CountNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # initial virtual count per feature and class (Paper 9: traditionally 1)

    def fit(self, Z, y):
        Z, y = np.asarray(Z, float), np.asarray(y)
        self.F = np.vstack([Z[y == c].sum(axis=0) for c in (0, 1)])  # real counts, shape (2, N)
        self.p = np.full_like(self.F, self.alpha)                      # virtual counts
        self.n_docs = np.array([(y == c).sum() for c in (0, 1)], float)
        return self

    def add_data(self, Z, y, policy="fixed"):
        """Add labeled rows. policy='fixed' keeps p as is; 'rescale' keeps the ratio of
        sum(p) to sum(F) per class constant (our reading of Paper 9's rescaling rule)."""
        Z, y = np.asarray(Z, float), np.asarray(y)
        old_total = self.F.sum(axis=1)
        for c in (0, 1):
            self.F[c] += Z[y == c].sum(axis=0)
            self.n_docs[c] += (y == c).sum()
        if policy == "rescale":
            new_total = self.F.sum(axis=1)
            self.p *= (new_total / np.maximum(old_total, 1e-12))[:, None]
        elif policy != "fixed":
            raise ValueError("policy must be 'fixed' or 'rescale'")
        return self

    def edit(self, feature, cls, new_p):
        """The simulated user's edit: set the virtual count of one feature in one class."""
        self.p[cls, feature] = new_p
        return self

    def _log_prob(self):
        num = self.p + self.F
        return np.log(num / num.sum(axis=1, keepdims=True))

    @property
    def weights(self):
        lp = self._log_prob()
        return lp[1] - lp[0]

    @property
    def bias(self):
        return np.log(self.n_docs[1] / self.n_docs[0])

    def decision_function(self, Z):
        return np.asarray(Z, float) @ self.weights + self.bias

    def predict(self, Z):
        return (self.decision_function(Z) > 0).astype(int)
