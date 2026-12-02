"""Models fitted on a training fold only (imputation, scaling, selection and tuning included).

* lr     median imputation + standardisation (training-fold statistics) + L2 logistic regression,
         class_weight="balanced"; C chosen from `c_grid` by grouped inner CV on the training groups
         (pooled inner frame AUC; ties -> smaller C = stronger regularisation).
* gbm    HistGradientBoostingClassifier (handles missing values natively, scale-free), fixed
         pre-specified hyperparameters (no tuning on any test data), class_weight="balanced".
* single the best single feature: |AUC - 0.5| ranked on the TRAINING crops only, then a one-feature
         logistic regression (its only role is to orient the feature; AUC is rank-based).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


def auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def column_auc(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUC of every column (NaN -> column median; all-NaN columns -> 0.5)."""
    med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isfinite(X), X, med)
    R = rankdata(Xi, axis=0)
    y = y.astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    return (R[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


class Prep:
    """Training-fold median imputation + standardisation."""

    def fit(self, X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        Xi = np.where(np.isfinite(X), X, self.med)
        self.mu, sd = Xi.mean(0), Xi.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X):
        return (np.where(np.isfinite(X), X, self.med) - self.mu) / self.sd


@dataclass
class Fitted:
    kind: str
    cols: np.ndarray              # column indices into the full feature matrix
    model: object
    prep: Prep | None = None
    C: float | None = None
    inner_auc: float | None = None

    def score(self, X: np.ndarray) -> np.ndarray:
        Xs = X[:, self.cols]
        if self.prep is not None:
            return self.model.decision_function(self.prep.transform(Xs))
        return self.model.predict_proba(Xs)[:, 1]

    def coef(self) -> np.ndarray | None:
        return self.model.coef_[0] if self.kind in ("lr", "single") else None


def _lr(C, seed):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, solver="lbfgs", random_state=seed)


def _fit_lr_fixed(X, y, C, seed):
    prep = Prep().fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = _lr(C, seed).fit(prep.transform(X), y)
    return prep, m


def fit_lr(X, y, cols, inner: list[tuple[np.ndarray, np.ndarray]], c_grid, seed) -> Fitted:
    Xs = X[:, cols]
    best, best_auc = c_grid[0], -np.inf
    if len(c_grid) > 1 and inner:
        for C in sorted(c_grid):
            oof = np.full(len(y), np.nan)
            for tr, te in inner:
                prep, m = _fit_lr_fixed(Xs[tr], y[tr], C, seed)
                oof[te] = m.decision_function(prep.transform(Xs[te]))
            ok = np.isfinite(oof)
            a = auc(y[ok], oof[ok])
            if a > best_auc + 1e-9:
                best, best_auc = C, a
    prep, m = _fit_lr_fixed(Xs, y, best, seed)
    return Fitted("lr", np.asarray(cols), m, prep, best, best_auc if np.isfinite(best_auc) else None)


def fit_gbm(X, y, cols, params: dict, seed) -> Fitted:
    m = HistGradientBoostingClassifier(**params, class_weight="balanced", random_state=seed)
    m.fit(X[:, cols], y)
    return Fitted("gbm", np.asarray(cols), m)


def fit_single(X, y, cols, seed) -> Fitted:
    a = column_auc(X[:, cols], y)
    j = int(np.argmax(np.abs(a - 0.5)))
    prep, m = _fit_lr_fixed(X[:, [cols[j]]], y, 1.0, seed)
    f = Fitted("single", np.asarray([cols[j]]), m, prep, 1.0)
    f.train_auc = float(a[j])
    return f
