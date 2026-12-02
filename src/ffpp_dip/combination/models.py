"""Models and metrics for the combination analysis.

logreg       standardised L2 logistic regression; C picked by inner CV grouped by split pair (AUC).
             Median imputation + scaling are fitted on the whole training part, so only the C choice
             (not the outer estimate) sees the inner test folds' scaling.
hgb          histogram gradient boosting (captures interactions; NaN handled natively).
best_single  the single feature with the largest |AUC - 0.5| on the training part, sign fixed there;
             the honest version of "best single feature" (the report's 0.71 was selected on all data).
Every model returns a score in [0, 1]; for best_single it is the training-ECDF value of the feature,
so scores of different repeats (possibly different features) can be averaged.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def auc(y, s) -> float:
    """ROC AUC (Mann-Whitney, ties count 1/2)."""
    y = np.asarray(y, bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(np.asarray(s, float))
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def column_aucs(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    r = rankdata(X, axis=0)
    return (r[y].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


class BestSingle:
    def fit(self, X, y):
        self.med_ = np.nanmedian(X, axis=0)
        self.med_ = np.where(np.isnan(self.med_), 0.0, self.med_)
        Xf = np.where(np.isnan(X), self.med_, X)
        a = column_aucs(Xf, y)
        a = np.where(np.isnan(a), 0.5, a)
        self.j_ = int(np.argmax(np.abs(a - 0.5)))
        self.train_auc_ = float(a[self.j_])
        self.sign_ = 1.0 if a[self.j_] >= 0.5 else -1.0
        self.ref_ = np.sort(Xf[:, self.j_])
        return self

    def score(self, X):
        x = X[:, self.j_]
        x = np.where(np.isnan(x), self.med_[self.j_], x)
        lo = np.searchsorted(self.ref_, x, side="left")
        hi = np.searchsorted(self.ref_, x, side="right")
        e = (lo + hi) / 2 / len(self.ref_)
        return e if self.sign_ > 0 else 1.0 - e


def fit_model(name: str, X, y, groups, cc: dict, seed: int):
    """Fit one model on a training part; returns (model, info)."""
    if name == "logreg":
        candidates = list(cc["Cs"])
        settings = {"solver": "lbfgs", "max_iter": int(cc["max_iter"]), "class_weight": "balanced"}
        if len(candidates) == 1:
            clf = LogisticRegression(C=candidates[0], **settings)
        else:
            k = min(int(cc["inner_folds"]), len(set(groups)))
            inner = list(GroupKFold(n_splits=k).split(X, y, groups))
            clf = LogisticRegressionCV(Cs=candidates, cv=inner, scoring="roc_auc", penalty="l2", n_jobs=1,
                                       **settings)
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), clf)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m.fit(X, y)
        conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        chosen = candidates[0] if len(candidates) == 1 else clf.C_[0]
        return m, {"C": float(chosen), "convergence_warnings": int(conv)}
    if name == "hgb":
        m = HistGradientBoostingClassifier(**cc["hgb"], class_weight="balanced", early_stopping=False,
                                           random_state=seed)
        m.fit(X, y)
        return m, {}
    if name == "best_single":
        m = BestSingle().fit(X, y)
        return m, {"feature_index": m.j_, "train_auc": m.train_auc_}
    raise ValueError(f"unknown model {name}")


def score(m, X) -> np.ndarray:
    if isinstance(m, BestSingle):
        return m.score(X)
    return m.predict_proba(X)[:, 1]


def logreg_coefficients(m) -> np.ndarray:
    """Coefficients on the standardised scale (pipeline: imputer, scaler, logreg)."""
    return m[-1].coef_.ravel()
