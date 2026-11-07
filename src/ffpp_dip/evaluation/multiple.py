"""Multiple-testing correction.

  bh    Benjamini-Hochberg FDR (valid under independence / positive regression dependence)
  by    Benjamini-Yekutieli FDR (valid under arbitrary dependence; features are strongly correlated,
        so this is the conservative companion of BH)
  holm  Holm step-down family-wise error rate
Families (evaluation.multiple_testing.families):
  primary: one family per (family_of_features, method, compression) - "which wavelet features differ
           for Deepfakes at c0?"
  global : all tests of the run together
Both the raw p-values and every adjusted value are kept in the output (q_<method>_<scope>).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stats.effects import bh_fdr


def by_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    m = np.isfinite(p).sum()
    if m == 0:
        return np.full_like(p, np.nan)
    c_m = np.sum(1.0 / np.arange(1, m + 1))
    return np.minimum(bh_fdr(p) * c_m, 1.0)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    out = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    pv = p[mask]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = np.maximum.accumulate((m - np.arange(m)) * pv[order])
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[mask] = res
    return out


ADJUST = {"bh": bh_fdr, "by": by_fdr, "holm": holm}


def adjust(df: pd.DataFrame, p_col: str, methods=("bh", "by"), primary_keys=("family", "method", "compression"),
           scopes=("primary", "global")) -> pd.DataFrame:
    df = df.copy()
    for m in methods:
        f = ADJUST[m]
        if "primary" in scopes:
            df[f"q_{m}_primary"] = df.groupby(list(primary_keys), observed=True)[p_col].transform(lambda s: f(s.to_numpy()))
        if "global" in scopes:
            df[f"q_{m}_global"] = f(df[p_col].to_numpy())
    return df
