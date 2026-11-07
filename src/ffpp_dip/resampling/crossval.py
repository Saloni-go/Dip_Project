"""Bidirectional cross validation for proportional resampling (paper Sec. III-D).

Paper Eq. 23 (relaxed proportionality, beta << 1):
    NFA1_valid(d1) = max( NFA1(d1),  min_{ x : |x/N2 - d1/N1| < beta } NFA2(x) )
and symmetrically for the second axis. A distance is validated only if the distance with the same
ratio d/N on the other axis is also significant. The paper does not give beta; the reference code
uses a tolerance of 0.5% of the width (TOL_RATIO = 0.005), so beta = 0.005 by default.

variant "official_code": nearest-neighbour resampling of NFA2 onto the N1 grid, erosion (running
min) of range int(0.005 * N1), then the pointwise max - the reference code's cross_validate().
"""
from __future__ import annotations

import numpy as np


def cross_validate_paper(nfa1: np.ndarray, nfa2: np.ndarray, beta: float = 0.005) -> np.ndarray:
    n1, n2 = len(nfa1), len(nfa2)
    x = np.arange(n2) / n2
    out = np.empty(n1)
    for d1 in range(n1):
        sel = np.abs(x - d1 / n1) < beta
        partner = nfa2[sel].min() if sel.any() else np.inf
        out[d1] = max(nfa1[d1], partner)
    return out


def cross_validate_code(nfa1: np.ndarray, nfa2: np.ndarray, tol_ratio: float = 0.005) -> np.ndarray:
    n1, n2 = len(nfa1), len(nfa2)
    if n1 != n2:
        idx = np.clip(np.rint(np.arange(n1) / n1 * n2).astype(int), 0, n2 - 1)
        nfa2 = nfa2[idx]
    rg = int(tol_ratio * n1)
    ero = nfa2.copy()
    for k in range(1, rg + 1):
        ero[:-k] = np.minimum(ero[:-k], nfa2[k:])
        ero[k:] = np.minimum(ero[k:], nfa2[:-k])
    return np.maximum(nfa1, ero)


def cross_validate(nfa1, nfa2, beta: float = 0.005, variant: str = "paper") -> np.ndarray:
    if variant == "paper":
        return cross_validate_paper(np.asarray(nfa1), np.asarray(nfa2), beta)
    if variant == "official_code":
        return cross_validate_code(np.asarray(nfa1), np.asarray(nfa2), beta)
    raise ValueError(f"unknown variant {variant!r}")
