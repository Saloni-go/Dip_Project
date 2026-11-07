"""Distances between histograms (counts are normalised to probability vectors p, q first).

  chi2           0.5 * sum (p - q)^2 / (p + q)                     (symmetric chi-square, terms with p+q=0 skipped)
  bhattacharyya  -ln( sum sqrt(p q) )                              (BC clipped to [1e-300, 1])
  hellinger      sqrt( 1 - sum sqrt(p q) )                         in [0, 1]
  intersection   1 - sum min(p, q)                                 (distance form, in [0, 1])
  kl_pq          sum p ln(p / (q + eps)),  eps = 1e-10             (asymmetric; real -> fake when p = real)
  js             0.5 KL(p || m) + 0.5 KL(q || m),  m = (p + q)/2   (natural log, in [0, ln 2])
  emd            sum_j |P_j - Q_j| * bin_width                     (1-D earth mover's / Wasserstein-1,
                                                                    P, Q cumulative sums; in channel units)
All functions accept [..., bins] arrays and return [...].
"""
from __future__ import annotations

import numpy as np

EPS = 1e-10
NAMES = ("chi2", "bhattacharyya", "hellinger", "intersection", "kl_pq", "js", "emd")


def normalize(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    s = h.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, h / s, np.nan)


def _kl(p, q):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * np.log(p / (q + EPS)), 0.0)
    return t.sum(axis=-1)


def distances(h1: np.ndarray, h2: np.ndarray, bin_width: float = 1.0) -> dict[str, np.ndarray]:
    p, q = normalize(h1), normalize(h2)
    s = p + q
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = 0.5 * np.where(s > 0, (p - q) ** 2 / s, 0.0).sum(axis=-1)
    bc = np.clip(np.sqrt(p * q).sum(axis=-1), 1e-300, 1.0)
    m = 0.5 * s
    return {
        "chi2": chi2, "bhattacharyya": -np.log(bc), "hellinger": np.sqrt(np.maximum(1.0 - bc, 0.0)),
        "intersection": 1.0 - np.minimum(p, q).sum(axis=-1), "kl_pq": _kl(p, q),
        "js": 0.5 * _kl(p, m) + 0.5 * _kl(q, m),
        "emd": np.abs(np.cumsum(p, axis=-1) - np.cumsum(q, axis=-1)).sum(axis=-1) * bin_width,
    }
