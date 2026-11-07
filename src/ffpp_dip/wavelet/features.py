"""Explicitly defined statistics of every Haar sub-band (12 per crop: 3 channels x 4 bands).

For one crop, channel c and band b let x_1..x_K be the K = 112*112 coefficients.
Unless stated otherwise, coefficients are in uint8 intensity units (wavelet.scale=uint8).

  mean               (1/K) sum x_i
  var                (1/K) sum (x_i - mean)^2               population variance (ddof=0)
  std                sqrt(var)
  energy             (1/K) sum x_i^2                         mean energy per coefficient
  log_energy         log10(energy + 1e-12)
  energy_rel         sum_i x_i^2 / sum_{b'} sum_i x_{b',i}^2  share of the channel's total energy
                     (by Parseval the denominator is the sum of squared pixels of channel c)
  energy_rel_detail  sum_i x_i^2 / sum_{b' in LH,HL,HH} sum_i x_{b',i}^2   (detail bands only)
  abs_mean           (1/K) sum |x_i|                         mean absolute coefficient
  max_abs            max |x_i|
  skew               (1/K) sum ((x_i-mean)/std)^3            biased moment estimator
  kurtosis           (1/K) sum ((x_i-mean)/std)^4 - 3        excess kurtosis (0 for a Gaussian)
  p01..p99           percentiles of x (linear interpolation), iqr = p75 - p25
  near_zero_frac     (1/K) #{ |x_i| < t }, t = near_zero_threshold (sparsity of detail bands)
  hist_entropy       -sum_j p_j log2 p_j over a FIXED histogram (same bin edges for every crop):
                     LL on [0, 510] (the full Haar LL range of uint8 input), detail bands on
                     [-R, R] with R = detail_hist_range; values outside fall into the end bins.

energy_rel_detail and near_zero_frac are not computed for LL. The raw histogram counts are
saved per crop (NPZ, "hist" [N, 3, 4, bins]) so later steps can compare whole coefficient
distributions (e.g. pooled histograms, Wasserstein distances between histograms).
Feature columns are named wav_<channel>_<band>_<stat>, e.g. wav_G_HH_energy.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .transform import BANDS, CHANNELS

LOG_EPS = 1e-12
LL_EXCLUDED = ("energy_rel_detail", "near_zero_frac")
BASE_STATS = ("mean", "var", "std", "energy", "log_energy", "energy_rel", "energy_rel_detail", "abs_mean",
              "max_abs", "skew", "kurtosis", "hist_entropy", "near_zero_frac")
DEFAULT_PERCENTILES = (1, 5, 25, 50, 75, 95, 99)

DEFINITIONS = {
    "mean": "mean coefficient (1/K) sum x",
    "var": "population variance (1/K) sum (x - mean)^2",
    "std": "sqrt(var)",
    "energy": "mean energy per coefficient (1/K) sum x^2",
    "log_energy": "log10(energy + 1e-12)",
    "energy_rel": "band energy / total channel energy (Parseval: = / sum of squared pixels)",
    "energy_rel_detail": "band energy / energy of LH+HL+HH",
    "abs_mean": "mean absolute coefficient (1/K) sum |x|",
    "max_abs": "max |x|",
    "skew": "biased third standardized moment",
    "kurtosis": "biased fourth standardized moment - 3 (excess)",
    "hist_entropy": "Shannon entropy (bits) of the fixed-bin coefficient histogram",
    "near_zero_frac": "fraction of |x| < near_zero_threshold",
    "iqr": "p75 - p25",
}


@dataclass(frozen=True)
class HistSpec:
    bins: int = 128
    detail_range: float = 64.0             # uint8 units
    ll_range: tuple[float, float] = (0.0, 510.0)
    scale: float = 1.0                     # 1/255 when coefficients are computed on [0, 1] input

    @classmethod
    def from_settings(cls, s: dict) -> "HistSpec":
        return cls(int(s["hist_bins"]), float(s["detail_hist_range"]), (0.0, 510.0),
                   1.0 / 255.0 if s["scale"] == "unit" else 1.0)

    def edges(self, band: str) -> np.ndarray:
        lo, hi = self.ll_range if band == "LL" else (-self.detail_range, self.detail_range)
        return np.linspace(lo * self.scale, hi * self.scale, self.bins + 1)


def feature_name(channel: str, band: str, stat: str) -> str:
    return f"wav_{channel}_{band}_{stat}"


def stat_names(percentiles=DEFAULT_PERCENTILES) -> list[str]:
    qs = sorted(set(int(q) for q in percentiles) | {25, 75})
    return list(BASE_STATS) + [f"p{q:02d}" for q in qs] + ["iqr"]


def feature_catalog(percentiles=DEFAULT_PERCENTILES) -> pd.DataFrame:
    """Every feature column with its channel, band, statistic and definition."""
    rows = []
    for ch in CHANNELS:
        for band in BANDS:
            for st in stat_names(percentiles):
                if band == "LL" and st in LL_EXCLUDED:
                    continue
                definition = DEFINITIONS.get(st, f"{st[1:]}th percentile of the coefficients")
                rows.append({"feature": feature_name(ch, band, st), "channel": ch, "band": band, "stat": st,
                             "definition": definition})
    return pd.DataFrame(rows)


def histograms(flat: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Fixed-edge histograms along the last axis; out-of-range values go to the end bins.

    flat: [..., K] -> counts [..., bins] int32 (vectorised with one bincount)."""
    bins = len(edges) - 1
    lead = flat.shape[:-1]
    m = int(np.prod(lead)) if lead else 1
    idx = np.clip(np.searchsorted(edges, flat.reshape(m, -1), side="right") - 1, 0, bins - 1)
    idx += (np.arange(m) * bins)[:, None]
    counts = np.bincount(idx.ravel(), minlength=m * bins)
    return counts.reshape(*lead, bins).astype(np.int32)


def entropy_bits(counts: np.ndarray) -> np.ndarray:
    total = counts.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(total > 0, counts / total, 0.0)
        logp = np.where(p > 0, np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -(p * logp).sum(axis=-1)


def band_features(coef: np.ndarray, spec: HistSpec, percentiles=DEFAULT_PERCENTILES,
                  near_zero_threshold: float = 1.0) -> tuple[pd.DataFrame, np.ndarray]:
    """coef [N, 3, 4, h, w] -> (features DataFrame [N, F], histograms [N, 3, 4, bins] int32)."""
    coef = np.asarray(coef, dtype=np.float64)
    if coef.ndim != 5 or coef.shape[1:3] != (3, 4):
        raise ValueError(f"expected [N, 3, 4, h, w] coefficients, got {coef.shape}")
    n = coef.shape[0]
    flat = coef.reshape(n, 3, 4, -1)
    k = flat.shape[-1]
    absf = np.abs(flat)

    total = np.einsum("ncbk,ncbk->ncb", flat, flat)          # sum of squares per band
    channel_total = total.sum(axis=-1, keepdims=True)        # = sum of squared pixels (Parseval)
    detail_total = total[..., 1:].sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        energy_rel = np.where(channel_total > 0, total / channel_total, np.nan)
        energy_rel_detail = np.where(detail_total > 0, total / detail_total, np.nan)
    energy = total / k
    mean = flat.mean(axis=-1)
    var = flat.var(axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # constant bands -> NaN moments
        skew = stats.skew(flat, axis=-1, bias=True)
        kurt = stats.kurtosis(flat, axis=-1, fisher=True, bias=True)
    qs = sorted(set(int(q) for q in percentiles) | {25, 75})
    pct = np.percentile(flat, qs, axis=-1)                   # [Q, N, 3, 4]

    hists = np.empty((n, 3, 4, spec.bins), dtype=np.int32)
    for b, band in enumerate(BANDS):
        hists[:, :, b] = histograms(flat[:, :, b], spec.edges(band))

    per_band = {
        "mean": mean, "var": var, "std": np.sqrt(var), "energy": energy, "log_energy": np.log10(energy + LOG_EPS),
        "energy_rel": energy_rel, "energy_rel_detail": energy_rel_detail, "abs_mean": absf.mean(axis=-1),
        "max_abs": absf.max(axis=-1), "skew": skew, "kurtosis": kurt, "hist_entropy": entropy_bits(hists),
        "near_zero_frac": (absf < near_zero_threshold * spec.scale).mean(axis=-1),
    }
    for q, arr in zip(qs, pct):
        per_band[f"p{q:02d}"] = arr
    per_band["iqr"] = pct[qs.index(75)] - pct[qs.index(25)]

    cols = {}
    for ci, ch in enumerate(CHANNELS):
        for bi, band in enumerate(BANDS):
            for st, arr in per_band.items():
                if band == "LL" and st in LL_EXCLUDED:
                    continue
                cols[feature_name(ch, band, st)] = arr[:, ci, bi]
    return pd.DataFrame(cols), hists
