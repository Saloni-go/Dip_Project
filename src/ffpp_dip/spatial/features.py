"""Per-crop spatial features at every pyramid scale.

Maps per channel c (default Y) and scale k:
  gauss<k>    Gaussian level G_k                      k = 0..n   (n = n_levels)
  lpyr<k>     Laplacian residual L_k = G_k - pyrUp(G_{k+1})   k = 0..n-1
  gradmag<k>  Sobel gradient magnitude of G_k        k = 0..n-1
  lapresp<k>  Laplacian operator response of G_k     k = 0..n-1
(see pyramid.py and gradients.py for the exact operators).

Statistics of a map x (after removing `stat_border` pixels at each side; K = remaining pixels):
  mean          (1/K) sum x_i
  var           (1/K) sum (x_i - mean)^2           population variance
  std           sqrt(var)
  abs_mean      (1/K) sum |x_i|
  energy        (1/K) sum x_i^2                    mean energy per pixel
  log_energy    log10(energy + 1e-12)
  rms           sqrt(energy)
  max_abs       max |x_i|
  skew          (1/K) sum ((x_i - mean)/std)^3
  kurtosis      (1/K) sum ((x_i - mean)/std)^4 - 3      excess kurtosis
  p01..p99, iqr percentiles (linear interpolation), iqr = p75 - p25
  hist_entropy  -sum_j p_j log2 p_j of a FIXED-range histogram (hist_bins bins; range per map type
                from spatial.hist_ranges, out-of-range values in the end bins); the counts are
                saved per crop in NPZ as hist_<map> [N, channels, levels, bins]
Extra for Laplacian residuals:
  energy_share  sum_i L_k,i^2 / sum_j sum_i L_j,i^2   share of all residual energy at scale k
Extra edge statistics for gradmag<k> (|grad| in Sobel units of 0-255 input):
  edge_density_t<T>  fraction of pixels with |grad| > T for each T in spatial.edge_thresholds
  edge_tail_mean     mean |grad| over pixels at or above the map's 90th percentile (strong edges)
  ori_*              orientation statistics (gradients.py)
Feature columns: sp_<channel>_<map><k>_<stat>, e.g. sp_Y_lpyr0_energy, sp_Y_gradmag2_edge_density_t32.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..wavelet.features import entropy_bits, histograms
from .gradients import gradient_magnitude, laplacian_response, orientation_statistics, sobel_xy
from .pyramid import gaussian_pyramid, laplacian_pyramid, to_channel

MAP_TYPES = ("gauss", "lpyr", "gradmag", "lapresp")
LOG_EPS = 1e-12
FEATURE_RE = re.compile(r"^sp_(?P<channel>[YRGB])_(?P<map>gauss|lpyr|gradmag|lapresp)(?P<level>\d+)_(?P<stat>.+)$")

DEFINITIONS = {
    "mean": "(1/K) sum x", "var": "(1/K) sum (x - mean)^2", "std": "sqrt(var)", "abs_mean": "(1/K) sum |x|",
    "energy": "(1/K) sum x^2", "log_energy": "log10(energy + 1e-12)", "rms": "sqrt(energy)", "max_abs": "max |x|",
    "skew": "third standardized moment (biased)", "kurtosis": "fourth standardized moment - 3 (biased)",
    "iqr": "p75 - p25", "hist_entropy": "Shannon entropy (bits) of the fixed-range histogram",
    "energy_share": "Laplacian residual energy at this scale / residual energy over all scales",
    "edge_tail_mean": "mean |grad| over pixels >= 90th percentile",
    "ori_entropy": "normalised entropy of the magnitude-weighted orientation histogram",
    "ori_dominant_frac": "largest orientation-bin share", "ori_axis_frac": "share of weight within 22.5 deg of 0/90 deg",
    "ori_coherence": "structure-tensor coherence sqrt((Jxx-Jyy)^2+4Jxy^2)/(Jxx+Jyy)",
}


@dataclass(frozen=True)
class SpatialSpec:
    channels: tuple
    n_levels: int
    sobel_ksize: int
    laplacian_ksize: int
    border: int
    bins: int
    ranges: dict
    edge_thresholds: tuple
    ori_bins: int
    ori_min_mag: float
    percentiles: tuple

    @classmethod
    def from_settings(cls, s: dict) -> "SpatialSpec":
        return cls(tuple(s["channels"]), int(s["n_levels"]), int(s["sobel_ksize"]), int(s["laplacian_ksize"]),
                   int(s["stat_border"]), int(s["hist_bins"]),
                   {k: (float(v[0]), float(v[1])) for k, v in s["hist_ranges"].items()},
                   tuple(float(t) for t in s["edge_thresholds"]), int(s["orientation_bins"]),
                   float(s["orientation_min_magnitude"]), tuple(int(q) for q in s["percentiles"]))

    def levels(self, map_type: str) -> int:
        return self.n_levels + 1 if map_type == "gauss" else self.n_levels

    def edges(self, map_type: str) -> np.ndarray:
        lo, hi = self.ranges[map_type]
        return np.linspace(lo, hi, self.bins + 1)


def feature_name(channel: str, map_type: str, level: int, stat: str) -> str:
    return f"sp_{channel}_{map_type}{int(level)}_{stat}"


def edge_stat_name(threshold: float) -> str:
    return f"edge_density_t{threshold:g}"


def parse_feature(name: str) -> dict | None:
    m = FEATURE_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["level"] = int(d["level"])
    return d


def catalog(columns) -> pd.DataFrame:
    rows = []
    for c in columns:
        p = parse_feature(c)
        if p:
            st = p["stat"]
            if st.startswith("p") and st[1:].isdigit():
                definition = f"{int(st[1:])}th percentile"
            elif st.startswith("edge_density_t"):
                definition = f"fraction of pixels with |grad| > {st.removeprefix('edge_density_t')}"
            elif st.startswith("ori_h"):
                definition = f"orientation bin {st[5:]} share (magnitude weighted)"
            else:
                definition = DEFINITIONS.get(st, "")
            rows.append({"feature": c, **p, "definition": definition})
    return pd.DataFrame(rows)


def crop_maps(crop: np.ndarray, channel: str, spec: SpatialSpec) -> dict[str, list[np.ndarray]]:
    """All maps of one crop and channel; lists are indexed by scale k."""
    gp = gaussian_pyramid(to_channel(crop, channel), spec.n_levels)
    lp = laplacian_pyramid(gp)
    out = {"gauss": [g.astype(np.float64) for g in gp], "lpyr": [lk.astype(np.float64) for lk in lp],
           "gx": [], "gy": [], "gradmag": [], "lapresp": []}
    for k in range(spec.n_levels):
        gx, gy = sobel_xy(gp[k], spec.sobel_ksize)
        out["gx"].append(gx)
        out["gy"].append(gy)
        out["gradmag"].append(gradient_magnitude(gx, gy))
        out["lapresp"].append(laplacian_response(gp[k], spec.laplacian_ksize))
    return out


def trim(x: np.ndarray, border: int) -> np.ndarray:
    """Drop `border` pixels on each side of [N, h, w] maps (skipped if the map would become tiny)."""
    h, w = x.shape[1:3]
    if border > 0 and h > 2 * border + 2 and w > 2 * border + 2:
        return x[:, border:h - border, border:w - border]
    return x


def map_statistics(x: np.ndarray, edges: np.ndarray, percentiles) -> tuple[dict, np.ndarray, np.ndarray]:
    """x [N, h, w] -> (stats dict of [N] arrays, histogram [N, bins], sum of squares [N])."""
    n = x.shape[0]
    flat = x.reshape(n, -1).astype(np.float64)
    k = flat.shape[1]
    sumsq = np.einsum("nk,nk->n", flat, flat)
    energy = sumsq / k
    var = flat.var(axis=1)
    absf = np.abs(flat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # constant maps -> NaN moments
        skew = stats.skew(flat, axis=1, bias=True)
        kurt = stats.kurtosis(flat, axis=1, fisher=True, bias=True)
    qs = sorted(set(int(q) for q in percentiles) | {25, 75})
    pct = np.percentile(flat, qs, axis=1)
    hist = histograms(flat, edges)
    d = {"mean": flat.mean(axis=1), "var": var, "std": np.sqrt(var), "abs_mean": absf.mean(axis=1), "energy": energy,
         "log_energy": np.log10(energy + LOG_EPS), "rms": np.sqrt(energy), "max_abs": absf.max(axis=1), "skew": skew,
         "kurtosis": kurt, "hist_entropy": entropy_bits(hist)}
    for q, a in zip(qs, pct):
        d[f"p{q:02d}"] = a
    d["iqr"] = pct[qs.index(75)] - pct[qs.index(25)]
    return d, hist, sumsq


def edge_statistics(mag: np.ndarray, thresholds) -> dict:
    n = mag.shape[0]
    flat = mag.reshape(n, -1)
    d = {edge_stat_name(t): (flat > t).mean(axis=1) for t in thresholds}
    q90 = np.percentile(flat, 90, axis=1, keepdims=True)
    strong = flat >= q90
    d["edge_tail_mean"] = (flat * strong).sum(axis=1) / np.maximum(strong.sum(axis=1), 1)
    return d


def spatial_features(crops: np.ndarray, spec: SpatialSpec, keep_maps: bool = False):
    """crops [N, H, W, 3] uint8 RGB -> (features DataFrame [N, F],
    histograms {"hist_<map>": [N, C, L, bins]}, maps {(map, k): |map| [N, h, w] float32} for channel 0)."""
    crops = np.asarray(crops)
    n = len(crops)
    cols: dict[str, np.ndarray] = {}
    hists = {m: np.zeros((n, len(spec.channels), spec.levels(m), spec.bins), dtype=np.int32) for m in MAP_TYPES}
    keep: dict[tuple[str, int], np.ndarray] = {}
    for ci, ch in enumerate(spec.channels):
        per = [crop_maps(c, ch, spec) for c in crops]
        lp_sumsq = []
        for m in MAP_TYPES:
            for k in range(spec.levels(m)):
                stack = np.stack([p[m][k] for p in per])
                t = trim(stack, spec.border)
                st, hist, sumsq = map_statistics(t, spec.edges(m), spec.percentiles)
                hists[m][:, ci, k] = hist
                if m == "lpyr":
                    lp_sumsq.append(sumsq)
                if m == "gradmag":
                    st.update(edge_statistics(t, spec.edge_thresholds))
                    gx = trim(np.stack([p["gx"][k] for p in per]), spec.border)
                    gy = trim(np.stack([p["gy"][k] for p in per]), spec.border)
                    st.update(orientation_statistics(gx, gy, spec.ori_bins, spec.ori_min_mag))
                for name, arr in st.items():
                    cols[feature_name(ch, m, k, name)] = arr
                if keep_maps and ci == 0 and m in ("lpyr", "gradmag"):
                    keep[(m, k)] = np.abs(stack).astype(np.float32)
        total = np.sum(lp_sumsq, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            for k, s in enumerate(lp_sumsq):
                cols[feature_name(ch, "lpyr", k, "energy_share")] = np.where(total > 0, s / total, np.nan)
    return pd.DataFrame(cols), {f"hist_{m}": h for m, h in hists.items()}, keep
