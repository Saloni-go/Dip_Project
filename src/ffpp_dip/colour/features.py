"""Per-crop colour statistics, raw channels and high-pass residuals, luma and chroma kept apart.

Maps for every configured channel c (raw value in 8-bit units, see spaces.py):
  raw  I^c                    the channel itself
  hp   R^c = I^c (*) K        high-pass residual (filters.py)
  hpc  circular hue residual  (only for H, only when colour.hue_mode = circular)
Statistics of a map x over the crop without `stat_border` pixels per side (K pixels):
  mean, var (population), std, skew, kurtosis (excess), p01..p99 (linear), iqr,
  hist_entropy  -sum p_j log2 p_j of a fixed-range histogram (colour.hist_bins bins over the
                channel's nominal range for raw maps, over [-hp_range, hp_range] for residuals;
                out-of-range values go to the end bins; counts saved in NPZ)
  for residual maps also:  abs_mean (1/K) sum |x|,  energy (1/K) sum x^2,  log_energy,
                           p_abs95 95th percentile of |x|
  for raw H (circular, angle t = 2 pi H / 180):
                circ_mean  angle of mean(e^{i t}) mapped back to [0, 180)
                circ_R     |mean(e^{i t})| (1 = single hue, 0 = uniform)
                circ_std   sqrt(-2 ln R) * 180 / (2 pi)
                (computed over pixels with S >= hue_min_saturation, where hue is defined;
                 hue_defined_frac = share of such pixels)
Within-crop dependence (raw maps, Pearson over pixels): corr_Cb_Cr, corr_a_b, corr_Y_Cr, corr_Y_Cb
(luma-chroma coupling) - only when both channels are configured.
Column names: col_<group>_<channel>_<map>_<stat>, group in {luma, chroma, rgb, cross},
e.g. col_chroma_Cb_hp_energy, col_luma_Y_raw_mean, col_cross_corr_Cb_Cr.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..wavelet.features import entropy_bits, histograms
from .filters import circular_hue_residual, highpass, trim
from .spaces import CHANNELS, extract_channels

LOG_EPS = 1e-12
CROSS_PAIRS = (("Cb", "Cr"), ("a", "b"), ("Y", "Cr"), ("Y", "Cb"))
FEATURE_RE = re.compile(r"^col_(?P<group>luma|chroma|rgb)_(?P<channel>[A-Za-z0-9]+)_(?P<map>raw|hp|hpc)_(?P<stat>.+)$")


@dataclass(frozen=True)
class ColourSpec:
    channels: tuple
    precision: str
    border: int
    bins: int
    hp_range: float
    percentiles: tuple
    hue_mode: str
    hue_min_s: float

    @classmethod
    def from_settings(cls, s: dict) -> "ColourSpec":
        chans = tuple(s["rgb_channels"]) + tuple(s["luminance_channels"]) + tuple(s["chrominance_channels"])
        return cls(tuple(dict.fromkeys(chans)), s["precision"], int(s["stat_border"]), int(s["hist_bins"]),
                   float(s["hp_hist_range"]), tuple(int(q) for q in s["percentiles"]), s["hue_mode"],
                   float(s["hue_min_saturation"]))

    def maps(self, channel: str) -> list[str]:
        m = ["raw", "hp"]
        if channel == "H" and self.hue_mode == "circular":
            m.append("hpc")
        return m

    def edges(self, channel: str, map_type: str) -> np.ndarray:
        info = CHANNELS[channel]
        lo, hi = (info.lo, info.hi) if map_type == "raw" else (-self.hp_range, self.hp_range)
        return np.linspace(lo, hi, self.bins + 1)


def feature_name(channel: str, map_type: str, stat: str) -> str:
    return f"col_{CHANNELS[channel].group}_{channel}_{map_type}_{stat}"


def parse_feature(name: str) -> dict | None:
    m = FEATURE_RE.match(name)
    return m.groupdict() if m else None


def _stats(flat: np.ndarray, edges: np.ndarray, percentiles, residual: bool) -> tuple[dict, np.ndarray]:
    var = flat.var(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # constant maps -> NaN moments
        skew = stats.skew(flat, axis=1, bias=True)
        kurt = stats.kurtosis(flat, axis=1, fisher=True, bias=True)
    qs = sorted(set(percentiles) | {25, 75})
    pct = np.percentile(flat, qs, axis=1)
    hist = histograms(flat, edges)
    d = {"mean": flat.mean(axis=1), "var": var, "std": np.sqrt(var), "skew": skew, "kurtosis": kurt,
         "hist_entropy": entropy_bits(hist)}
    for q, a in zip(qs, pct):
        d[f"p{q:02d}"] = a
    d["iqr"] = pct[qs.index(75)] - pct[qs.index(25)]
    if residual:
        a = np.abs(flat)
        e = (flat ** 2).mean(axis=1)
        d.update(abs_mean=a.mean(axis=1), energy=e, log_energy=np.log10(e + LOG_EPS),
                 p_abs95=np.percentile(a, 95, axis=1))
    return d, hist


def _circular_hue(h: np.ndarray, s: np.ndarray, min_s: float) -> dict:
    n = h.shape[0]
    out = {k: np.full(n, np.nan) for k in ("circ_mean", "circ_R", "circ_std", "hue_defined_frac")}
    for i in range(n):
        mask = s[i] >= min_s
        out["hue_defined_frac"][i] = mask.mean()
        if mask.sum() < 2:
            continue
        z = np.exp(1j * 2 * np.pi * h[i][mask] / 180.0).mean()
        R = float(np.abs(z))
        out["circ_mean"][i] = np.mod(np.angle(z), 2 * np.pi) * 180.0 / (2 * np.pi)
        out["circ_R"][i] = R
        out["circ_std"][i] = np.sqrt(-2 * np.log(max(R, 1e-300))) * 180.0 / (2 * np.pi)
    return out


def colour_maps(crops: np.ndarray, spec: ColourSpec) -> dict[str, dict[str, np.ndarray]]:
    """{channel: {map: [N, H, W] float64}} for all crops (full size, before border trimming)."""
    per = [extract_channels(c, spec.channels, spec.precision) for c in crops]
    out: dict[str, dict[str, np.ndarray]] = {}
    for ch in spec.channels:
        raw = np.stack([p[ch] for p in per])
        maps = {"raw": raw, "hp": np.stack([highpass(x) for x in raw])}
        if "hpc" in spec.maps(ch):
            maps["hpc"] = np.stack([circular_hue_residual(x) for x in raw])
        out[ch] = maps
    return out


def colour_features(crops: np.ndarray, spec: ColourSpec, keep_maps=()) -> tuple[pd.DataFrame, dict, dict]:
    """crops [N, H, W, 3] uint8 RGB -> (features [N, F], histograms {"hist_<ch>_<map>": [N, bins]},
    kept |residual| maps {channel: [N, H, W] float32} for channels in keep_maps)."""
    crops = np.asarray(crops)
    maps = colour_maps(crops, spec)
    n = len(crops)
    cols: dict[str, np.ndarray] = {}
    hists: dict[str, np.ndarray] = {}
    kept: dict[str, np.ndarray] = {}
    for ch, mm in maps.items():
        for m, arr in mm.items():
            flat = trim(arr, spec.border).reshape(n, -1)
            st, h = _stats(flat, spec.edges(ch, m), spec.percentiles, residual=(m != "raw"))
            hists[f"hist_{ch}_{m}"] = h
            for k, v in st.items():
                cols[feature_name(ch, m, k)] = v
        if ch == "H" and "S" in maps:
            hue = _circular_hue(trim(mm["raw"], spec.border), trim(maps["S"]["raw"], spec.border), spec.hue_min_s)
            for k, v in hue.items():
                cols[feature_name("H", "raw", k)] = v
        if ch in keep_maps:
            kept[ch] = np.abs(mm["hp"]).astype(np.float32)
    for a, b in CROSS_PAIRS:
        if a in maps and b in maps:
            x = trim(maps[a]["raw"], spec.border).reshape(n, -1)
            y = trim(maps[b]["raw"], spec.border).reshape(n, -1)
            xc, yc = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
            den = np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
            with np.errstate(invalid="ignore", divide="ignore"):
                cols[f"col_cross_corr_{a}_{b}"] = np.where(den > 0, (xc * yc).sum(1) / den, np.nan)
    return pd.DataFrame(cols), hists, kept


def catalog(columns) -> pd.DataFrame:
    rows = []
    for c in columns:
        p = parse_feature(c)
        if p:
            rows.append({"feature": c, **p})
        elif c.startswith("col_cross_"):
            rows.append({"feature": c, "group": "cross", "channel": c.removeprefix("col_cross_"), "map": "raw",
                         "stat": "corr"})
    return pd.DataFrame(rows)
