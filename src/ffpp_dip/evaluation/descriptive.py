"""Descriptive statistics per (family, feature, compression, category) at two levels.

level "frame": all crops of the category (n_frames, plus n_videos for context)
level "video": one value per video = mean over its sampled crops (the units used for inference)
Columns: n, n_videos, mean, median, var (ddof=1), std, iqr, q05, q25, q75, q95, min, max, skew,
excess kurtosis (bias-corrected when n >= 4), mad (median absolute deviation), cv (std/|mean|).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats


def summarize(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {"n": 0}
    q05, q25, q50, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sk = float(stats.skew(v, bias=n < 3)) if n >= 3 else np.nan
        ku = float(stats.kurtosis(v, bias=n < 4)) if n >= 4 else np.nan
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else np.nan
    return {"n": n, "mean": mean, "median": float(q50), "var": sd ** 2 if n > 1 else np.nan, "std": sd,
            "iqr": float(q75 - q25), "q05": float(q05), "q25": float(q25), "q75": float(q75), "q95": float(q95),
            "min": float(v.min()), "max": float(v.max()), "skew": sk, "kurtosis": ku,
            "mad": float(np.median(np.abs(v - q50))), "cv": sd / abs(mean) if n > 1 and mean != 0 else np.nan}


def video_means(wide: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    keys = ["video_id", "pair_video", "category", "compression", "target_id"]
    g = wide.groupby(keys, dropna=False, observed=True)
    out = g[features].mean()
    out["n_frames"] = g.size()
    return out.reset_index()


def descriptive_table(wide: pd.DataFrame, features: list[str], family: str) -> pd.DataFrame:
    rows = []
    vm = video_means(wide, features)
    for (comp, cat), g in wide.groupby(["compression", "category"], observed=True):
        gv = vm[(vm["compression"] == comp) & (vm["category"] == cat)]
        n_vid = int(g["video_id"].nunique())
        for f in features:
            for level, vals in (("frame", g[f].to_numpy()), ("video", gv[f].to_numpy())):
                rows.append({"family": family, "feature": f, "compression": comp, "category": cat, "level": level,
                             "n_videos": n_vid, **summarize(vals)})
    return pd.DataFrame(rows)
