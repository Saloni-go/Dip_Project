"""Does a feature's real-vs-fake difference depend on the manipulation method or on compression?

Method heterogeneity, per (family, feature, compression), on video pairs present for every method:
  friedman_p        Friedman test of the per-video differences D_t across methods (blocks = target
                    videos, >= 3 methods, >= 2 complete blocks)
  d_av_min/max/range  spread of the video-level effect size over methods
  sign_agreement    1 if all methods' mean differences share the same sign
  n_methods_supported number of methods whose primary test is supported (see interpret.py)

Compression sensitivity, per (family, feature, method) when >= 2 compression levels exist:
  d_av_<c>          effect size at each compression
  attenuation_<c>   |d_av_<c>| / |d_av_<reference>|  (reference = least compressed level present)
  sign_flip_<c>     sign of the effect differs from the reference
  p_change_<c>      Wilcoxon signed-rank test of D_t(c) - D_t(reference) over target videos present at
                    both levels (do the paired differences change with compression?)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

COMPRESSION_ORDER = ["c0", "c23", "c40"]


def video_differences(paired: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per video pair: D_t = mean over matched frames of (fake - real)."""
    d = pd.DataFrame({f: paired[f"{f}__fake"] - paired[f"{f}__real"] for f in features})
    d["target_id"] = paired["target_id"].to_numpy()
    return d.groupby("target_id").mean()


def method_heterogeneity(D_by_method: dict[str, pd.DataFrame], effects: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    methods = sorted(D_by_method)
    rows = []
    common = None
    for m in methods:
        idx = set(D_by_method[m].index)
        common = idx if common is None else common & idx
    common = sorted(common or [])
    eff = effects.set_index(["method", "feature"])
    for f in features:
        row = {"feature": f, "n_methods": len(methods), "n_common_videos": len(common)}
        if len(methods) >= 3 and len(common) >= 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    row["friedman_p"] = float(stats.friedmanchisquare(*[D_by_method[m].loc[common, f].to_numpy() for m in methods]).pvalue)
                except ValueError:
                    row["friedman_p"] = np.nan
        dav = [eff.loc[(m, f), "d_av_video"] for m in methods if (m, f) in eff.index]
        md = [eff.loc[(m, f), "mean_diff_video"] for m in methods if (m, f) in eff.index]
        finite_dav = np.asarray(dav, dtype=float)
        finite_dav = finite_dav[np.isfinite(finite_dav)]
        if len(finite_dav):
            row.update(d_av_min=float(np.min(finite_dav)), d_av_max=float(np.max(finite_dav)),
                       d_av_range=float(np.max(finite_dav) - np.min(finite_dav)),
                       sign_agreement=float(len({np.sign(x) for x in md if np.isfinite(x) and x != 0}) <= 1))
        elif dav:
            # Tiny smoke runs can have no finite video-level effect sizes.
            row.update(d_av_min=np.nan, d_av_max=np.nan, d_av_range=np.nan, sign_agreement=np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def compression_sensitivity(D: dict[tuple[str, str], pd.DataFrame], effects: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """D[(method, compression)] -> video differences; effects has method, compression, feature, d_av_video."""
    comps = [c for c in COMPRESSION_ORDER if c in set(effects["compression"])]
    if len(comps) < 2:
        return pd.DataFrame()
    ref = comps[0]
    eff = effects.set_index(["method", "compression", "feature"])
    rows = []
    for m in sorted(effects["method"].unique()):
        for f in features:
            if (m, ref, f) not in eff.index:
                continue
            row = {"method": m, "feature": f, "reference": ref}
            d_ref = eff.loc[(m, ref, f), "d_av_video"]
            row[f"d_av_{ref}"] = d_ref
            for c in comps[1:]:
                if (m, c, f) not in eff.index:
                    continue
                d_c = eff.loc[(m, c, f), "d_av_video"]
                row[f"d_av_{c}"] = d_c
                row[f"attenuation_{c}"] = abs(d_c) / abs(d_ref) if d_ref and np.isfinite(d_ref) else np.nan
                row[f"sign_flip_{c}"] = float(np.sign(d_c) != np.sign(d_ref)) if np.isfinite(d_c) and np.isfinite(d_ref) else np.nan
                a, b = D.get((m, ref)), D.get((m, c))
                if a is not None and b is not None:
                    common = sorted(set(a.index) & set(b.index))
                    diff = (b.loc[common, f] - a.loc[common, f]).dropna().to_numpy()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        row[f"p_change_{c}"] = float(stats.wilcoxon(diff).pvalue) if len(diff) >= 3 and not np.allclose(diff, 0) else np.nan
                    row[f"n_videos_{c}"] = len(diff)
            rows.append(row)
    return pd.DataFrame(rows)
