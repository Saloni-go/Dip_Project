"""Structured, rule-based labels that support (not replace) interpretation.

Per (family, feature, method, compression) row of the effects table:
  magnitude      |d_av_video| < t1 negligible | < t2 small | < t3 medium | else large
                 (defaults 0.2 / 0.5 / 0.8 - conventional anchors, not validated for this data)
  supported      q (primary p, BH within family x method x compression) < alpha AND the cluster-
                 bootstrap CI of mean_diff_video excludes 0 AND n_videos >= min_videos
  overlap        "substantial" if ovl_frame >= ovl_high or 0.4 <= paired_auc_frame <= 0.6 (real and
                 fake values largely interleave); "partial" otherwise
  evidence_class strong       large & supported & overlap partial
                 moderate     (medium or large) & supported
                 weak         small & supported, or (medium or large) & not supported
                 negligible   otherwise
Per (family, feature, compression) over methods (feature_summary.csv):
  method_specific    supported for some methods but not others, or effect signs disagree
  consistent_across  supported for every method with the same sign
Per (family, feature, method) over compressions: compression_affected if the effect is attenuated
  below `attenuation_flag` of the c0 effect or changes sign.
Every output row carries `caution`: these labels describe distribution differences in the analysed
sample. They are not classifier performance, and a statistically supported difference with heavy
overlap is of little practical use for telling individual frames apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CAUTION = ("descriptive label of a distribution difference in this sample; not a measure of "
           "classification reliability; check overlap, n_videos and redundancy before use")


def label_rows(effects: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    t1, t2, t3 = cfg["magnitude_thresholds"]
    a = float(cfg["alpha"])
    e = effects.copy()
    absd = e["d_av_video"].abs()
    e["magnitude"] = np.select([absd < t1, absd < t2, absd < t3, absd >= t3], ["negligible", "small", "medium", "large"],
                               default="undefined")
    ci_excl = (e["mean_diff_video_ci_low"] > 0) | (e["mean_diff_video_ci_high"] < 0)
    e["supported"] = (e["q_bh_primary"] < a) & ci_excl & (e["n_videos"] >= int(cfg["min_videos"]))
    subst = (e["ovl_frame"] >= float(cfg["ovl_high"])) | e["paired_auc_frame"].between(0.4, 0.6)
    e["overlap"] = np.where(subst, "substantial", "partial")
    big = e["magnitude"].isin(["medium", "large"])
    e["evidence_class"] = np.select(
        [(e["magnitude"] == "large") & e["supported"] & ~subst, big & e["supported"],
         ((e["magnitude"] == "small") & e["supported"]) | (big & ~e["supported"])],
        ["strong", "moderate", "weak"], default="negligible")
    e["direction"] = np.sign(e["mean_diff_video"]).map({1.0: "higher_in_fake", -1.0: "lower_in_fake", 0.0: "none"})
    e["caution"] = CAUTION
    return e


def feature_summary(labelled: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rank = {"strong": 3, "moderate": 2, "weak": 1, "negligible": 0}
    for (fam, feat, comp), g in labelled.groupby(["family", "feature", "compression"], observed=True):
        sup = g[g["supported"]]
        signs = set(np.sign(sup["mean_diff_video"].dropna()))
        rows.append({
            "family": fam, "feature": feat, "compression": comp, "n_methods": len(g),
            "n_supported": int(len(sup)), "methods_supported": ";".join(sorted(sup["method"])),
            "best_class": max(g["evidence_class"], key=lambda c: rank.get(c, -1)),
            "max_abs_d_av": float(g["d_av_video"].abs().max()), "median_abs_d_av": float(g["d_av_video"].abs().median()),
            "min_ovl": float(g["ovl_frame"].min()),
            "method_specific": bool(0 < len(sup) < len(g) or len(signs) > 1),
            "consistent_across": bool(len(sup) == len(g) and len(signs) == 1),
            "caution": CAUTION})
    return pd.DataFrame(rows).sort_values(["compression", "max_abs_d_av"], ascending=[True, False])


def compression_flags(comp_table: pd.DataFrame, attenuation_flag: float) -> pd.DataFrame:
    if comp_table.empty:
        return comp_table
    t = comp_table.copy()
    att = [c for c in t.columns if c.startswith("attenuation_")]
    flip = [c for c in t.columns if c.startswith("sign_flip_")]
    t["compression_affected"] = (t[att].lt(attenuation_flag).any(axis=1) if att else False) | \
                                (t[flip].eq(1).any(axis=1) if flip else False)
    return t


def redundancy_groups(values: pd.DataFrame, threshold: float) -> pd.Series:
    """Greedy grouping of features whose |Spearman rho| >= threshold (computed on the given rows)."""
    corr = values.rank().corr().abs()
    group, gid = {}, 0
    for f in corr.columns:
        if f in group:
            continue
        members = [g for g in corr.columns if g not in group and corr.loc[f, g] >= threshold]
        for g in members:
            group[g] = gid
        gid += 1
    return pd.Series(group, name="redundancy_group")
