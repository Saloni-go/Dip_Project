"""Cross-manipulation comparison: are artifact patterns common to all four methods or specific?

Inputs: the evaluation run (effects.parquet: one row per family x feature x method x compression with
d_av_video, supported, mean_diff_video ...) and the integrated wide tables (for direct method-vs-method
tests). All four methods are made from the SAME original target videos, so methods can be compared on
the same video pairs.

Outputs (<run>/experiments/cross_method/):
  commonality.csv         per (family, feature, compression): pattern class
                            common_all   supported for all methods, same sign
                            shared       supported for 2-3 methods, same sign
                            specific     supported for exactly one method
                            mixed_sign   supported for >= 2 methods with opposite signs
                            none         supported for no method
                          plus which methods and their d_av
  commonality_counts.csv  counts of the classes per (family, compression)
  method_similarity.csv   per (family, compression, method pair): Spearman correlation of the d_av
                          profiles over the family's features, and sign agreement among features
                          supported for at least one of the two methods
  pairwise_methods.csv    per (family, feature, compression, method A, method B): direct comparison of
                          the artefacts, E_t = D_t(A) - D_t(B) over target videos present for both
                          (D_t = mean fake - real per video; equals fake_A - fake_B on matched frames),
                          exact/MC sign-flip p, BH within (family, compression, pair), d_z of E_t
  family_method_summary.csv  per (family, compression, method): n supported, median and 90th pct |d_av|
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from ..evaluation.heterogeneity import video_differences
from ..evaluation.inference import sign_flip_pvalue
from ..evaluation.integrate import paired_frames
from ..stats.effects import bh_fdr


def commonality(effects: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fam, feat, comp), g in effects.groupby(["family", "feature", "compression"], observed=True):
        sup = g[g["supported"].astype(bool)]
        signs = set(np.sign(sup["mean_diff_video"]).dropna())
        n = len(sup)
        if n == 0:
            cls = "none"
        elif len(signs) > 1:
            cls = "mixed_sign"
        elif n == g["method"].nunique():
            cls = "common_all"
        elif n == 1:
            cls = "specific"
        else:
            cls = "shared"
        row = {"family": fam, "feature": feat, "compression": comp, "pattern": cls, "n_supported": n,
               "methods_supported": ";".join(sorted(sup["method"]))}
        for m, v in zip(g["method"], g["d_av_video"]):
            row[f"d_av_{m}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def method_similarity(effects: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fam, comp), g in effects.groupby(["family", "compression"], observed=True):
        piv = g.pivot_table(index="feature", columns="method", values="d_av_video", observed=True)
        sup = g.pivot_table(index="feature", columns="method", values="supported", aggfunc="max", observed=True)
        md = g.pivot_table(index="feature", columns="method", values="mean_diff_video", observed=True)
        for a, b in itertools.combinations(sorted(piv.columns), 2):
            x = piv[[a, b]].dropna()
            rho = float(stats.spearmanr(x[a], x[b]).statistic) if len(x) > 2 else np.nan
            either = sup[[a, b]].fillna(False).astype(bool).any(axis=1)
            s = md.loc[either[either].index, [a, b]].dropna()
            agree = float((np.sign(s[a]) == np.sign(s[b])).mean()) if len(s) else np.nan
            rows.append({"family": fam, "compression": comp, "method_a": a, "method_b": b, "n_features": len(x),
                         "spearman_d_av": rho, "n_supported_either": int(either.sum()), "sign_agreement": agree})
    return pd.DataFrame(rows)


def pairwise_methods(wide: pd.DataFrame, features: list[str], family: str, compression: str, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(int(cfg["seed"]))
    w = wide[wide["compression"] == compression]
    methods = sorted(w.loc[w["role"] == "manipulated", "method"].dropna().unique())
    D = {m: video_differences(paired_frames(wide, features, m, compression), features) for m in methods}
    rows = []
    for a, b in itertools.combinations(methods, 2):
        common = sorted(set(D[a].index) & set(D[b].index))
        part = []
        for f in features:
            E = (D[a].loc[common, f] - D[b].loc[common, f]).dropna().to_numpy()
            if len(E) < 2:
                continue
            p, _ = sign_flip_pvalue(E, int(cfg["n_permutations"]), int(cfg["exact_max"]), rng)
            sd = E.std(ddof=1)
            part.append({"family": family, "feature": f, "compression": compression, "method_a": a, "method_b": b,
                         "n_videos": len(E), "mean_diff_a_minus_b": float(E.mean()),
                         "d_z": float(E.mean() / sd) if sd > 0 else np.nan, "p_signflip": p})
        if part:
            df = pd.DataFrame(part)
            df["q_bh"] = bh_fdr(df["p_signflip"].to_numpy())
            rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def family_method_summary(effects: pd.DataFrame) -> pd.DataFrame:
    g = effects.groupby(["family", "compression", "method"], observed=True)
    return pd.DataFrame({"n_features": g.size(), "n_supported": g["supported"].sum(),
                         "median_abs_d_av": g["d_av_video"].apply(lambda s: s.abs().median()),
                         "p90_abs_d_av": g["d_av_video"].apply(lambda s: s.abs().quantile(0.9))}).reset_index()
