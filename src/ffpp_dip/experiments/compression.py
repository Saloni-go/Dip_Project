"""Compression experiments: how do features and real-vs-fake differences change from c0 to c23 / c40?

Matching across levels: a crop is identified across compression copies by
    xc_key = <category>/<target>[_<source>]/<frame_index>
(video file stem and frame index are identical across levels in FF++; frame indices are aligned by the
sampling manifest). Only xc_keys present at the reference level and at the compared level are used;
everything else is recorded in the limitations ledger (controls.py).

Outputs (<run>/experiments/compression/):
  feature_shift.csv      per (family, feature, category, level): what compression does to the feature
                         itself (real and each fake separately), on matched crops:
                           mean_shift_video   mean over videos of mean_j (x_level - x_ref)
                           shift_std          mean_shift_video / between-video sd at the reference level
                           p_signflip         exact/MC sign-flip test of the per-video shifts
                           spearman           rank correlation of x_ref and x_level over crops
                           ccc                Lin's concordance correlation coefficient over crops
                                              2 cov / (var_ref + var_level + (mean_ref - mean_level)^2)
  signal_retention.csv   per (family, feature, method, level): real-vs-fake effect (d_av_video from the
                         evaluation run) at ref and level, retention = d_av_level / d_av_ref (signed),
                         supported at each level, p of the change of D_t (evaluation compression table)
  stability_classes.csv  per (family, feature, method, level):
                           stable_retained     ccc_real >= ccc_stable and supported at both levels, same sign,
                                               retention >= retained_min
                           retained_unstable   signal retained (as above) but ccc_real < ccc_stable
                           signal_lost         supported at ref, not supported at level or retention < retained_min
                           sign_flipped        supported at both levels with opposite signs
                           emerges             not supported at ref, supported at level (likely a coding
                                               interaction - interpret with care)
                           no_signal           supported at neither level
                         and compression_sensitive = ccc_real < ccc_stable or |shift_std_real| >= shift_large
None of these outputs measures generalisation of a detector across compression.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..evaluation.inference import sign_flip_pvalue


def xc_keys(wide: pd.DataFrame) -> pd.Series:
    src = wide["source_id"].astype("string").fillna("")
    stem = wide["target_id"].astype(str) + np.where(src != "", "_" + src, "")
    return wide["category"].astype(str) + "/" + stem + "/" + wide["frame_index"].astype(int).astype(str)


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    k = np.isfinite(x) & np.isfinite(y)
    x, y = x[k], y[k]
    if len(x) < 3:
        return np.nan
    vx, vy = x.var(), y.var()
    cov = np.mean((x - x.mean()) * (y - y.mean()))
    den = vx + vy + (x.mean() - y.mean()) ** 2
    return float(2 * cov / den) if den > 0 else np.nan


def matched_levels(wide: pd.DataFrame, features: list[str], ref: str, level: str) -> pd.DataFrame:
    w = wide.assign(xc_key=xc_keys(wide))
    a = w[w["compression"] == ref].drop_duplicates("xc_key").set_index("xc_key")
    b = w[w["compression"] == level].drop_duplicates("xc_key").set_index("xc_key")
    common = a.index.intersection(b.index)
    out = a.loc[common, ["category", "target_id", "video_id"] + features].rename(columns={f: f"{f}__ref" for f in features})
    out = out.join(b.loc[common, features].rename(columns={f: f"{f}__lvl" for f in features}))
    return out.reset_index()


def feature_shift(wide: pd.DataFrame, features: list[str], family: str, ref: str, levels, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(int(cfg["seed"]))
    rows = []
    for lvl in levels:
        if lvl == ref:
            continue
        m = matched_levels(wide, features, ref, lvl)
        for cat, g in m.groupby("category"):
            for f in features:
                x, y = g[f"{f}__ref"].to_numpy(float), g[f"{f}__lvl"].to_numpy(float)
                per = pd.DataFrame({"t": g["target_id"].to_numpy(), "d": y - x, "x": x}).dropna()
                if per["t"].nunique() < 2:
                    continue
                vm = per.groupby("t").mean()
                sd_ref = vm["x"].std(ddof=1)
                p, _ = sign_flip_pvalue(vm["d"].to_numpy(), int(cfg["n_permutations"]), int(cfg["exact_max"]), rng)
                k = np.isfinite(x) & np.isfinite(y)
                rows.append({"family": family, "feature": f, "category": cat, "level": lvl, "reference": ref,
                             "n_crops": int(k.sum()), "n_videos": int(len(vm)),
                             "mean_shift_video": float(vm["d"].mean()),
                             "shift_std": float(vm["d"].mean() / sd_ref) if sd_ref > 0 else np.nan,
                             "p_signflip": p,
                             "spearman": float(stats.spearmanr(x[k], y[k]).statistic) if k.sum() > 2 else np.nan,
                             "ccc": ccc(x, y)})
    return pd.DataFrame(rows)


def signal_retention(effects: pd.DataFrame, comp_sens: pd.DataFrame, ref: str) -> pd.DataFrame:
    e = effects.set_index(["family", "feature", "method", "compression"])
    rows = []
    for (fam, feat, meth, comp) in e.index:
        if comp == ref or (fam, feat, meth, ref) not in e.index:
            continue
        r, l = e.loc[(fam, feat, meth, ref)], e.loc[(fam, feat, meth, comp)]
        rows.append({"family": fam, "feature": feat, "method": meth, "level": comp, "reference": ref,
                     "d_av_ref": r["d_av_video"], "d_av_level": l["d_av_video"],
                     "retention": l["d_av_video"] / r["d_av_video"] if r["d_av_video"] else np.nan,
                     "supported_ref": bool(r["supported"]), "supported_level": bool(l["supported"]),
                     "sign_ref": np.sign(r["mean_diff_video"]), "sign_level": np.sign(l["mean_diff_video"])})
    out = pd.DataFrame(rows)
    if len(out) and len(comp_sens):
        for lvl in out["level"].unique():
            col = f"p_change_{lvl}"
            if col in comp_sens.columns:
                ps = comp_sens.set_index(["family", "feature", "method"])[col]
                sel = out["level"] == lvl
                out.loc[sel, "p_change_D"] = [ps.get((f, ft, m), np.nan) for f, ft, m in
                                              out.loc[sel, ["family", "feature", "method"]].itertuples(index=False)]
    return out


def stability_classes(retention: pd.DataFrame, shift: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if retention.empty:
        return retention
    real = shift[shift["category"] == "original"].set_index(["family", "feature", "level"])[["ccc", "shift_std"]]
    t = retention.join(real.rename(columns={"ccc": "ccc_real", "shift_std": "shift_std_real"}),
                       on=["family", "feature", "level"])
    cs, rmin, big = float(cfg["ccc_stable"]), float(cfg["retained_min"]), float(cfg["shift_large"])
    same = t["sign_ref"] == t["sign_level"]
    retained = t["supported_ref"] & t["supported_level"] & same & (t["retention"] >= rmin)
    t["stability_class"] = np.select(
        [retained & (t["ccc_real"] >= cs), retained,
         t["supported_ref"] & t["supported_level"] & ~same,
         t["supported_ref"] & (~t["supported_level"] | (t["retention"] < rmin)),
         ~t["supported_ref"] & t["supported_level"]],
        ["stable_retained", "retained_unstable", "sign_flipped", "signal_lost", "emerges"], default="no_signal")
    t["compression_sensitive"] = (t["ccc_real"] < cs) | (t["shift_std_real"].abs() >= big)
    t["caution"] = "within-dataset comparison of effect sizes across FF++ compression copies; not detector generalisation"
    return t
