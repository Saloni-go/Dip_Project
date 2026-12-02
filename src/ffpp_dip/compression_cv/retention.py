"""Which families keep their predictive contribution under compression, next to the statistical signal retention.

Statistical side (Section II.6, read from the compression evaluation run; nothing is recomputed):
  effects.parquet          per (family, feature, method, level): supported, d_av_video, auc_frame
  stability_classes.csv    per (family, feature, method, level != c0): stable_retained / retained_unstable /
                           signal_lost / sign_flipped / emerges / no_signal
  -> per (method, family, level): number of supported features, median |d_av| of the supported ones, the largest
     |unpaired AUC - 0.5|, and for c23 / c40 the share of the c0-supported differences that are retained
     (stable_retained + retained_unstable) = "statistical retention".

Predictive side (this run, within level, own task):
  alone      held-out AUC of the family alone (LR)                   - information the family carries by itself
  lofo       AUC(all four) - AUC(all but the family) (LR and GBM)     - information no other family carries
  perm       grouped permutation importance of the family (LR, GBM)   - how much the fitted model relies on it
  -> "predictive retention" at level L = (alone(L) - 0.5) / (alone(c0) - 0.5), and the same ratio for lofo and
     perm, defined only where the c0 value exceeds a small floor (a ratio of two near-zero numbers is noise).

Comparison: per (method, family, level) both retentions side by side with an agreement label (both kept / both
lost / kept statistically only / kept predictively only; threshold `keep_min`, default 0.5 as retained_min in
II.6), and Spearman correlations over the 16 method x family cells. Cross-sectional correlations (within a level)
between the number of supported features and the family-alone AUC are reported too.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

log = logging.getLogger(__name__)

RETAINED = ("stable_retained", "retained_unstable")


def statistical_cells(effects: pd.DataFrame, stability: pd.DataFrame | None, catalog: pd.DataFrame,
                      levels: list[str], ref: str = "c0") -> pd.DataFrame:
    feats = set(catalog["feature"])
    fam_of = dict(zip(catalog["feature"], catalog["family"]))
    e = effects[effects["feature"].isin(feats) & effects["compression"].isin(levels)].copy()
    e["family"] = e["feature"].map(fam_of)
    e["supported"] = e["supported"].astype(bool)
    e["abs_dav"] = e["d_av_video"].abs()
    e["abs_auc_dev"] = (e["auc_frame"] - 0.5).abs() if "auc_frame" in e else np.nan
    both = pd.concat([e, e.assign(family="all")], ignore_index=True)
    g = both.groupby(["method", "family", "compression"])
    out = g.agg(n_features=("feature", "size"), n_supported=("supported", "sum"),
                max_abs_auc_dev=("abs_auc_dev", "max")).reset_index()
    med = both[both["supported"]].groupby(["method", "family", "compression"])["abs_dav"].median().rename(
        "median_abs_dav_supported")
    out = out.join(med, on=["method", "family", "compression"]).rename(columns={"compression": "level"})
    if stability is not None and len(stability):
        s = stability[stability["feature"].isin(feats) & stability["level"].isin(levels)].copy()
        s["family"] = s["feature"].map(fam_of)
        s = pd.concat([s, s.assign(family="all")], ignore_index=True)
        cnt = s.groupby(["method", "family", "level", "stability_class"]).size().unstack(fill_value=0)
        for c in ("stable_retained", "retained_unstable", "signal_lost", "sign_flipped", "emerges"):
            if c not in cnt:
                cnt[c] = 0
        cnt["n_supported_ref"] = s[s["supported_ref"].astype(bool)].groupby(["method", "family", "level"]).size()
        cnt["n_supported_ref"] = cnt["n_supported_ref"].fillna(0).astype(int)
        cnt["n_retained"] = cnt[list(RETAINED)].sum(axis=1)
        cnt["stat_retention"] = np.where(cnt["n_supported_ref"] > 0, cnt["n_retained"] / cnt["n_supported_ref"].clip(lower=1),
                                         np.nan)
        cnt = cnt[["n_supported_ref", "stable_retained", "retained_unstable", "signal_lost", "sign_flipped", "emerges",
                   "n_retained", "stat_retention"]].reset_index()
        out = out.merge(cnt, on=["method", "family", "level"], how="left")
    ref_dav = out[out["level"] == ref].set_index(["method", "family"])["median_abs_dav_supported"]
    out["dav_ratio_vs_ref"] = out["median_abs_dav_supported"] / out.set_index(["method", "family"]).index.map(ref_dav)
    return out


def predictive_cells(within: pd.DataFrame, lofo: pd.DataFrame, imp: pd.DataFrame | None, families: list[str],
                     metric: str = "frame_auc") -> pd.DataFrame:
    """within = own-task within-level summary (task, level, fset, model, <metric>_mean, ...)."""
    rows = []
    for (task, level), w in within.groupby(["task", "level"]):
        def val(fset, model):
            r = w[(w["fset"] == fset) & (w["model"] == model)]
            return r[f"{metric}_mean"].iloc[0] if len(r) else np.nan
        for fam in families + ["all"]:
            rec = {"method": task, "family": fam, "level": level,
                   "alone_lr": val(fam, "lr"), "alone_gbm": val(fam, "gbm"),
                   "single_best": val("single_best", "single")}
            if fam != "all":
                lo = lofo[(lofo["task"] == task) & (lofo["level"] == level) & (lofo["family"] == fam)
                          & (lofo["metric"] == metric)]
                for model in ("lr", "gbm"):
                    d = lo[lo["model"] == model]["drop_without_mean"]
                    rec[f"lofo_{model}"] = d.iloc[0] if len(d) else np.nan
                if imp is not None and len(imp):
                    col = "drop_frame_auc_mean" if metric == "frame_auc" else "drop_video_auc_mean"
                    ii = imp[(imp["task"] == task) & (imp["level"] == level) & (imp["group"] == fam)]
                    for model in ("lr", "gbm"):
                        d = ii[ii["model"] == model][col]
                        rec[f"perm_{model}"] = d.iloc[0] if len(d) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def compare(stat: pd.DataFrame, pred: pd.DataFrame, ref: str = "c0", keep_min: float = 0.5,
            alone_floor: float = 0.02, drop_floor: float = 0.01) -> pd.DataFrame:
    t = pred.merge(stat, on=["method", "family", "level"], how="left")
    base = t[t["level"] == ref].set_index(["method", "family"])
    idx = t.set_index(["method", "family"]).index

    def ratio(col, floor, centre):
        b = idx.map(base[col]).to_numpy(float) - centre
        v = t[col].to_numpy(float) - centre
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(b > floor, v / b, np.nan)

    t["pred_retention_alone"] = ratio("alone_lr", alone_floor, 0.5)
    for c in ("lofo_lr", "lofo_gbm", "perm_lr", "perm_gbm"):
        if c in t:
            t[f"pred_retention_{c}"] = ratio(c, drop_floor, 0.0)
    t = t[t["level"] != ref].copy()
    s_keep = t["stat_retention"] >= keep_min if "stat_retention" in t else pd.Series(False, index=t.index)
    p_keep = t["pred_retention_alone"] >= keep_min
    defined = t["pred_retention_alone"].notna() & (t["stat_retention"].notna() if "stat_retention" in t else False)
    t["agreement"] = np.select([~defined, s_keep & p_keep, ~s_keep & ~p_keep, s_keep & ~p_keep],
                               ["undefined (no c0 signal)", "both kept", "both lost", "statistics only"],
                               default="predictive only")
    return t


def correlations(cmp: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fam = cmp[cmp["family"] != "all"]
    for level, g in fam.groupby("level"):
        for pcol in [c for c in g.columns if c.startswith("pred_retention_")]:
            d = g[["stat_retention", pcol]].dropna() if "stat_retention" in g else pd.DataFrame()
            if len(d) >= 4 and d.nunique().min() > 1:
                r = spearmanr(d["stat_retention"], d[pcol])
                rows.append({"kind": "retention", "level": level, "x": "stat_retention", "y": pcol, "n_cells": len(d),
                             "spearman": r.statistic, "p": r.pvalue})
    c = cells[cells["family"] != "all"]
    for level, g in c.groupby("level"):
        for x, ycol in (("n_supported", "alone_lr"), ("median_abs_dav_supported", "alone_lr"),
                        ("max_abs_auc_dev", "alone_lr"), ("n_supported", "lofo_lr"), ("n_supported", "perm_lr")):
            if x not in g or ycol not in g:
                continue
            d = g[[x, ycol]].dropna()
            if len(d) >= 4 and d.nunique().min() > 1:
                r = spearmanr(d[x], d[ycol])
                rows.append({"kind": "cross_section", "level": level, "x": x, "y": ycol, "n_cells": len(d),
                             "spearman": r.statistic, "p": r.pvalue})
    return pd.DataFrame(rows)


def load_statistics(effects_path: str | Path | None, stability_path: str | Path | None):
    eff = stab = None
    if effects_path and Path(effects_path).is_file():
        p = Path(effects_path)
        eff = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    else:
        log.warning("no effects table at %s - statistical comparison skipped", effects_path)
    if stability_path and Path(stability_path).is_file():
        stab = pd.read_csv(stability_path)
    else:
        log.warning("no stability classes at %s - retention shares not available", stability_path)
    return eff, stab
