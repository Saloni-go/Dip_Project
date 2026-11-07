"""Real vs. manipulated comparison of spatial features (matched match_key pairs).

Outputs (<outputs.dir>/spatial/comparison/):
  comparison_frame.csv / comparison_video.csv
        per (method, feature): effect sizes, distances, tests, BH-FDR (stats/effects.py),
        joined with channel / map / level / stat parsed from the feature name
  scale_profile.csv
        per (method, channel, map in lpyr/gradmag/lapresp, scale k): paired log2(E_fake/E_real)
        (median, IQR, share of pairs with higher fake energy), d_z of the energy feature and,
        for gradmag, the mean change in edge density -> at which scales manipulation alters
        edges and local structure most
  top_features.csv, summary.json
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..analysis.runner import branch_dir, load_features
from ..stats.effects import compare_table
from ..stats.paired import paired_table
from ..utils.io import atomic_write_df, atomic_write_json
from .features import catalog, edge_stat_name, feature_name

log = logging.getLogger(__name__)
EPS = 1e-12
PROFILE_MAPS = ("lpyr", "gradmag", "lapresp")


def feature_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if c.startswith("sp_")]


def scale_profile(paired: pd.DataFrame, comp: pd.DataFrame, channels, n_levels: int, edge_threshold: float) -> pd.DataFrame:
    ci = comp.set_index(["method", "feature"]) if len(comp) else None
    rows = []
    for method, g in paired.groupby("method", sort=True):
        for ch in channels:
            for m in PROFILE_MAPS:
                for k in range(n_levels):
                    f = feature_name(ch, m, k, "energy")
                    if f"{f}__fake" not in g.columns:
                        continue
                    r = np.log2((g[f"{f}__fake"] + EPS) / (g[f"{f}__real"] + EPS)).dropna().to_numpy()
                    if not len(r):
                        continue
                    row = {"method": method, "channel": ch, "map": m, "level": k, "n": len(r),
                           "median_log2_energy_ratio": float(np.median(r)), "q25": float(np.percentile(r, 25)),
                           "q75": float(np.percentile(r, 75)), "frac_fake_higher": float((r > 0).mean()),
                           "d_z_energy": float(ci.loc[(method, f), "d_z"]) if ci is not None and (method, f) in ci.index
                           else np.nan}
                    if m == "gradmag":
                        e = feature_name(ch, m, k, edge_stat_name(edge_threshold))
                        if f"{e}__fake" in g.columns:
                            row["mean_edge_density_change"] = float((g[f"{e}__fake"] - g[f"{e}__real"]).mean())
                    rows.append(row)
    return pd.DataFrame(rows)


def run_compare(cfg: dict) -> dict[str, pd.DataFrame]:
    sp = cfg["spatial"]
    c = sp["compare"]
    feats = load_features(cfg, "spatial")
    cols = feature_columns(feats)
    out = branch_dir(cfg, "spatial") / "comparison"
    cat = catalog(cols).set_index("feature")[["channel", "map", "level", "stat"]]
    results: dict[str, pd.DataFrame] = {}
    for level in c["levels"]:
        paired = paired_table(feats, cols, level)
        comp = compare_table(paired, cols, ("method",), float(c["fdr_alpha"])).join(cat, on="feature")
        atomic_write_df(comp, out / f"comparison_{level}.csv")
        results[level] = comp
        log.info("spatial compare (%s): %d pairs, %d tests, %d significant", level, len(paired), len(comp),
                 int(comp["significant"].sum()) if len(comp) else 0)
    if "frame" in results:
        frame_pairs = paired_table(feats, cols, "frame")
        prof = scale_profile(frame_pairs, results["frame"], sp["channels"], int(sp["n_levels"]),
                             float(sp["edge_thresholds"][0]))
        atomic_write_df(prof, out / "scale_profile.csv")
        results["scale_profile"] = prof
        top = results["frame"][results["frame"]["rank_in_group"] <= int(c["top_k"])]
        top = top[["method", "feature", "channel", "map", "level", "stat", "n", "mean_real", "mean_fake", "d_z",
                   "cliffs_delta", "wasserstein_norm", "q_wilcoxon", "rank_in_group"]]
        if "video" in results:
            v = results["video"][["method", "feature", "d_z", "q_wilcoxon", "n"]].rename(
                columns={"d_z": "d_z_video", "q_wilcoxon": "q_wilcoxon_video", "n": "n_videos"})
            top = top.merge(v, on=["method", "feature"], how="left")
        atomic_write_df(top, out / "top_features.csv")
        results["top"] = top
    atomic_write_json({
        "levels": list(c["levels"]), "n_features": len(cols), "channels": list(sp["channels"]),
        "n_scales": int(sp["n_levels"]),
        "significant_per_method": {lvl: {m: int(g["significant"].sum()) for m, g in results[lvl].groupby("method")}
                                   for lvl in c["levels"] if lvl in results},
        "fdr_alpha": float(c["fdr_alpha"]),
        "note": "descriptive real-vs-fake comparison of classical spatial features; MLPN itself is not reproduced",
    }, out / "summary.json")
    return results
