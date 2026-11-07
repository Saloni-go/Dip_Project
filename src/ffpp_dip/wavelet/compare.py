"""Real vs. manipulated comparison of wavelet features (Deepfakes, Face2Face, FaceSwap,
NeuralTextures), using matched pairs: same target video, same frame index, same crop window.

Outputs (<outputs.dir>/wavelet/comparison/):
  comparison_frame.csv   per (method, feature): means, paired d_z, Cohen's d, Cliff's delta,
                         Wasserstein-1 (raw and / sd_real), Wilcoxon / t / KS / Mann-Whitney p,
                         BH-FDR q-values within method, rank by |d_z|
  comparison_video.csv   same after averaging frames per (method, target video) - conservative,
                         because frames of one video are not independent
  energy_log_ratio.csv   per (method, channel, band): distribution of log2(E_fake / E_real)
  top_features.csv       top-k features per method (frame level) with the video-level d_z beside
  summary.json
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..analysis.runner import branch_dir, load_features
from ..stats.effects import compare_table
from ..stats.paired import paired_table
from ..utils.io import atomic_write_df, atomic_write_json
from .features import feature_catalog, feature_name
from .transform import BANDS, CHANNELS

log = logging.getLogger(__name__)
EPS = 1e-12


def feature_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if c.startswith("wav_")]


def energy_log_ratios(paired_frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, g in paired_frame.groupby("method", sort=True):
        for ch in CHANNELS:
            for band in BANDS:
                col = feature_name(ch, band, "energy")
                r = np.log2((g[f"{col}__fake"] + EPS) / (g[f"{col}__real"] + EPS)).dropna().to_numpy()
                if not len(r):
                    continue
                rows.append({"method": method, "channel": ch, "band": band, "n": len(r),
                             "mean_log2_ratio": r.mean(), "median_log2_ratio": float(np.median(r)),
                             "q25": float(np.percentile(r, 25)), "q75": float(np.percentile(r, 75)),
                             "frac_fake_higher": float((r > 0).mean())})
    return pd.DataFrame(rows)


def run_compare(cfg: dict) -> dict[str, pd.DataFrame]:
    w = cfg["wavelet"]
    c = w["compare"]
    feats = load_features(cfg, "wavelet")
    cols = feature_columns(feats)
    out = branch_dir(cfg, "wavelet") / "comparison"
    catalog = feature_catalog(w["percentiles"]).set_index("feature")[["channel", "band", "stat"]]
    results: dict[str, pd.DataFrame] = {}
    for level in c["levels"]:
        paired = paired_table(feats, cols, level)
        comp = compare_table(paired, cols, ("method",), float(c["fdr_alpha"])).join(catalog, on="feature")
        atomic_write_df(comp, out / f"comparison_{level}.csv")
        results[level] = comp
        log.info("wavelet compare (%s): %d pairs, %d tests, %d significant (q<%.2g)", level, len(paired), len(comp),
                 int(comp["significant"].sum()) if len(comp) else 0, float(c["fdr_alpha"]))
    if "frame" in results:
        frame_pairs = paired_table(feats, cols, "frame")
        ratios = energy_log_ratios(frame_pairs)
        atomic_write_df(ratios, out / "energy_log_ratio.csv")
        results["energy_log_ratio"] = ratios
        top = results["frame"][results["frame"]["rank_in_group"] <= int(c["top_k"])]
        keep = ["method", "feature", "channel", "band", "stat", "n", "mean_real", "mean_fake", "d_z", "cliffs_delta",
                "wasserstein_norm", "q_wilcoxon", "rank_in_group"]
        top = top[keep]
        if "video" in results:
            v = results["video"][["method", "feature", "d_z", "q_wilcoxon", "n"]].rename(
                columns={"d_z": "d_z_video", "q_wilcoxon": "q_wilcoxon_video", "n": "n_videos"})
            top = top.merge(v, on=["method", "feature"], how="left")
        atomic_write_df(top, out / "top_features.csv")
        results["top"] = top
    summary = {
        "levels": list(c["levels"]),
        "n_features": len(cols),
        "pairs_per_method": {m: int(n) for m, n in paired_table(feats, cols[:1], "frame")["method"].value_counts().items()},
        "significant_per_method": {lvl: {m: int(g["significant"].sum()) for m, g in results[lvl].groupby("method")}
                                   for lvl in c["levels"] if lvl in results},
        "fdr_alpha": float(c["fdr_alpha"]),
        "note": "descriptive real-vs-fake feature comparison; no classifier is trained",
    }
    atomic_write_json(summary, out / "summary.json")
    return results
