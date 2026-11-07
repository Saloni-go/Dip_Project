"""Real vs. manipulated comparison of colour features, luminance and chrominance kept separate.

Outputs (<outputs.dir>/colour/comparison/):
  comparison_<level>.csv   per (group, method, feature): paired effect sizes and tests
                           (stats/effects.py); BH-FDR is applied separately within each
                           (group, method) family, so luma and chroma results are independent
  group_summary.csv        per (group, map, method): number of features, significant features,
                           median and max |d_z|
  pair_hist_distances.csv  per (method, channel, map, distance): mean / median histogram distance
                           (stats/histograms.py) between the matched real and fake crops, next to a
                           real-vs-real BASELINE (consecutive sampled frames of the same original
                           video) and their ratio fake/baseline
  pooled_hist_distances.csv per (method, channel, map): distances between the pooled histogram of
                           all real crops and of all crops of the method
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..analysis.runner import branch_dir, load_arrays, load_features
from ..stats import histograms as H
from ..stats.effects import compare_table
from ..stats.paired import paired_table
from ..utils.io import atomic_write_df, atomic_write_json
from .features import ColourSpec, catalog
from .spaces import CHANNELS

log = logging.getLogger(__name__)
GROUPS = ("luma", "chroma", "rgb", "cross")


def feature_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if c.startswith("col_")]


def group_summary(comp: pd.DataFrame) -> pd.DataFrame:
    if comp.empty:
        return comp
    g = comp.groupby(["group", "map", "method"])
    return pd.DataFrame({"n_features": g.size(), "n_significant": g["significant"].sum(),
                         "median_abs_d_z": g["abs_d_z"].median(), "max_abs_d_z": g["abs_d_z"].max()}).reset_index()


def _hist_keys(spec: ColourSpec) -> list[tuple[str, str]]:
    return [(ch, m) for ch in spec.channels for m in spec.maps(ch)]


def pair_hist_distances(cfg: dict, feats: pd.DataFrame, spec: ColourSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    real = feats[feats["role"] == "original"].set_index("sample_id")
    fake = feats[feats["role"] == "manipulated"]
    real_by_key = feats[feats["role"] == "original"].set_index("match_key")["sample_id"]
    # baseline pairs: consecutive sampled frames of the same original video
    base = []
    for _, g in real.reset_index().sort_values("frame_index").groupby(["compression", "target_id"]):
        ids = g["sample_id"].tolist()
        base += list(zip(ids[:-1], ids[1:]))
    rows, pooled = [], []
    for ch, m in _hist_keys(spec):
        try:
            ids, arr = load_arrays(cfg, "colour", f"hist_{ch}_{m}")
        except KeyError:
            continue
        pos = {sid: i for i, sid in enumerate(ids)}
        edges = spec.edges(ch, m)
        bw = float(edges[1] - edges[0])
        if base:
            a = np.stack([arr[pos[x]] for x, y in base if x in pos and y in pos])
            b = np.stack([arr[pos[y]] for x, y in base if x in pos and y in pos])
            base_d = {k: float(np.nanmedian(v)) for k, v in H.distances(a, b, bw).items()}
        else:
            base_d = {k: np.nan for k in H.NAMES}
        real_pool = arr[[pos[s] for s in real.index if s in pos]].sum(axis=0)
        for method, g in fake.groupby("method", sort=True):
            pairs = [(real_by_key[k], s) for k, s in zip(g["match_key"], g["sample_id"])
                     if k in real_by_key.index and real_by_key[k] in pos and s in pos]
            if not pairs:
                continue
            d = H.distances(np.stack([arr[pos[r]] for r, _ in pairs]), np.stack([arr[pos[f]] for _, f in pairs]), bw)
            for name, v in d.items():
                med = float(np.nanmedian(v))
                rows.append({"method": method, "channel": ch, "map": m, "distance": name, "n_pairs": len(pairs), "mean": float(np.nanmean(v)), "median": med,
                             "baseline_median_real_vs_real": base_d[name],
                             "ratio_to_baseline": med / base_d[name] if base_d[name] else np.nan})
            fake_pool = arr[[pos[s] for s in g["sample_id"] if s in pos]].sum(axis=0)
            for name, v in H.distances(real_pool, fake_pool, bw).items():
                pooled.append({"method": method, "channel": ch, "map": m, "distance": name, "value": float(v)})
    out = pd.DataFrame(rows)
    if len(out):
        out["group"] = out["channel"].map(lambda c: CHANNELS[c].group)
    pooled = pd.DataFrame(pooled)
    if len(pooled):
        pooled["group"] = pooled["channel"].map(lambda c: CHANNELS[c].group)
    return out, pooled


def run_compare(cfg: dict) -> dict[str, pd.DataFrame]:
    cs = cfg["colour"]
    c = cs["compare"]
    spec = ColourSpec.from_settings(cs)
    feats = load_features(cfg, "colour")
    cols = feature_columns(feats)
    cat = catalog(cols).set_index("feature")
    out = branch_dir(cfg, "colour") / "comparison"
    results: dict[str, pd.DataFrame] = {}
    for level in c["levels"]:
        paired = paired_table(feats, cols, level)
        parts = []
        for grp in GROUPS:
            gcols = [f for f in cols if f in cat.index and cat.loc[f, "group"] == grp]
            if not gcols:
                continue
            comp = compare_table(paired, gcols, ("method",), float(c["fdr_alpha"]))
            comp.insert(0, "group", grp)
            parts.append(comp.join(cat[["channel", "map", "stat"]], on="feature"))
        comp = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        atomic_write_df(comp, out / f"comparison_{level}.csv")
        results[level] = comp
        log.info("colour compare (%s): %d tests, %d significant", level, len(comp),
                 int(comp["significant"].sum()) if len(comp) else 0)
    if "frame" in results:
        results["group_summary"] = group_summary(results["frame"])
        atomic_write_df(results["group_summary"], out / "group_summary.csv")
    pair_d, pooled = pair_hist_distances(cfg, feats, spec)
    atomic_write_df(pair_d, out / "pair_hist_distances.csv")
    atomic_write_df(pooled, out / "pooled_hist_distances.csv")
    results["pair_hist_distances"], results["pooled_hist_distances"] = pair_d, pooled
    atomic_write_json({
        "levels": list(c["levels"]), "n_features": len(cols),
        "luminance_channels": list(cs["luminance_channels"]), "chrominance_channels": list(cs["chrominance_channels"]),
        "fdr_family": "(group, method)",
        "note": "descriptive comparison of colour statistics and high-pass residuals; ColorDense/LightDense not reproduced",
    }, out / "summary.json")
    return results
