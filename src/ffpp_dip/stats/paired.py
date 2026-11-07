"""Real/manipulated pairing of per-crop feature tables.

A manipulated crop and its real counterpart share a `match_key`
(<compression>/<target id>/<frame index>): same target video, same frame, and - with
faces.box_source=original - the same crop window. Columns of the paired table are
`<feature>__real` and `<feature>__fake`.

level="frame": one row per (method, matched frame)
level="video": frame rows averaged per (method, compression, target video). Frames of one
               video are strongly correlated, so video-level tests are the conservative
               reference; frame-level results describe within-video consistency.
"""
from __future__ import annotations

import pandas as pd

_FAKE_KEEP = ["match_key", "method", "target_id", "source_id", "compression", "frame_index", "split"]


def paired_table(features: pd.DataFrame, feature_cols: list[str], level: str = "frame") -> pd.DataFrame:
    real = features[features["role"] == "original"]
    fake = features[features["role"] == "manipulated"]
    if real["match_key"].duplicated().any():
        raise ValueError("more than one original row per match_key")
    r = real[["match_key", *feature_cols]].rename(columns={c: f"{c}__real" for c in feature_cols})
    keep = [c for c in _FAKE_KEEP if c in fake.columns]
    f = fake[keep + feature_cols].rename(columns={c: f"{c}__fake" for c in feature_cols})
    paired = f.merge(r, on="match_key", how="inner", validate="many_to_one").reset_index(drop=True)
    if level == "frame":
        return paired
    if level == "video":
        values = [c for c in paired.columns if c.endswith("__real") or c.endswith("__fake")]
        keys = [c for c in ("method", "compression", "target_id", "source_id", "split") if c in paired.columns]
        g = paired.groupby(keys, dropna=False, sort=True)
        out = g[values].mean()
        out["n_frames"] = g.size()
        return out.reset_index()
    raise ValueError(f"unknown level {level!r} (frame | video)")


def real_values(paired: pd.DataFrame, feature: str) -> pd.Series:
    """Real values of a feature counted once per matched frame (or video)."""
    key = "match_key" if "match_key" in paired.columns else "target_id"
    return paired.drop_duplicates(key)[f"{feature}__real"]
