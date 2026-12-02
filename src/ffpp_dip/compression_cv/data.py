"""Assembly of the compression-study crop features at all levels (existing features, no new extraction).

* Branch tables: <inputs_dir>/<branch_dir>/features.parquet, branch_dir = family name unless overridden
  (`branch_dirs: {resampling: resampling_grid16}` uses the H.264-grid-fixed resampling features, II.14).
* Feature columns, exclusions and sub-families exactly as in `combination_cv.data` (same rules as II.17).
* One feature set for all levels: a column is dropped only if it is constant over ALL levels (label-free),
  so a model fitted at one level can score crops of another level.
* Identical crops: a crop is identified across levels by xc_key = <category>/<target>[_<source>]/<frame>
  (Section II.6). Only crops present at every analysed level are kept (the count dropped is audited;
  0 is expected because the crop windows were detected at c0 and reused).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..combination_cv.data import FAMILY_ORDER, META, feature_columns, subfamily
from ..evaluation.integrate import DEFAULT_EXCLUDE, FAMILIES, add_identity
from ..experiments.compression import xc_keys

log = logging.getLogger(__name__)

LEVEL_ORDER = ["c0", "c23", "c40"]


def branch_paths(in_dir: str | Path, families: list[str], branch_dirs: dict | None = None) -> dict[str, Path]:
    bd = branch_dirs or {}
    return {f: Path(in_dir) / bd.get(f, f) / "features.parquet" for f in families}


def assemble_levels(paths: dict[str, Path], levels: list[str] = LEVEL_ORDER, exclude: list[str] | None = None
                    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (table with META + xc_key + features, catalog[feature, family, subfamily], audit)."""
    exclude = list(DEFAULT_EXCLUDE if exclude is None else exclude)
    merged, cat, audit = None, [], {"tables": {}, "levels": list(levels)}
    for fam, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(p)
        df = add_identity(pd.read_parquet(p), None)
        for c in ("target_id", "source_id"):
            df[c] = df[c].astype("string")
        df = df[df["compression"].isin(levels)]
        if df["sample_id"].duplicated().any():
            raise ValueError(f"{fam}: duplicated sample_id")
        cols = feature_columns(df, fam, exclude)
        audit["tables"][fam] = {"path": str(p), "rows": int(len(df)), "features": len(cols),
                                "rows_per_level": df["compression"].value_counts().to_dict(),
                                "excluded_columns": [c for c in df.columns if c.startswith(FAMILIES[fam]) and c not in cols]}
        cat += [{"feature": c, "family": fam, "subfamily": subfamily(c, fam)} for c in cols]
        part = df[[c for c in META if c in df.columns] + cols]
        if merged is None:
            merged = part
        else:
            n0 = len(merged)
            merged = merged.merge(part[["sample_id"] + cols], on="sample_id", how="inner", validate="1:1")
            if len(merged) != n0 or len(merged) != len(part):
                log.warning("%s: join keeps %d of %d / %d crops", fam, len(merged), n0, len(part))
                audit["tables"][fam]["join_lost"] = int(max(n0, len(part)) - len(merged))
    missing = [lv for lv in levels if lv not in set(merged["compression"])]
    if missing:
        raise ValueError(f"levels {missing} absent from the feature tables")

    # identical crops at every level
    merged = merged.assign(xc_key=xc_keys(merged).to_numpy())
    if merged.duplicated(["xc_key", "compression"]).any():
        raise ValueError("duplicated crop (xc_key) within a level")
    n_lv = merged.groupby("xc_key")["compression"].nunique()
    keep = set(n_lv.index[n_lv == len(levels)])
    audit["crops_not_at_all_levels"] = int((~merged["xc_key"].isin(keep)).sum())
    merged = merged[merged["xc_key"].isin(keep)]

    catalog = pd.DataFrame(cat)
    X = merged[catalog["feature"]].to_numpy(np.float64)
    with np.errstate(invalid="ignore"):
        const = ~(np.nanmax(X, 0) > np.nanmin(X, 0))           # constant over ALL levels (also all-NaN)
    audit["constant_dropped"] = catalog.loc[const, "feature"].tolist()
    catalog = catalog[~const].reset_index(drop=True)
    # informational: features constant within a single level (kept; models handle them)
    audit["constant_within_level"] = {
        lv: int((~(np.nanmax(g, 0) > np.nanmin(g, 0))).sum()) for lv, g in
        ((lv, merged.loc[merged["compression"] == lv, catalog["feature"]].to_numpy(np.float64)) for lv in levels)}
    order = {lv: i for i, lv in enumerate(levels)}
    merged = merged.sort_values(["compression", "xc_key"], key=lambda s: s.map(order) if s.name == "compression" else s)
    merged = merged[[c for c in META if c in merged.columns] + ["xc_key"] + catalog["feature"].tolist()].reset_index(drop=True)
    merged["label"] = (merged["role"] == "manipulated").astype(np.int8)
    merged["method"] = merged["method"].astype("string").fillna("")
    merged["source_id"] = merged["source_id"].astype("string").fillna("")
    merged["compression"] = merged["compression"].astype(str)
    audit.update({"n_crops": int(len(merged)), "n_crops_per_level": merged["compression"].value_counts().to_dict(),
                  "n_features": int(len(catalog)), "features_per_family": catalog["family"].value_counts().to_dict(),
                  "missing_share_per_level": {lv: float(np.isnan(g[catalog["feature"]].to_numpy(float)).mean())
                                              for lv, g in merged.groupby("compression")}})
    return merged, catalog, audit


__all__ = ["FAMILY_ORDER", "LEVEL_ORDER", "assemble_levels", "branch_paths"]
