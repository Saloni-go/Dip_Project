"""Data assembly for the feature-combination study (existing per-crop features, no new extraction).

* The four branch tables <inputs>/{wavelet,spatial,colour,resampling}/features.parquet are joined on
  `sample_id` (1:1; a crop missing from a table is reported, never silently dropped).
* Features = numeric columns with the branch prefix, minus identifier/metadata/bookkeeping columns
  (`evaluation.integrate.DEFAULT_EXCLUDE`: rs_*_status/preproc/error, N_v, N_h, n_patches, n_tests_*,
  tv_iterations, jpeg_handling, d_star_*, and the 224-crop positive control rs_control_*), minus
  features that are constant over all crops. Dropping constants uses no labels, so it cannot leak.
* Imputation and scaling are NOT done here: they are fitted inside each training fold (models.py).

Groups (the leakage unit): a fake `a_b` shows the scene of target `a` and the face of source `b`;
the official split pair {a, b} also contains the original `b` and the fake `b_a`. Groups are the
connected components of all target-source links together with the official split pairs, i.e. the
split pair {a, b}; every crop of every video of a group is on the same side of every split.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.integrate import DEFAULT_EXCLUDE, FAMILIES, PARSERS, add_identity

log = logging.getLogger(__name__)

FAMILY_ORDER = ["wavelet", "spatial", "colour", "resampling"]
META = ["sample_id", "video_id", "pair_video", "match_key", "target_id", "source_id", "role", "method",
        "category", "compression", "frame_index", "split"]


def feature_columns(df: pd.DataFrame, family: str, exclude: list[str]) -> list[str]:
    pats = [re.compile(x) for x in exclude]
    return [c for c in df.columns if c.startswith(FAMILIES[family]) and pd.api.types.is_numeric_dtype(df[c])
            and not any(p.search(c) for p in pats)]


def subfamily(feature: str, family: str) -> str:
    m = PARSERS[family].match(feature)
    g = m.groupdict() if m else {}
    if family == "wavelet":
        return f"wavelet:{g.get('band', '?')}"
    if family == "spatial":
        return f"spatial:{g.get('map', '?')}"
    if family == "colour":
        mp = g.get("map") or "stat"
        return f"colour:{g.get('group', '?')}-{mp}"
    return "resampling"


def assemble(in_dir: str | Path, families: list[str] = FAMILY_ORDER, exclude: list[str] | None = None,
             compression: str | None = "c0") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (table with META + features, catalog[feature, family, subfamily], audit dict)."""
    in_dir = Path(in_dir)
    exclude = list(DEFAULT_EXCLUDE if exclude is None else exclude)
    merged, cat, audit = None, [], {"tables": {}}
    for fam in families:
        p = in_dir / fam / "features.parquet"
        if not p.is_file():
            raise FileNotFoundError(p)
        df = add_identity(pd.read_parquet(p), None)
        for c in ("target_id", "source_id"):
            df[c] = df[c].astype("string")
        if compression:
            df = df[df["compression"] == compression]
        if df["sample_id"].duplicated().any():
            raise ValueError(f"{fam}: duplicated sample_id")
        cols = feature_columns(df, fam, exclude)
        dropped = [c for c in df.columns if c.startswith(FAMILIES[fam]) and c not in cols]
        audit["tables"][fam] = {"rows": int(len(df)), "features": len(cols), "excluded_columns": dropped}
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
    catalog = pd.DataFrame(cat)
    X = merged[catalog["feature"]].to_numpy(np.float64)
    with np.errstate(invalid="ignore"):
        const = ~(np.nanmax(X, 0) > np.nanmin(X, 0))          # also all-NaN columns
    audit["constant_dropped"] = catalog.loc[const, "feature"].tolist()
    catalog = catalog[~const].reset_index(drop=True)
    merged = merged[[c for c in META if c in merged.columns] + catalog["feature"].tolist()].reset_index(drop=True)
    merged["label"] = (merged["role"] == "manipulated").astype(np.int8)
    merged["method"] = merged["method"].astype("string").fillna("")
    merged["source_id"] = merged["source_id"].astype("string").fillna("")
    audit.update({"n_crops": int(len(merged)), "n_features": int(len(catalog)),
                  "features_per_family": catalog["family"].value_counts().to_dict(),
                  "missing_share": float(np.isnan(merged[catalog["feature"]].to_numpy(float)).mean())})
    return merged, catalog, audit


def load_split_pairs(splits_dir: str | Path) -> list[tuple[str, str]]:
    out = []
    for s in ("train", "val", "test"):
        p = Path(splits_dir) / f"{s}.json"
        if p.is_file():
            out += [(str(a), str(b)) for a, b in json.loads(p.read_text())]
    return out


def attach_groups(df: pd.DataFrame, split_pairs: list[tuple[str, str]]) -> tuple[pd.DataFrame, dict]:
    ids = set(df["target_id"].astype(str)) | {s for s in df["source_id"].astype(str) if s}
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

    fk = df[df["role"] == "manipulated"][["target_id", "source_id"]].drop_duplicates()
    for a, b in fk.itertuples(index=False):
        union(str(a), str(b))
    for a, b in split_pairs:
        union(a, b)
    members: dict[str, list[str]] = {}
    for i in ids:
        members.setdefault(find(i), []).append(i)
    label = {i: "-".join(sorted(m)) for m in members.values() for i in m}
    df = df.copy()
    df["group_id"] = df["target_id"].astype(str).map(label)
    src = df["source_id"].astype(str).map(lambda s: label.get(s) if s else None)
    bad = (df["source_id"] != "") & (src != df["group_id"])
    if bad.any():
        raise AssertionError(f"{int(bad.sum())} crops whose source identity is in another group")
    sp = {"-".join(sorted(p)) for p in split_pairs}
    sizes = df.groupby("group_id")["target_id"].nunique()
    audit = {"n_groups": int(len(sizes)), "targets_per_group": {int(k): int(v) for k, v in sizes.value_counts().items()},
             "all_groups_are_official_split_pairs": bool(set(sizes.index) <= sp)}
    return df, audit


def task_mask(df: pd.DataFrame, task: str, methods: list[str]) -> np.ndarray:
    """Rows of a task. <Method>: its fakes + the originals of the SAME targets (matched, balanced).
    any: all originals + all fakes."""
    orig = (df["role"] == "original").to_numpy()
    if task == "any":
        return orig | df["method"].isin(methods).to_numpy()
    fake = (df["method"] == task).to_numpy()
    return (orig & df["target_id"].isin(set(df.loc[fake, "target_id"])).to_numpy()) | fake
