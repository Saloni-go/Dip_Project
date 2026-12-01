"""Wide per-crop table of all families, task definitions and leak-free fold assignment.

Unit of independence = official split pair {a, b}: the fake a_b shows b's face in a's video, and b_a the
reverse, so a, b and both fakes must sit in the same fold. Folds are assigned to pairs once per repeat and
shared by every task and compression level.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..evaluation.integrate import FAMILIES, add_identity, feature_columns, load_branch

log = logging.getLogger(__name__)

ID_KEEP = ["sample_id", "match_key", "target_id", "source_id", "role", "method", "compression", "frame_index"]


def load_wide(cfg: dict) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Join the branch tables on sample_id; return (table, {family: feature columns})."""
    exclude = cfg["evaluation"]["exclude_patterns"]
    wide, fam_cols = None, {}
    for fam in cfg["combination"]["families"]:
        df = load_branch(cfg, fam)
        if df is None:
            raise FileNotFoundError(f"combination needs the {fam} branch features")
        cols = feature_columns(df, fam, exclude)
        part = df[(ID_KEEP if wide is None else ["sample_id"]) + cols]
        if wide is None:
            wide = part
        else:
            n = len(wide)
            wide = wide.merge(part, on="sample_id", how="inner", validate="one_to_one")
            if len(wide) != n:
                log.warning("join with %s kept %d of %d crops", fam, len(wide), n)
        fam_cols[fam] = cols
    wide = add_identity(wide, None).drop(columns=["timestamp_s"], errors="ignore")
    levels = cfg["combination"].get("levels")
    if levels:
        wide = wide[wide["compression"].isin(levels)]
    # drop columns without information anywhere (unsupervised, no label use)
    for fam, cols in fam_cols.items():
        keep = [c for c in cols if wide[c].notna().any() and wide[c].nunique(dropna=True) > 1]
        if len(keep) < len(cols):
            log.info("%s: dropped %d constant / empty columns", fam, len(cols) - len(keep))
        fam_cols[fam] = keep
    wide["group"] = pair_groups(wide)
    return wide.reset_index(drop=True), fam_cols


def pair_groups(df: pd.DataFrame) -> np.ndarray:
    """Connected components of the target-source graph (= split pairs for FF++), as 'a-b' labels."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tgt = df["target_id"].astype(str)
    src = df["source_id"].astype("string").fillna("").astype(str)
    for t in tgt.unique():
        find(t)
    for t, s in set(zip(tgt[src != ""], src[src != ""])):
        a, b = find(t), find(s)
        if a != b:
            parent[max(a, b)] = min(a, b)
    members: dict[str, list[str]] = {}
    for x in list(parent):
        members.setdefault(find(x), []).append(x)
    label = {x: "-".join(sorted(members[find(x)])) for x in parent}
    return tgt.map(label).to_numpy()


def task_masks(df: pd.DataFrame, tasks: list[str]) -> dict[str, np.ndarray]:
    """Rows of each task: the method's fakes + the originals of the same targets (paired design);
    'any' = all crops."""
    out = {}
    key = df["compression"].astype(str) + "/" + df["target_id"].astype(str)
    is_orig = (df["role"] == "original").to_numpy()
    for t in tasks:
        if t == "any":
            out[t] = np.ones(len(df), bool)
            continue
        fake = (df["category"] == t).to_numpy()
        if not fake.any():
            log.warning("task %s: no crops - skipped", t)
            continue
        out[t] = fake | (is_orig & key.isin(set(key[fake])).to_numpy())
    return out


def assign_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold number per row; whole groups per fold, balanced counts of groups."""
    ug = np.array(sorted(set(groups)))
    if len(ug) < n_folds:
        raise ValueError(f"{len(ug)} groups < n_folds={n_folds}")
    perm = np.random.default_rng(seed).permutation(len(ug))
    fold_of = {g: i % n_folds for i, g in enumerate(ug[perm])}
    return np.array([fold_of[g] for g in groups])
