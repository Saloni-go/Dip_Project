"""Restartable, chunked execution of one analysis branch over the face-crop store.

Every branch reads the same preprocessed crops (faces/store.py) and, for each face
shard, writes one feature shard:

    <outputs.dir>/<branch>/shards/shard_XXXXX.parquet  one row per crop: id columns + features
    <outputs.dir>/<branch>/shards/shard_XXXXX.npz      optional per-crop arrays ("arr__<name>")
                                                       and additive accumulators ("acc__<name>")

`merge_branch` concatenates the parquet shards into <outputs.dir>/<branch>/features.parquet.
A shard is skipped when its parquet exists with the current config hash (which includes the
face-preprocessing hash), so an interrupted SLURM job resumes shard by shard and any change of
settings recomputes everything that depends on it. The parquet is written last and acts as the
completion marker.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import resolve_path
from ..faces.preprocess import faces_dir
from ..faces.store import FaceCropStore
from ..utils.io import atomic_write_df, atomic_write_json

log = logging.getLogger(__name__)

# identification columns copied from the face index into every feature table
ID_COLUMNS = ["sample_id", "match_key", "target_id", "source_id", "role", "method", "compression",
              "frame_index", "split", "shard", "shard_row"]


@dataclass
class ShardResult:
    """Output of Branch.process_shard for one face shard."""
    features: pd.DataFrame                                             # rows aligned 1:1 with input rows
    arrays: dict[str, np.ndarray] = field(default_factory=dict)        # first axis aligned with input rows
    accumulators: dict[str, np.ndarray] = field(default_factory=dict)  # summed over shards at load time


class Branch(Protocol):
    name: str      # output sub-directory and feature-table name
    version: str   # bump when the feature definitions change (invalidates old shards)

    def settings(self, cfg: dict) -> dict:
        """The part of the config that determines the features (goes into the config hash)."""

    def process_shard(self, crops: np.ndarray, rows: pd.DataFrame, settings: dict) -> ShardResult:
        """crops: [N, S, S, 3] uint8 RGB in the order of `rows` (face-index rows, status ok)."""


def branch_dir(cfg: dict, name: str) -> Path:
    """<outputs.dir>/<name>, or the directory configured in branch_dirs[name]."""
    return resolve_path(cfg["outputs"]["dir"]) / (cfg.get("branch_dirs") or {}).get(name, name)


def shard_files(bdir: Path, shard_id: int) -> tuple[Path, Path]:
    base = Path(bdir) / "shards" / f"shard_{int(shard_id):05d}"
    return base.with_suffix(".parquet"), base.with_suffix(".npz")


def config_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _shard_done(bdir: Path, shard_id: int, chash: str) -> bool:
    pq, _ = shard_files(bdir, shard_id)
    if not pq.is_file():
        return False
    try:
        hashes = set(pd.read_parquet(pq, columns=["config_hash"])["config_hash"])
    except Exception:
        return False
    return hashes == {chash}


def _write_npz(path: Path, sample_ids, arrays: dict, accumulators: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    payload = {"sample_id": np.asarray(list(sample_ids), dtype=str)}
    payload.update({f"arr__{k}": np.asarray(v) for k, v in arrays.items()})
    payload.update({f"acc__{k}": np.asarray(v) for k, v in accumulators.items()})
    with open(tmp, "wb") as fh:
        np.savez(fh, **payload)  # uncompressed: fast, no pickle
    os.replace(tmp, path)


def run_branch(cfg: dict, branch: Branch, progress: bool = True, max_shards: int | None = None) -> dict:
    store = FaceCropStore(faces_dir(cfg))
    settings = branch.settings(cfg)
    faces_hashes = sorted(store.meta["config_hash"].dropna().unique().tolist())
    chash = config_hash({"branch": branch.name, "version": branch.version, "settings": settings,
                         "faces": faces_hashes})
    bdir = branch_dir(cfg, branch.name)
    ok = store.ok
    shards = sorted(int(s) for s in ok["shard"].unique())
    if max_shards:
        shards = shards[:max_shards]
    pending = [s for s in shards if not _shard_done(bdir, s, chash)]
    log.info("%s: %d crops in %d shards, %d pending (config %s)", branch.name, len(ok), len(shards), len(pending), chash)
    id_cols = [c for c in ID_COLUMNS if c in ok.columns]
    t0 = time.time()
    for s in tqdm(pending, desc=f"{branch.name} shards", unit="shard", disable=not progress, mininterval=2):
        rows = ok[ok["shard"] == s].sort_values("shard_row").reset_index(drop=True)
        crops = np.asarray(store.shard_array(s)[rows["shard_row"].to_numpy()])  # this shard only
        res = branch.process_shard(crops, rows, settings)
        if len(res.features) != len(rows):
            raise RuntimeError(f"{branch.name}: shard {s} returned {len(res.features)} rows for {len(rows)} crops")
        feats = pd.concat([rows[id_cols], res.features.reset_index(drop=True)], axis=1)
        feats["config_hash"] = chash
        pq, npz = shard_files(bdir, s)
        if res.arrays or res.accumulators:
            _write_npz(npz, rows["sample_id"], res.arrays, res.accumulators)
        atomic_write_df(feats, pq)
        log.info("%s shard %d: %d rows, %d feature columns", branch.name, s, len(feats), res.features.shape[1])
    return merge_branch(cfg, branch.name, shards, chash, time.time() - t0)


def merge_branch(cfg: dict, name: str, shards, chash: str, elapsed: float = 0.0) -> dict:
    bdir = branch_dir(cfg, name)
    parts = [pd.read_parquet(shard_files(bdir, s)[0]) for s in shards]
    feats = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ID_COLUMNS)
    atomic_write_df(feats, bdir / "features.parquet")
    feature_cols = [c for c in feats.columns if c not in ID_COLUMNS and c != "config_hash"]
    summary = {"branch": name, "config_hash": chash, "n_shards": len(shards), "n_rows": int(len(feats)),
               "n_feature_columns": len(feature_cols),
               "rows_by_method": {str(k): int(v) for k, v in feats["method"].value_counts().items()} if len(feats) else {},
               "elapsed_s": round(elapsed, 1), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    atomic_write_json(summary, bdir / "summary.json")
    log.info("%s: merged %d rows x %d features", name, summary["n_rows"], summary["n_feature_columns"])
    return summary


def load_features(cfg: dict, name: str) -> pd.DataFrame:
    return pd.read_parquet(branch_dir(cfg, name) / "features.parquet")


def _merged_shards(cfg: dict, name: str) -> list[int]:
    feats = pd.read_parquet(branch_dir(cfg, name) / "features.parquet", columns=["shard"])
    return sorted(int(s) for s in feats["shard"].unique())


def load_arrays(cfg: dict, name: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-crop array `key` concatenated over the merged shards -> (sample_ids, array)."""
    bdir = branch_dir(cfg, name)
    ids, arrs = [], []
    for s in _merged_shards(cfg, name):
        npz = shard_files(bdir, s)[1]
        if npz.is_file():
            with np.load(npz) as z:
                if f"arr__{key}" in z.files:
                    ids.append(z["sample_id"])
                    arrs.append(z[f"arr__{key}"])
    if not arrs:
        raise KeyError(f"no array {key!r} stored for branch {name!r}")
    return np.concatenate(ids), np.concatenate(arrs)


def load_accumulators(cfg: dict, name: str) -> dict[str, np.ndarray]:
    """Sum every accumulator over the merged shards."""
    bdir = branch_dir(cfg, name)
    total: dict[str, np.ndarray] = {}
    for s in _merged_shards(cfg, name):
        npz = shard_files(bdir, s)[1]
        if npz.is_file():
            with np.load(npz) as z:
                for k in z.files:
                    if k.startswith("acc__"):
                        total[k[5:]] = total.get(k[5:], 0) + z[k].astype(np.float64)
    return total
