"""Chunked face-crop storage shared by all analysis branches.

<faces_dir>/
  shards/shard_00000.npy      uint8 [N, S, S, 3] RGB crops (memory-mappable)
  shards/shard_00000.parquet  one row per manifest frame of that shard (incl. failures)
  faces.parquet               all shard tables concatenated (the index branches read)
  failed_detections.csv, pair_consistency.csv, summary.json

Rows without a crop keep shard_row = -1, so failures are never silently dropped.
A shard is complete only when its .parquet exists (written after the .npy) and
carries the current config hash -> interrupted jobs redo just that shard.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from ..utils.io import atomic_write_df

CHANNEL_ORDER = "RGB"


def shard_paths(faces_dir: Path, shard_id: int) -> tuple[Path, Path]:
    base = Path(faces_dir) / "shards" / f"shard_{shard_id:05d}"
    return base.with_suffix(".npy"), base.with_suffix(".parquet")


def write_shard(faces_dir: Path, shard_id: int, crops: np.ndarray, meta: pd.DataFrame) -> None:
    npy, pq = shard_paths(faces_dir, shard_id)
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_name(f".{npy.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.save(fh, crops)
    os.replace(tmp, npy)
    atomic_write_df(meta, pq)  # parquet last = completion marker


def shard_done(faces_dir: Path, shard_id: int, config_hash: str) -> bool:
    npy, pq = shard_paths(faces_dir, shard_id)
    if not (npy.is_file() and pq.is_file()):
        return False
    try:
        meta = pd.read_parquet(pq, columns=["config_hash", "shard_row"])
        n = np.load(npy, mmap_mode="r").shape[0]
    except Exception:
        return False
    return bool(len(meta)) and set(meta["config_hash"]) == {config_hash} and int((meta["shard_row"] >= 0).sum()) == n


class FaceCropStore:
    """Read-only access to preprocessed crops; arrays are memory-mapped, never fully loaded."""

    def __init__(self, faces_dir: str | Path):
        self.dir = Path(faces_dir)
        self.meta = pd.read_parquet(self.dir / "faces.parquet")
        self._mm: dict[int, np.ndarray] = {}

    def _shard(self, shard_id: int) -> np.ndarray:
        if shard_id not in self._mm:
            self._mm[shard_id] = np.load(shard_paths(self.dir, shard_id)[0], mmap_mode="r")
        return self._mm[shard_id]

    def shard_array(self, shard_id: int) -> np.ndarray:
        """Memory-mapped [N, S, S, 3] uint8 RGB array of one shard (rows = shard_row)."""
        return self._shard(int(shard_id))

    @property
    def ok(self) -> pd.DataFrame:
        return self.meta[self.meta["shard_row"] >= 0]

    def crop(self, shard_id: int, shard_row: int) -> np.ndarray:
        if shard_row < 0:
            raise KeyError("this frame has no crop (see status column)")
        return np.asarray(self._shard(int(shard_id))[int(shard_row)])

    def get(self, sample_ids) -> np.ndarray:
        m = self.meta.set_index("sample_id").loc[list(sample_ids)]
        return np.stack([self.crop(s, r) for s, r in zip(m["shard"], m["shard_row"])])

    def iter_crops(self, rows: pd.DataFrame | None = None) -> Iterator[tuple[dict, np.ndarray]]:
        """Yield (metadata row, RGB crop) shard by shard (sequential reads)."""
        rows = self.ok if rows is None else rows[rows["shard_row"] >= 0]
        for shard_id, g in rows.sort_values(["shard", "shard_row"]).groupby("shard", sort=True):
            arr = self._shard(int(shard_id))
            for rec in g.to_dict("records"):
                yield rec, np.asarray(arr[int(rec["shard_row"])])

    def pairs(self, method: str | None = None) -> pd.DataFrame:
        """Original/manipulated rows sharing a match_key where both crops exist."""
        ok = self.ok
        o = ok[ok["role"] == "original"][["match_key", "sample_id", "shard", "shard_row"]]
        m = ok[ok["role"] == "manipulated"]
        if method:
            m = m[m["method"] == method]
        m = m[["match_key", "method", "target_id", "source_id", "frame_index", "sample_id", "shard", "shard_row"]]
        return m.merge(o, on="match_key", suffixes=("_fake", "_real"))
