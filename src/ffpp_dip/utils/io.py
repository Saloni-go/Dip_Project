"""Atomic, restart-safe table/JSON writing and small provenance helpers."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLUMNS = ("target_id", "source_id", "expected_source_id")


def _tmp(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{os.getpid()}")


def atomic_write_df(df: pd.DataFrame, path: str | Path) -> Path:
    """Write CSV/Parquet via a temp file + rename, so a killed job never leaves a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    if path.suffix == ".parquet":
        df.to_parquet(tmp, index=False)
    elif path.suffix == ".csv":
        df.to_csv(tmp, index=False)
    else:
        raise ValueError(f"unsupported table format: {path}")
    os.replace(tmp, path)
    return path


def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV/Parquet keeping video ids as zero-padded strings."""
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    cols = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, dtype={c: str for c in ID_COLUMNS if c in cols})


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (Path, set)):
        return str(obj) if isinstance(obj, Path) else sorted(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def to_json(obj, **kw) -> str:
    return json.dumps(obj, default=_json_default, **kw)


def atomic_write_json(obj, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    tmp.write_text(to_json(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


def df_content_hash(df: pd.DataFrame) -> str:
    """Order-sensitive hash of a table's content (independent of file format)."""
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def git_state(repo: str | Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}
