"""Feature integration: branch tables -> common catalogue, long table and paired tables.

Inputs (written by the branch runners): <outputs.dir>/{wavelet,spatial,resampling,colour}/features.parquet
  id columns: sample_id, match_key, target_id, source_id, role, method, compression, frame_index, split, ...
  feature columns: wav_* | sp_* | rs_* | col_*
Timestamps come from <outputs.dir>/faces/faces.parquet (timestamp_s), joined on sample_id.

Identity columns added here:
  category   "original" or the manipulation method
  video_id   <compression>/<category>/<target>[_<source>]   (the video file a crop comes from)
  pair_video <compression>/<target>                         (a real video and all fakes made from it)
  match_key  <compression>/<target>/<frame>                 (a real frame and its manipulated frames)

Outputs (<outputs.dir>/evaluation/):
  feature_catalog.csv           family, feature, kind (continuous/binary), parsed metadata, branch prefix
  features_long/<family>.parquet one row per (crop, feature): ids + family, feature, value  (NaN rows dropped)
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import resolve_path
from ..utils.io import atomic_write_df

log = logging.getLogger(__name__)

FAMILIES = {"wavelet": "wav_", "spatial": "sp_", "resampling": "rs_", "colour": "col_",
            # temporal analysis (one row per clip): clip-mean per-frame statistics and frame-to-frame features
            "tstatic": "ts_", "temporal": "tp_"}
ID_COLS = ["sample_id", "video_id", "pair_video", "match_key", "target_id", "source_id", "role", "method",
           "category", "compression", "frame_index", "timestamp_s", "split"]
PARSERS = {
    "wavelet": re.compile(r"^wav_(?P<channel>[RGB])_(?P<band>LL|LH|HL|HH)_(?P<stat>.+)$"),
    "spatial": re.compile(r"^sp_(?P<channel>[YRGB])_(?P<map>gauss|lpyr|gradmag|lapresp)(?P<level>\d+)_(?P<stat>.+)$"),
    "resampling": re.compile(r"^rs_(?P<source>native|control)_(?P<stat>.+)$"),
    "tstatic": re.compile(r"^ts_(?P<stat>.+)$"),
    "temporal": re.compile(r"^tp_(?P<stat>.+)$"),
    "colour": re.compile(r"^col_(?P<group>luma|chroma|rgb|cross)_(?P<channel>.+?)_(?:(?P<map>raw|hp|hpc)_)?(?P<stat>[^_].*)$"),
}
# measurement bookkeeping, not features (sizes, counters, indices that depend on the crop size)
DEFAULT_EXCLUDE = [r"^rs_.*_(status|preproc|error)$", r"^rs_.*_(N_v|N_h|n_patches|n_tests_[vh]|tv_iterations|jpeg_handling)$",
                   r"^rs_.*_d_star_", r"^rs_control_"]


def outputs_root(cfg: dict) -> Path:
    return resolve_path(cfg["outputs"]["dir"])


def eval_dir(cfg: dict) -> Path:
    return outputs_root(cfg) / cfg["evaluation"].get("dir_name", "evaluation")


def load_branch(cfg: dict, family: str) -> pd.DataFrame | None:
    from ..analysis.runner import branch_dir
    p = branch_dir(cfg, family) / "features.parquet"
    if not p.is_file():
        log.warning("integrate: %s missing - family %s skipped", p, family)
        return None
    return pd.read_parquet(p)


def feature_columns(df: pd.DataFrame, family: str, exclude=DEFAULT_EXCLUDE) -> list[str]:
    pre = FAMILIES[family]
    pats = [re.compile(x) for x in exclude]
    return [c for c in df.columns if c.startswith(pre) and pd.api.types.is_numeric_dtype(df[c])
            and not any(p.search(c) for p in pats)]


def add_identity(df: pd.DataFrame, timestamps: pd.Series | None) -> pd.DataFrame:
    df = df.copy()
    df["category"] = np.where(df["role"] == "original", "original", df["method"])
    src = df["source_id"].astype("string").fillna("")
    stem = df["target_id"].astype(str) + np.where(src != "", "_" + src, "")
    df["video_id"] = df["compression"].astype(str) + "/" + df["category"].astype(str) + "/" + stem
    df["pair_video"] = df["compression"].astype(str) + "/" + df["target_id"].astype(str)
    if "timestamp_s" not in df.columns:
        df["timestamp_s"] = df["sample_id"].map(timestamps) if timestamps is not None else np.nan
    return df


def _kind(values: pd.Series) -> str:
    v = values.dropna().unique()
    return "binary" if len(v) <= 2 and set(np.asarray(v, dtype=float)) <= {0.0, 1.0} else "continuous"


def build_catalog(tables: dict[str, pd.DataFrame], feats: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for fam, cols in feats.items():
        for c in cols:
            m = PARSERS[fam].match(c)
            rows.append({"family": fam, "feature": c, "kind": _kind(tables[fam][c]), **(m.groupdict() if m else {})})
    return pd.DataFrame(rows)


def run_integrate(cfg: dict) -> dict:
    ev = cfg["evaluation"]
    out = eval_dir(cfg)
    faces_p = outputs_root(cfg) / "faces" / "faces.parquet"
    ts = pd.read_parquet(faces_p, columns=["sample_id", "timestamp_s"]).set_index("sample_id")["timestamp_s"] \
        if faces_p.is_file() else None
    tables, feats, counts = {}, {}, {}
    for fam in ev["families"]:
        df = load_branch(cfg, fam)
        if df is None:
            continue
        df = add_identity(df, ts)
        if ev.get("compressions"):
            df = df[df["compression"].isin(ev["compressions"])]
        cols = feature_columns(df, fam, ev["exclude_patterns"])
        tables[fam], feats[fam] = df, cols
        long = df[[c for c in ID_COLS if c in df.columns] + cols].melt(
            id_vars=[c for c in ID_COLS if c in df.columns], value_vars=cols, var_name="feature", value_name="value")
        long = long.dropna(subset=["value"])
        long.insert(0, "family", fam)
        for c in ("family", "feature", "role", "method", "category", "compression", "split"):
            if c in long.columns:
                long[c] = long[c].astype("category")
        atomic_write_df(long, out / "features_long" / f"{fam}.parquet")
        counts[fam] = {"crops": int(len(df)), "features": len(cols), "long_rows": int(len(long)),
                       "videos": int(df["video_id"].nunique()), "pair_videos": int(df["pair_video"].nunique())}
        log.info("integrate %s: %s", fam, counts[fam])
    catalog = build_catalog(tables, feats)
    atomic_write_df(catalog, out / "feature_catalog.csv")
    return {"counts": counts, "n_features": int(len(catalog))}


def wide_table(cfg: dict, family: str) -> tuple[pd.DataFrame, list[str]]:
    """Wide per-crop table of one family (ids + features) from the long table."""
    long = pd.read_parquet(eval_dir(cfg) / "features_long" / f"{family}.parquet")
    ids = [c for c in ID_COLS if c in long.columns]
    wide = long.pivot_table(index="sample_id", columns="feature", values="value", observed=True, aggfunc="first")
    # ``feature`` is stored as a categorical column for compact Parquet tables.
    # Pandas then preserves it as a CategoricalIndex after pivoting, and recent
    # pandas versions reject DataFrame.join() on that column index (``right[:]``
    # is interpreted as a categorical label rather than a slice). Features are
    # ordinary string names downstream, so normalise the index before joining.
    wide.columns = pd.Index(wide.columns.astype(str), name=wide.columns.name)
    meta = long.drop_duplicates("sample_id").set_index("sample_id")[[c for c in ids if c != "sample_id"]]
    wide = meta.join(wide).reset_index()
    for c in ("role", "method", "category", "compression", "split"):
        if c in wide.columns:
            wide[c] = wide[c].astype(str).replace({"nan": None, "None": None})
    feats = [c for c in wide.columns if c.startswith(FAMILIES[family])]
    return wide, feats


def paired_frames(wide: pd.DataFrame, features: list[str], method: str, compression: str) -> pd.DataFrame:
    """One row per matched (real frame, fake frame of `method`): <f>__real, <f>__fake + ids."""
    w = wide[wide["compression"] == compression]
    real = w[w["role"] == "original"].drop_duplicates("match_key").set_index("match_key")
    fake = w[(w["role"] == "manipulated") & (w["method"] == method)]
    r = real[features].rename(columns=lambda c: f"{c}__real")
    f = fake.set_index("match_key")[["target_id", "source_id", "frame_index", "pair_video", "split"] + features]
    f = f.rename(columns={c: f"{c}__fake" for c in features})
    return f.join(r, how="inner").reset_index()
