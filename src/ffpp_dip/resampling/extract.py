"""Apply the detector to FaceForensics++ face crops (restartable, chunked per face shard).

Two sources per sampled face (rows of faces.parquet with status ok):

  native   the square crop window (crop_x0..crop_x1, crop_y0..crop_y1) cut from the decoded video
           frame at its original resolution - NO resize. This is the measurement of interest: the
           224x224 crops used by the other branches were produced by resizing, which is itself a
           resampling and would be detected in real and fake crops alike. Crops with zero padding
           (faces.boundary=pad) are skipped (status padded), because padding adds straight edges.
  control  the stored 224x224 crop (resized from crop_side px). Its resampling factor is known
           (224 / crop_side), so expected_distances(crop_side, 224) must be detected: a positive
           control that the implementation works on face images (optional).

Outputs (<outputs.dir>/resampling/):
  shards/shard_XXXXX.parquet   id columns + rs_<source>_* measurements (features.py)
  shards/shard_XXXXX.npz       log10 NFA curves, concatenated: lognfa_<source>_<axis> + _offsets
  features.parquet, summary.json   (merged by analysis.runner.merge_branch)
"""
from __future__ import annotations

import logging
import os
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..analysis.runner import ID_COLUMNS, _shard_done, branch_dir, config_hash, merge_branch, shard_files
from ..faces.preprocess import faces_dir
from ..faces.store import FaceCropStore
from ..utils.io import atomic_write_df
from ..video.reader import VideoReadError, iter_frames_at
from .detector import ResamplingDetector
from .features import AXES, log_nfa, summarize

log = logging.getLogger(__name__)
BRANCH = "resampling"
VERSION = "2"  # 2: FFT patch correlations (same values, faster)
EXCLUDED_SETTINGS = ("plots", "compare", "workers")


def settings(cfg: dict) -> dict:
    return {k: v for k, v in cfg["resampling"].items() if k not in EXCLUDED_SETTINGS}


def _ref_threshold(s: dict, method: str):
    return s["reference_log_thresholds"].get(method)


def _measure(det: ResamplingDetector, s: dict, img: np.ndarray, compression: str, resize_from=None):
    res = det.detect(img, compression)
    feats = summarize(res, float(s["epsilon"]), _ref_threshold(s, res.preproc_info["preproc"]), resize_from)
    feats["preproc"] = res.preproc_info["preproc"]
    feats["jpeg_handling"] = float(res.jpeg_handling)
    curves = {ax: log_nfa(res.nfa[ax]).astype(np.float32) for ax in AXES if ax in res.nfa}
    return feats, curves


def _video_job(args):
    """Worker: native crops of one video (one decode pass)."""
    rel_path, root, rows, s = args
    det = ResamplingDetector(s)
    out = {}
    wanted = {int(r["frame_index"]) for r in rows}
    frames = {}
    err = None
    try:
        for idx, bgr in iter_frames_at(Path(root) / rel_path, wanted):
            frames[idx] = bgr
    except (VideoReadError, ValueError) as exc:
        err = str(exc)
    for r in rows:
        sid = r["sample_id"]
        if bool(r.get("crop_padded", False)):
            out[sid] = ({"status": "padded"}, {})
            continue
        bgr = frames.get(int(r["frame_index"]))
        if bgr is None:
            out[sid] = ({"status": "read_error", "error": err or "frame not decoded"}, {})
            continue
        x0, y0, x1, y1 = (int(r[k]) for k in ("crop_x0", "crop_y0", "crop_x1", "crop_y1"))
        rgb = cv2.cvtColor(np.ascontiguousarray(bgr[y0:y1, x0:x1]), cv2.COLOR_BGR2RGB)
        try:
            feats, curves = _measure(det, s, rgb, r["compression"])
            feats["status"] = "ok"
            out[sid] = (feats, curves)
        except ValueError as exc:
            out[sid] = ({"status": "too_small", "error": str(exc)}, {})
    return out


def _control_job(args):
    """Worker: positive control on stored 224 crops (already decoded RGB arrays)."""
    items, s = args
    det = ResamplingDetector(s)
    out = {}
    for sid, crop, compression, side in items:
        try:
            # the 224 crop is a fresh resize (no further compression) -> analysed as uncompressed
            feats, curves = _measure(det, s, crop, "c0", resize_from=int(side))
            feats["status"] = "ok"
            out[sid] = (feats, curves)
        except ValueError as exc:
            out[sid] = ({"status": "too_small", "error": str(exc)}, {})
    return out


def _pack_curves(sample_ids, per_source: dict[str, dict]) -> dict[str, np.ndarray]:
    """Concatenate variable-length curves: key -> data, key_offsets ([n+1], row i = data[o[i]:o[i+1]])."""
    payload = {}
    for src, curves_by_id in per_source.items():
        for ax in AXES:
            parts = [curves_by_id.get(sid, {}).get(ax, np.zeros(0, np.float32)) for sid in sample_ids]
            if not any(len(p) for p in parts):
                continue
            payload[f"lognfa_{src}_{ax}"] = np.concatenate(parts).astype(np.float32)
            payload[f"lognfa_{src}_{ax}_offsets"] = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)
    return payload


def _write_npz(path: Path, sample_ids, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.savez(fh, sample_id=np.asarray(list(sample_ids), dtype=str), **payload)
    os.replace(tmp, path)


def _rows_to_table(rows: pd.DataFrame, results: dict[str, dict], id_cols) -> pd.DataFrame:
    table = rows[id_cols].copy().reset_index(drop=True)
    for src, by_id in results.items():
        recs = [by_id.get(sid, ({"status": "not_run"}, {}))[0] for sid in table["sample_id"]]
        df = pd.DataFrame(recs)
        df.columns = [f"rs_{src}_{c}" for c in df.columns]
        table = pd.concat([table, df.reset_index(drop=True)], axis=1)
    return table


def run_extract(cfg: dict, workers: int = 1, progress: bool = True, max_shards: int | None = None) -> dict:
    from ..pipeline import dataset_root

    s = settings(cfg)
    store = FaceCropStore(faces_dir(cfg))
    ok = store.ok
    faces_hashes = sorted(store.meta["config_hash"].dropna().unique().tolist())
    chash = config_hash({"branch": BRANCH, "version": VERSION, "settings": s, "faces": faces_hashes})
    bdir = branch_dir(cfg, BRANCH)
    shards = sorted(int(x) for x in ok["shard"].unique())
    if max_shards:
        shards = shards[:max_shards]
    pending = [x for x in shards if not _shard_done(bdir, x, chash)]
    sources = [x for x in s["sources"]]
    log.info("resampling: %d crops, %d shards, %d pending, sources=%s, variant=%s (config %s)",
             len(ok), len(shards), len(pending), sources, s["variant"], chash)
    id_cols = [c for c in ID_COLUMNS if c in ok.columns]
    root = dataset_root(cfg)
    t0 = time.time()
    n_src = len([x for x in ("native", "control") if x in sources])
    total = int(ok["shard"].isin(pending).sum()) * n_src
    done = 0

    def tick(n: int, what: str) -> None:
        nonlocal done
        done += n
        log.info("[progress] %d/%d crop analyses (%.1f%%) - %s, %.0fs elapsed", done, total,
                 100.0 * done / max(total, 1), what, time.time() - t0)

    pool = Pool(workers) if workers > 1 else None
    try:
        for sh in tqdm(pending, desc="resampling shards", unit="shard", disable=not progress, mininterval=2):
            rows = ok[ok["shard"] == sh].sort_values("shard_row").reset_index(drop=True)
            results, curves = {}, {}
            if "native" in sources:
                jobs = [(rel, str(root), g.to_dict("records"), s) for rel, g in rows.groupby("rel_path", sort=True)]
                merged = {}
                for part in (pool.imap_unordered(_video_job, jobs) if pool else map(_video_job, jobs)):
                    merged.update(part)
                    tick(len(part), f"shard {sh} native video")
                results["native"] = merged
                curves["native"] = {k: v[1] for k, v in merged.items()}
            if "control" in sources:
                arr = store.shard_array(sh)
                items = [(r.sample_id, np.asarray(arr[int(r.shard_row)]), r.compression,
                          int(rows.loc[i, "crop_side"])) for i, r in enumerate(rows.itertuples())]
                n_chunks = max(1, workers * 4)
                chunks = [(items[i::n_chunks], s) for i in range(n_chunks) if items[i::n_chunks]]
                merged = {}
                for part in (pool.imap_unordered(_control_job, chunks) if pool else map(_control_job, chunks)):
                    merged.update(part)
                    tick(len(part), f"shard {sh} control chunk")
                results["control"] = merged
                curves["control"] = {k: v[1] for k, v in merged.items()}
            table = _rows_to_table(rows, results, id_cols)
            table["config_hash"] = chash
            pq, npz = shard_files(bdir, sh)
            if s.get("store_curves", True):
                _write_npz(npz, table["sample_id"], _pack_curves(table["sample_id"].tolist(), curves))
            atomic_write_df(table, pq)
            log.info("resampling shard %d: %d rows, status %s", sh, len(table),
                     {src: table[f"rs_{src}_status"].value_counts().to_dict() for src in results})
    finally:
        if pool:
            pool.close()
            pool.join()
    return merge_branch(cfg, BRANCH, shards, chash, time.time() - t0)


def load_curves(cfg: dict, source: str, axis: str) -> dict[str, np.ndarray]:
    """sample_id -> log10 NFA curve for one source/axis, over the merged shards."""
    bdir = branch_dir(cfg, BRANCH)
    feats = pd.read_parquet(bdir / "features.parquet", columns=["shard"])
    out = {}
    for sh in sorted(int(x) for x in feats["shard"].unique()):
        npz = shard_files(bdir, sh)[1]
        if not npz.is_file():
            continue
        with np.load(npz) as z:
            key = f"lognfa_{source}_{axis}"
            if key not in z.files:
                continue
            data, off, ids = z[key], z[f"{key}_offsets"], z["sample_id"]
            for i, sid in enumerate(ids):
                if off[i + 1] > off[i]:
                    out[str(sid)] = data[off[i]:off[i + 1]]
    return out
