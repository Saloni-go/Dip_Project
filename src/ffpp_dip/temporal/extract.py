"""Clip sampling, one face window per clip, and temporal features for every usable video.

Uses the study's frame manifest only for WHICH videos belong to a target (original + usable fakes, the same
pairs as every other analysis) and their common frame range; the frames themselves are new: n_clips clips of
clip_length consecutive frames, at identical indices in the original and in every fake.

Per target: (1) read the first, middle and last frame of every clip from the ORIGINAL video and detect the face
(middle frame first); (2) one crop window per clip (1.3x enlarged square, shifted inside the frame, as in
faces/), applied to every frame of that clip in the original and in all fakes; (3) clip features
(features.clip_features). Frames are cropped while streaming, so no full-resolution clip is held in memory.

Output (<outputs.dir>/<branch_dirs.temporal or "temporal">/):
  features.parquet   one row per (video, clip): ids + ts_* (clip-mean per-frame statistics, family tstatic)
                     + tp_* (temporal features, family temporal)
  clips.csv          every planned clip with status (ok | no_face | read_error), crop window, detection prob
  summary.json
"""
from __future__ import annotations

import logging
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from ..analysis.runner import branch_dir
from ..config import REPO_ROOT
from ..faces.detectors import build_detector, select_face
from ..faces.geometry import crop_box_for, extract_crop
from ..utils.io import atomic_write_df, atomic_write_json, git_state, read_table
from ..video.reader import VideoReadError, iter_frames_at
from .features import clip_features

log = logging.getLogger(__name__)
_DET = None


def clip_starts(n_common: int, n_clips: int, clip_length: int, margin: int = 0) -> np.ndarray:
    """Start frames of up to n_clips disjoint clips: [margin, n_common - margin) is cut into equal segments and
    one clip is centred in each (fewer clips when the video is too short for n_clips)."""
    span = int(n_common) - 2 * int(margin)
    k = min(int(n_clips), span // int(clip_length)) if span > 0 else 0
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    seg = span // k
    return np.array([int(margin) + i * seg + (seg - int(clip_length)) // 2 for i in range(k)], dtype=np.int64)


def _init_worker(fcfg: dict) -> None:
    global _DET
    cv2.setNumThreads(1)
    _DET = build_detector(fcfg, threads=1)


def _rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _boxes(path, starts, L, fcfg, detector) -> tuple[dict, dict]:
    probe = {}
    for s in starts:
        mid = int(s) + L // 2
        probe[int(s)] = [mid, int(s), int(s) + L - 1]
    wanted = sorted({i for v in probe.values() for i in v})
    frames = {i: _rgb(f) for i, f in iter_frames_at(path, wanted)}
    boxes, info = {}, {}
    for s, cands in probe.items():
        for fi in cands:
            fr = frames[fi]
            det, _, _ = select_face(detector.detect([fr])[0], float(fcfg["min_confidence"]), fcfg["select"])
            if det is not None:
                h, w = fr.shape[:2]
                boxes[s] = crop_box_for(det.box, w, h, float(fcfg["enlarge"]), fcfg["boundary"])
                info[s] = {"det_frame": fi, "det_prob": det.prob}
                break
    return boxes, info


def _video_crops(path, starts, L, boxes, out_size, interp) -> dict[int, list[np.ndarray]]:
    wanted = {int(s) + k: int(s) for s in starts if int(s) in boxes for k in range(L)}
    crops: dict[int, list] = {int(s): [] for s in starts if int(s) in boxes}
    for fi, bgr in iter_frames_at(path, wanted.keys()):
        s = wanted[fi]
        crops[s].append(extract_crop(_rgb(bgr), boxes[s], out_size, interp)[0])
    return crops


def _target_job(args):
    target, videos, root, tc, fcfg, detector = args
    det = detector if detector is not None else _DET
    L, n_common = int(tc["clip_length"]), int(min(v["n_frames_common"] for v in videos))
    starts = clip_starts(n_common, int(tc["n_clips"]), L, int(tc["margin_frames"]))
    ref = tc.get("box_reference")
    originals = [v for v in videos if v["role"] == "original"]
    orig = next((v for v in originals if ref and v["compression"] == ref), originals[0])
    clips, rows = [], []
    try:
        boxes, info = _boxes(root / orig["rel_path"], starts, L, fcfg, det)
    except VideoReadError as exc:
        return [], [{"target_id": target, "clip_start": int(s), "status": "read_error", "error": str(exc)} for s in starts]
    for c, s in enumerate(starts):
        b = boxes.get(int(s))
        clips.append({"target_id": target, "clip": c, "clip_start": int(s), "status": "ok" if b else "no_face",
                      "box_compression": orig["compression"],
                      **({"crop_x0": b.x0, "crop_y0": b.y0, "crop_side": b.side, "crop_shifted": b.shifted,
                          **info[int(s)]} if b else {})})
    for v in videos:
        try:
            crops = _video_crops(root / v["rel_path"], starts, L, boxes, int(fcfg["output_size"]), fcfg["interpolation"])
        except VideoReadError as exc:
            log.warning("%s: %s", v["rel_path"], exc)
            continue
        for c, s in enumerate(starts):
            cr = crops.get(int(s))
            if not cr or len(cr) != L:
                continue
            feats = clip_features(cr, float(tc["inner_frac"]), tuple(tc["band"]))
            rows.append({"sample_id": f"{v['compression']}/{v['method']}/{target}/clip{c:02d}",
                         "match_key": f"{v['compression']}/{target}/clip{c:02d}", "target_id": target,
                         "source_id": v["source_id"], "role": v["role"], "method": v["method"],
                         "compression": v["compression"], "split": v.get("split"), "rel_path": v["rel_path"],
                         "clip": c, "clip_start": int(s), "frame_index": int(s) + L // 2, **feats})
    return rows, clips


def video_groups(manifest: pd.DataFrame, targets=None, across_levels: bool = False) -> list[tuple[str, list[dict]]]:
    """Videos per (level, target); with across_levels, per target over all levels (one crop window per clip,
    detected on the box_reference level's original, reused at every level)."""
    m = manifest
    if targets:
        m = m[m["target_id"].astype(str).isin([str(t) for t in targets])]
    cols = ["rel_path", "role", "method", "compression", "source_id", "n_frames_common", "split", "target_id"]
    vids = m[[c for c in cols if c in m.columns]].drop_duplicates("rel_path")
    out = []
    for key, g in vids.groupby(["target_id"] if across_levels else ["compression", "target_id"], sort=True):
        t = key[-1] if isinstance(key, tuple) else key
        g = (g.assign(_o=(g["role"] != "original").astype(int))
             .sort_values(["compression", "_o", "method"]).drop(columns="_o"))
        out.append((str(t), g.to_dict("records")))
    return out


def run_extract(cfg: dict, detector=None, workers: int = 1) -> dict:
    from ..pipeline import dataset_root, output_paths

    tc, fcfg = cfg["temporal"], cfg["faces"]
    out = branch_dir(cfg, "temporal")
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_table(output_paths(cfg)["manifest"])
    groups = video_groups(manifest, tc.get("targets"), across_levels=bool(tc.get("box_reference")))
    root = dataset_root(cfg)
    log.info("temporal: %d targets, %d videos, %d clips x %d frames, %d workers", len(groups),
             sum(len(v) for _, v in groups), int(tc["n_clips"]), int(tc["clip_length"]), workers)
    t0 = time.time()
    jobs = [(t, v, root, tc, fcfg, detector if workers <= 1 else None) for t, v in groups]
    rows, clips = [], []
    if workers > 1 and detector is None:
        with Pool(workers, initializer=_init_worker, initargs=(fcfg,)) as pool:
            for n, (r, c) in enumerate(pool.imap_unordered(_target_job, jobs), 1):
                rows += r
                clips += c
                log.info("[progress] %d/%d targets (%.0fs)", n, len(jobs), time.time() - t0)
    else:
        if detector is None:
            jobs = [(t, v, root, tc, fcfg, build_detector(fcfg, threads=1)) for t, v, *_ in jobs]
        for n, job in enumerate(jobs, 1):
            r, c = _target_job(job)
            rows += r
            clips += c
            log.info("[progress] %d/%d targets (%.0fs)", n, len(jobs), time.time() - t0)
    feats = pd.DataFrame(rows)
    clips_df = pd.DataFrame(clips)
    if len(feats):
        feats = feats.sort_values(["compression", "target_id", "role", "method", "clip"]).reset_index(drop=True)
    atomic_write_df(feats, out / "features.parquet")
    atomic_write_df(clips_df, out / "clips.csv")
    summary = {"n_targets": len(groups), "n_rows": len(feats),
               "clips_status": clips_df["status"].value_counts().to_dict() if len(clips_df) else {},
               "rows_by_method": feats["method"].value_counts().to_dict() if len(feats) else {},
               "n_features": {"tstatic": sum(c.startswith("ts_") for c in feats.columns),
                              "temporal": sum(c.startswith("tp_") for c in feats.columns)},
               "settings": tc, "faces": {k: fcfg[k] for k in ("detector", "enlarge", "boundary", "output_size")},
               "git": git_state(REPO_ROOT), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "seconds": round(time.time() - t0, 1)}
    atomic_write_json(summary, out / "summary.json")
    log.info("temporal done: %s", {k: summary[k] for k in ("n_rows", "clips_status", "n_features", "seconds")})
    return summary
