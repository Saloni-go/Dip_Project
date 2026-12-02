"""Clip sampling, one face window per clip, and temporal features for every usable video.

Uses the study's frame manifest only for WHICH videos belong to a target (original + usable fakes, the same
pairs as every other analysis) and their common frame range; the frames themselves are new: n_clips clips of
clip_length consecutive frames, at identical indices in the original and in every fake.

Per target: (1) read the first, middle and last frame of every clip from the ORIGINAL video and detect the face
(middle frame first); (2) one crop window per clip (1.3x enlarged square, shifted inside the frame, as in
faces/), applied to every frame of that clip in the original and in all fakes; (3) clip features
(features.clip_features). Frames are cropped while streaming, so no full-resolution clip is held in memory.
With dataset.frame_map (fakes not index-aligned, DFD): clip starts are fake frame indices whose 8 frames map to 8
consecutive original frames (aligned_clip_starts); the original's clip is read from j(start).

With box_source=self, each video supplies its own fixed window for each clip. Only one clip is buffered
at a time so detection and extraction can share a single decode pass per video.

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


def aligned_clip_starts(fmap: dict[int, int], n_clips: int, clip_length: int, margin: int = 0) -> np.ndarray:
    """Clip starts (fake frame indices) for a fake that is not index-aligned with its original (DFD, frame map
    k -> j(k)). A start s is admissible only if all clip_length fake frames s..s+L-1 have a match AND the matches
    are consecutive original frames, j(s+i) = j(s) + i - so the real and the fake clip cover the same moments at
    the same time step (a skipped or repeated fake frame would otherwise look like flicker). The range of
    admissible starts is cut into n_clips equal segments; per segment the admissible start nearest its centre is
    taken, skipping starts that would overlap an earlier clip."""
    L = int(clip_length)
    keys = np.array(sorted(fmap), dtype=np.int64)
    if len(keys) < L:
        return np.empty(0, dtype=np.int64)
    ok = [int(k) for k in keys if all(fmap.get(int(k) + i) == fmap[int(k)] + i for i in range(L))]
    lo, hi = keys.min() + int(margin), keys.max() - int(margin) - L + 1
    cand = np.array([k for k in ok if lo <= k <= hi], dtype=np.int64)
    if not len(cand):
        return np.empty(0, dtype=np.int64)
    seg = (cand.max() - cand.min() + 1) / int(n_clips)
    chosen: list[int] = []
    for i in range(int(n_clips)):
        a, b = cand.min() + i * seg, cand.min() + (i + 1) * seg
        inseg = cand[(cand >= a) & (cand < b)]
        if not len(inseg):
            continue
        for c in inseg[np.argsort(np.abs(inseg - (a + b) / 2))]:
            if all(abs(int(c) - x) >= L and abs(fmap[int(c)] - fmap[x]) >= L for x in chosen):
                chosen.append(int(c))
                break
    return np.array(sorted(chosen), dtype=np.int64)


def _init_worker(fcfg: dict) -> None:
    global _DET
    cv2.setNumThreads(1)
    _DET = build_detector(fcfg, threads=1)


def _rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _probe_frames(start: int, length: int) -> tuple[int, int, int]:
    return start + length // 2, start, start + length - 1


def _select_box(frames, candidates, fcfg, detector):
    for index in candidates:
        frame = frames[index]
        det, _, _ = select_face(detector.detect([_rgb(frame)])[0], float(fcfg["min_confidence"]), fcfg["select"])
        if det is not None:
            h, w = frame.shape[:2]
            box = crop_box_for(det.box, w, h, float(fcfg["enlarge"]), fcfg["boundary"])
            return box, {"det_frame": index, "det_prob": det.prob}
    return None, {}


def _boxes(path, starts, L, fcfg, detector) -> tuple[dict, dict]:
    probe = {int(s): _probe_frames(int(s), L) for s in starts}
    wanted = sorted({i for v in probe.values() for i in v})
    frames = dict(iter_frames_at(path, wanted))
    boxes, info = {}, {}
    for s, cands in probe.items():
        box, details = _select_box(frames, cands, fcfg, detector)
        if box is not None:
            boxes[s], info[s] = box, details
    return boxes, info


def _rgb_crop(frame, box, out_size, interpolation):
    crop, _ = extract_crop(frame, box, out_size, interpolation)
    return _rgb(crop)


def _video_crops(path, starts, L, boxes, out_size, interp) -> dict[int, list[np.ndarray]]:
    wanted = {int(s) + k: int(s) for s in starts if int(s) in boxes for k in range(L)}
    crops: dict[int, list] = {int(s): [] for s in starts if int(s) in boxes}
    for fi, bgr in iter_frames_at(path, wanted.keys()):
        s = wanted[fi]
        crops[s].append(_rgb_crop(bgr, boxes[s], out_size, interp))
    return crops


def _self_video_crops(path, starts, length, fcfg, detector):
    wanted = {index: int(start) for start in starts for index in range(start, start + length)}
    crops, boxes, info, frames = {}, {}, {}, {}
    for index, frame in iter_frames_at(path, wanted):
        start = wanted[index]
        frames[index] = frame
        if index == start + length - 1:
            box, details = _select_box(frames, _probe_frames(start, length), fcfg, detector)
            if box is not None:
                crops[start] = [_rgb_crop(frame, box, int(fcfg["output_size"]), fcfg["interpolation"])
                                for frame in frames.values()]
                boxes[start], info[start] = box, details
            frames.clear()
    return crops, boxes, info


def _clip_records(target, starts, video_starts, boxes, info, compression):
    for c, start in enumerate(starts):
        frame = video_starts[int(start)]
        box = boxes.get(frame)
        yield {"target_id": target, "clip": c, "clip_start": int(start), "status": "ok" if box else "no_face",
               "box_compression": compression,
               **({"crop_x0": box.x0, "crop_y0": box.y0, "crop_side": box.side, "crop_shifted": box.shifted,
                   **info[frame]} if box else {})}


def _feature_rows(video, target, starts, video_starts, crops, length, tc):
    for c, start in enumerate(starts):
        frame = video_starts[int(start)]
        frames = crops.get(frame)
        if not frames or len(frames) != length:
            continue
        feats = clip_features(frames, float(tc["inner_frac"]), tuple(tc["band"]))
        yield {"sample_id": f"{video['compression']}/{video['method']}/{target}/clip{c:02d}",
               "match_key": f"{video['compression']}/{target}/clip{c:02d}", "target_id": target,
               "source_id": video["source_id"], "role": video["role"], "method": video["method"],
               "compression": video["compression"], "split": video.get("split"), "rel_path": video["rel_path"],
               "clip": c, "clip_start": int(start), "video_clip_start": frame,
               "frame_index": frame + length // 2, **feats}


def _self_target(videos, root, target, starts, starts_by_role, length, tc, fcfg, detector):
    rows, clips = [], []
    for video in videos:
        identity = {key: video[key] for key in ("role", "method", "rel_path")}
        video_starts = starts_by_role[video["role"]]
        try:
            crops, boxes, info = _self_video_crops(root / video["rel_path"], video_starts.values(),
                                                  length, fcfg, detector)
        except VideoReadError as exc:
            log.warning("%s: %s", video["rel_path"], exc)
            clips.extend({**identity, "target_id": target, "clip": c, "clip_start": int(start),
                          "box_compression": video["compression"], "status": "read_error", "error": str(exc)}
                         for c, start in enumerate(starts))
            continue
        clips.extend({**identity, **record, "video_clip_start": video_starts[record["clip_start"]]}
                     for record in _clip_records(target, starts, video_starts, boxes, info, video["compression"]))
        rows.extend(_feature_rows(video, target, starts, video_starts, crops, length, tc))
    return rows, clips


def _target_job(args):
    target, videos, root, tc, fcfg, detector, fmap = args
    det = detector if detector is not None else _DET
    L, n_common = int(tc["clip_length"]), int(min(v["n_frames_common"] for v in videos))
    if fmap is not None:   # fake not index-aligned: clip starts are fake indices, originals read at j(start)
        starts = aligned_clip_starts(fmap, int(tc["n_clips"]), L, int(tc["margin_frames"]))
    else:
        starts = clip_starts(n_common, int(tc["n_clips"]), L, int(tc["margin_frames"]))

    fake_starts = {int(s): int(s) for s in starts}
    original_starts = {s: int(fmap[s]) for s in fake_starts} if fmap is not None else fake_starts
    starts_by_role = {"original": original_starts, "manipulated": fake_starts}
    if tc.get("box_source", "original") == "self":
        return _self_target(videos, root, target, starts, starts_by_role, L, tc, fcfg, det)
    ref = tc.get("box_reference")
    originals = [v for v in videos if v["role"] == "original"]
    orig = next((v for v in originals if ref and v["compression"] == ref), originals[0])
    try:
        boxes, info = _boxes(root / orig["rel_path"], original_starts.values(), L, fcfg, det)
    except VideoReadError as exc:
        return [], [{"target_id": target, "clip_start": int(s), "status": "read_error", "error": str(exc)} for s in starts]
    clips = [{**record, "original_clip_start": original_starts[record["clip_start"]]}
             for record in _clip_records(target, starts, original_starts, boxes, info, orig["compression"])]
    rows = []
    for video in videos:
        video_starts = starts_by_role[video["role"]]
        video_boxes = {video_starts[s]: boxes[frame] for s, frame in original_starts.items() if frame in boxes}
        try:
            crops = _video_crops(root / video["rel_path"], video_starts.values(), L, video_boxes,
                                 int(fcfg["output_size"]), fcfg["interpolation"])
        except VideoReadError as exc:
            log.warning("%s: %s", video["rel_path"], exc)
            continue
        rows.extend(_feature_rows(video, target, starts, video_starts, crops, L, tc))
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
    box_source = tc.get("box_source", "original")
    if box_source not in {"original", "self"}:
        raise ValueError("temporal.box_source must be original or self")
    if box_source == "self" and tc.get("box_reference"):
        raise ValueError("temporal.box_reference requires temporal.box_source=original")
    out = branch_dir(cfg, "temporal")
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_table(output_paths(cfg)["manifest"])
    groups = video_groups(manifest, tc.get("targets"), across_levels=bool(tc.get("box_reference")))
    root = dataset_root(cfg)
    fmaps = None
    if cfg["dataset"].get("frame_map", {}).get("enabled"):
        from ..pipeline import _frame_map_path
        fm = read_table(_frame_map_path(cfg))
        fm = fm[fm["valid"].astype(bool)]
        fmaps = {str(t): dict(zip(g["fake_index"].astype(int), g["orig_index"].astype(int)))
                 for t, g in fm.groupby("target_id")}
        groups = [(t, v) for t, v in groups if t in fmaps]
    workers = max(1, min(workers, len(groups))) if detector is None else 1
    log.info("temporal: %d targets, %d videos, %d clips x %d frames, %d workers", len(groups),
             sum(len(v) for _, v in groups), int(tc["n_clips"]), int(tc["clip_length"]), workers)
    t0 = time.time()
    if workers == 1 and detector is None and groups:
        cv2.setNumThreads(1)
        detector = build_detector(fcfg, threads=1)
    jobs = [(t, v, root, tc, fcfg, detector, fmaps[t] if fmaps is not None else None) for t, v in groups]
    rows, clips = [], []
    if workers > 1 and detector is None:
        with Pool(workers, initializer=_init_worker, initargs=(fcfg,)) as pool:
            for n, (r, c) in enumerate(pool.imap_unordered(_target_job, jobs), 1):
                rows += r
                clips += c
                log.info("[progress] %d/%d targets (%.0fs)", n, len(jobs), time.time() - t0)
    else:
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
