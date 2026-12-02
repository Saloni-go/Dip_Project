"""Common face preprocessing: manifest frames -> detection -> 1.3x square crop -> 224x224 RGB.

Pair consistency (box_source):
  original : the face is detected on the ORIGINAL frame and the very same crop
             window is applied to every manipulated frame with the same
             match_key -> pixel-aligned real/fake crops (default; needed for
             paired difference statistics). Fakes are still run through the
             detector for QA (own confidence + IoU with the original box).
  self     : every video is detected independently (as in Marini et al.).
Every manifest row produces exactly one metadata row; failures carry a status.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import resolve_path
from ..utils.io import atomic_write_df, atomic_write_json, read_table, to_json
from ..video.reader import VideoReadError, iter_frames_at
from .detectors import build_detector, select_face
from .geometry import crop_box_for, extract_crop, iou
from .store import CHANNEL_ORDER, shard_done, shard_paths, write_shard

log = logging.getLogger(__name__)

STATUS_OK = "ok"
FAIL_STATUSES = ("no_face", "no_reference_box", "read_error")
META_COLUMNS = [
    "sample_id", "match_key", "target_id", "source_id", "role", "method", "compression", "rel_path", "frame_index",
    "timestamp_s", "split", "status", "detail", "frame_w", "frame_h", "n_faces", "n_faces_confident", "det_prob",
    "face_x1", "face_y1", "face_x2", "face_y2", "box_source", "self_det_prob", "self_iou_with_crop_source",
    "enl_cx", "enl_cy", "enl_side", "crop_x0", "crop_y0", "crop_x1", "crop_y1", "crop_side", "crop_shifted",
    "crop_shrunk", "crop_padded", "resize_interp", "resize_scale", "out_size", "channel_order", "shard", "shard_row",
    "config_hash", "detector"]


def faces_dir(cfg: dict) -> Path:
    return resolve_path(cfg["outputs"]["dir"]) / "faces"


def preprocess_config_hash(fcfg: dict, manifest_hash: str, detector_version: str) -> str:
    keys = ("detector", "mtcnn", "min_confidence", "select", "box_source", "enlarge", "boundary", "output_size",
            "interpolation", "targets_per_shard", "box_reference")
    payload = {k: fcfg.get(k) for k in keys} | {"manifest": manifest_hash, "detector_version": detector_version}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def assign_shards(manifest: pd.DataFrame, targets_per_shard: int) -> list[list[str]]:
    targets = sorted(manifest["target_id"].unique())
    return [targets[i:i + targets_per_shard] for i in range(0, len(targets), targets_per_shard)]


def _read_frames(path: Path, indices) -> tuple[dict[int, np.ndarray], str | None]:
    frames, err = {}, None
    try:
        for idx, bgr in iter_frames_at(path, indices):
            frames[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except (VideoReadError, ValueError) as exc:
        err = str(exc)
    return frames, err


def _detect(detector, frames: dict[int, np.ndarray], batch_size: int) -> dict[int, list]:
    idx = sorted(frames)
    out = {}
    for i in range(0, len(idx), batch_size):
        chunk = idx[i:i + batch_size]
        for k, dets in zip(chunk, detector.detect([frames[j] for j in chunk])):
            out[k] = dets
    return out


def _process_video(rows: pd.DataFrame, root: Path, detector, fcfg: dict, ref: dict | None, detect: bool,
                   box_label: str = "original"):
    """Return (records, crops, ref_map). ref maps frame_index -> crop source info of the original."""
    rows = rows.sort_values("frame_index")
    rel = rows["rel_path"].iloc[0]
    frames, err = _read_frames(root / rel, rows["frame_index"].tolist())
    dets = _detect(detector, frames, int(fcfg["batch_size"])) if detect and frames else {}
    scale, boundary, size = float(fcfg["enlarge"]), fcfg["boundary"], int(fcfg["output_size"])
    records, crops, ref_map = [], [], {}
    for r in rows.to_dict("records"):
        fi = int(r["frame_index"])
        # key of the crop-window reference: the matched moment (= frame_index unless a frame map is used)
        mk = int(r["match_frame"]) if pd.notna(r.get("match_frame")) else fi
        rec = {k: r.get(k) for k in ("sample_id", "match_key", "target_id", "source_id", "role", "method",
                                     "compression", "rel_path", "frame_index", "timestamp_s", "split")}
        rec.update(status=None, detail=None, shard_row=-1, out_size=size, channel_order=CHANNEL_ORDER,
                   detector=detector.name)
        frame = frames.get(fi)
        if frame is None:
            rec.update(status="read_error", detail=err or "frame not decoded")
            records.append(rec)
            continue
        h, w = frame.shape[:2]
        rec.update(frame_w=w, frame_h=h)
        sel = None
        if fi in dets:
            sel, n_conf, n_all = select_face(dets[fi], float(fcfg["min_confidence"]), fcfg["select"])
            rec.update(n_faces=n_all, n_faces_confident=n_conf, det_prob=sel.prob if sel else None)
        if ref is not None:  # manipulated frame, crop window taken from the original frame
            src = ref.get(mk)
            if sel is not None:
                rec["self_det_prob"] = sel.prob
            if src is None:
                rec.update(status="no_reference_box", detail="no usable crop on the original frame")
                records.append(rec)
                continue
            face_box, cb = src
            if cb.x1 > w or cb.y1 > h or cb.x0 < 0 or cb.y0 < 0:
                rec.update(status="reference_box_out_of_frame", detail=f"window {cb} does not fit {w}x{h}")
                records.append(rec)
                continue
            rec["box_source"] = box_label
            if sel is not None:
                rec["self_iou_with_crop_source"] = iou(sel.box, face_box)
        else:
            if sel is None:
                n = rec.get("n_faces") or 0
                rec.update(status="no_face", detail=f"{n} detections, none >= {fcfg['min_confidence']}")
                records.append(rec)
                continue
            face_box = sel.box
            cb = crop_box_for(face_box, w, h, scale, boundary)
            rec["box_source"] = "self"
            ref_map[mk] = (face_box, cb)
        crop, interp = extract_crop(frame, cb, size, fcfg["interpolation"])
        cx, cy = (face_box[0] + face_box[2]) / 2, (face_box[1] + face_box[3]) / 2
        rec.update(status=STATUS_OK, face_x1=face_box[0], face_y1=face_box[1], face_x2=face_box[2],
                   face_y2=face_box[3], enl_cx=cx, enl_cy=cy, enl_side=cb.enlarged_side, crop_x0=cb.x0,
                   crop_y0=cb.y0, crop_x1=cb.x1, crop_y1=cb.y1, crop_side=cb.side, crop_shifted=cb.shifted,
                   crop_shrunk=cb.shrunk, crop_padded=cb.padded, resize_interp=interp, resize_scale=size / cb.side,
                   shard_row=len(crops))
        crops.append(crop)
        records.append(rec)
    return records, crops, ref_map


def process_targets(manifest: pd.DataFrame, targets, root: Path, detector, fcfg: dict):
    """box_reference (faces config):
      per_compression (default) - the original video of EACH compression level is detected on its own
      <compression>, e.g. c0  - the crop windows detected on the original at that level are reused for
                                every video of the other levels (same target and frame index), so crops
                                are spatially identical across compression levels; the original at the
                                other levels is still run through the detector for QA (self_det_prob, IoU).
    """
    records, crops = [], []
    box_source = fcfg["box_source"]
    qa = bool(fcfg.get("detect_on_manipulated", True))
    ref_comp = fcfg.get("box_reference", "per_compression")
    ref_comp = None if ref_comp in (None, "per_compression") else ref_comp
    for target in targets:
        tm = manifest[manifest["target_id"] == target]
        comps = sorted(tm["compression"].unique(), key=lambda c: (c != ref_comp, c))
        ref_by_comp: dict = {}
        for comp in comps:
            cm = tm[tm["compression"] == comp]
            cross = ref_comp is not None and comp != ref_comp and ref_comp in ref_by_comp and box_source == "original"
            orig = cm[cm["role"] == "original"]
            ref = ref_by_comp[ref_comp] if cross else None
            for rel, vm in [(r, g) for r, g in orig.groupby("rel_path")] + \
                           [(r, g) for r, g in cm[cm["role"] == "manipulated"].groupby("rel_path", sort=True)]:
                is_orig = vm["role"].iloc[0] == "original"
                if cross:
                    use_ref, label = ref, f"reference_{ref_comp}"
                else:
                    use_ref = None if (is_orig or box_source == "self") else (ref or {})
                    label = "original"
                recs, cr, ref_map = _process_video(vm, root, detector, fcfg, use_ref,
                                                   detect=is_orig or box_source == "self" or qa, box_label=label)
                for rec in recs:
                    if rec["shard_row"] >= 0:
                        rec["shard_row"] += len(crops)
                crops.extend(cr)
                records.extend(recs)
                if is_orig and not cross:
                    ref = ref_map
            if not cross:
                ref_by_comp[comp] = ref
    size = int(fcfg["output_size"])
    arr = np.stack(crops) if crops else np.zeros((0, size, size, 3), np.uint8)
    return pd.DataFrame(records).reindex(columns=META_COLUMNS), arr


def _pair_consistency(faces: pd.DataFrame) -> pd.DataFrame:
    o = faces[faces["role"] == "original"][["match_key", "status"]].rename(columns={"status": "original_status"})
    m = faces[faces["role"] == "manipulated"][["match_key", "method", "target_id", "frame_index", "status",
                                                "crop_x0", "crop_y0", "crop_side"]]
    pc = m.rename(columns={"status": "manipulated_status"}).merge(o, on="match_key", how="left")
    pc["original_status"] = pc["original_status"].fillna("unmatched")
    pc["both_ok"] = (pc["original_status"] == STATUS_OK) & (pc["manipulated_status"] == STATUS_OK)
    return pc


def summarize(faces: pd.DataFrame, pc: pd.DataFrame) -> dict:
    ok = faces[faces["status"] == STATUS_OK]
    own = ok[ok["box_source"] == "self"]
    ratio = (own["enl_side"] / np.maximum(own["face_x2"] - own["face_x1"], own["face_y2"] - own["face_y1"]))
    by = faces.groupby(["role", "method"])["status"].value_counts().unstack(fill_value=0)
    return {
        "n_rows": int(len(faces)), "n_crops": int(len(ok)),
        "status_counts": {k: int(v) for k, v in faces["status"].value_counts().items()},
        "status_by_method": {f"{r}/{m}": {k: int(v) for k, v in row.items() if v} for (r, m), row in by.iterrows()},
        "detection_rate_original": float((faces[faces["role"] == "original"]["status"] == STATUS_OK).mean())
        if (faces["role"] == "original").any() else None,
        "det_prob": {"min": float(ok["det_prob"].min()), "median": float(ok["det_prob"].median())} if len(ok) else None,
        "enlarge_ratio": {"min": float(ratio.min()), "max": float(ratio.max())} if len(own) else None,
        "crops_shifted": int(ok["crop_shifted"].astype(bool).sum()),
        "crops_shrunk": int(ok["crop_shrunk"].astype(bool).sum()),
        "crops_padded": int(ok["crop_padded"].astype(bool).sum()),
        "crop_side_px": {"min": int(ok["crop_side"].min()), "median": float(ok["crop_side"].median()),
                         "max": int(ok["crop_side"].max())} if len(ok) else None,
        "resize_interp": {k: int(v) for k, v in ok["resize_interp"].value_counts().items()},
        "multi_face_frames": int((faces["n_faces_confident"].fillna(0) > 1).sum()),
        "fake_self_detect_iou": {"median": float(faces["self_iou_with_crop_source"].median()),
                                 "below_0.5": int((faces["self_iou_with_crop_source"] < 0.5).sum())}
        if faces["self_iou_with_crop_source"].notna().any() else None,
        "pairs": {"total": int(len(pc)), "both_ok": int(pc["both_ok"].sum()),
                  "unmatched": int((pc["original_status"] == "unmatched").sum())},
    }


def run_preprocess(cfg: dict, detector=None, max_targets: int | None = None, progress: bool = True) -> dict:
    from ..pipeline import dataset_root, output_paths, resolve_workers

    fcfg = cfg["faces"]
    P = output_paths(cfg)
    if not P["manifest"].is_file():
        raise FileNotFoundError(f"{P['manifest']} missing - run prepare_dataset.py first")
    variant = cfg["sampling"].get("manifest_variant", "uniform")
    mpath = P["manifest"] if variant == "uniform" else P["manifest"].with_name(f"frame_manifest_{variant}.parquet")
    if not mpath.is_file():
        raise FileNotFoundError(f"{mpath} missing (sampling.manifest_variant={variant})")
    manifest = read_table(mpath)
    if max_targets:
        manifest = manifest[manifest["target_id"].isin(sorted(manifest["target_id"].unique())[:max_targets])]
    if variant != "uniform":
        from ..utils.io import df_content_hash
        mhash = f"{variant}:{df_content_hash(manifest)}"
    else:
        mhash = json.loads(P["manifest_meta"].read_text())["content_sha256"] if P["manifest_meta"].is_file() else "?"
    root, out = dataset_root(cfg), faces_dir(cfg)
    shards = assign_shards(manifest, int(fcfg["targets_per_shard"]))
    det_version = getattr(detector, "version", None) if detector else None
    if detector is None and fcfg["detector"] == "mtcnn":
        try:
            import facenet_pytorch, torch  # noqa: E401
            det_version = f"facenet-pytorch {getattr(facenet_pytorch, '__version__', '?')}, torch {torch.__version__}"
        except ImportError:
            det_version = "unavailable"
    chash = preprocess_config_hash(fcfg, mhash, str(det_version or fcfg["detector"]))
    pending = [i for i in range(len(shards)) if not shard_done(out, i, chash)]
    log.info("faces: %d targets in %d shards, %d pending (config %s, root %s)", manifest["target_id"].nunique(),
             len(shards), len(pending), chash, root)
    if pending and detector is None:
        detector = build_detector(fcfg, threads=resolve_workers(cfg))
    t0 = time.time()
    for i in tqdm(pending, desc="face shards", unit="shard", disable=not progress, mininterval=2):
        meta, crops = process_targets(manifest, shards[i], root, detector, fcfg)
        meta["shard"] = i
        meta["config_hash"] = chash
        write_shard(out, i, crops, meta)
        log.info("shard %d/%d: %d rows, %d crops, failures=%s", i + 1, len(shards), len(meta), len(crops),
                 meta.loc[meta["status"] != STATUS_OK, "status"].value_counts().to_dict())
    return merge_shards(cfg, n_shards=len(shards), config_hash=chash, elapsed=time.time() - t0)


def merge_shards(cfg: dict, n_shards: int, config_hash: str, elapsed: float = 0.0) -> dict:
    out = faces_dir(cfg)
    parts = [pd.read_parquet(shard_paths(out, i)[1]) for i in range(n_shards)]
    faces = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=META_COLUMNS)
    for c in ("crop_shifted", "crop_shrunk", "crop_padded"):
        faces[c] = faces[c].eq(True)  # None (no crop) -> False, no dtype downcasting
    atomic_write_df(faces, out / "faces.parquet")
    failed = faces[faces["status"] != STATUS_OK]
    atomic_write_df(failed[["sample_id", "match_key", "role", "method", "target_id", "frame_index", "status",
                            "detail", "n_faces", "det_prob", "rel_path"]], out / "failed_detections.csv")
    pc = _pair_consistency(faces)
    atomic_write_df(pc, out / "pair_consistency.csv")
    summary = summarize(faces, pc) | {"config_hash": config_hash, "n_shards": n_shards,
                                      "elapsed_s": round(elapsed, 1), "faces_config": cfg["faces"],
                                      "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    atomic_write_json(summary, out / "summary.json")
    log.info("faces: %d rows, %d crops, status %s, pairs both_ok %d/%d", summary["n_rows"], summary["n_crops"],
             summary["status_counts"], summary["pairs"]["both_ok"], summary["pairs"]["total"])
    return summary
