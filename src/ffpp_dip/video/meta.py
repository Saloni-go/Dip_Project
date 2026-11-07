"""Per-video metadata: ffprobe (container/stream info) + OpenCV (decodability).

decode_check:
  none  - only open the file and read header values
  first - additionally decode the first frame (cheap; catches truncated/corrupt files)
  full  - stream through every frame with grab() to get the exact decodable frame count
          (one frame in memory at a time; slow for long raw videos)

Results are cached in an append-only JSONL file keyed by (path, size, mtime,
settings), so an interrupted SLURM job resumes where it stopped.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from ..utils.io import to_json

log = logging.getLogger(__name__)
FFPROBE_TIMEOUT_S = 300
META_COLUMNS = ["rel_path", "readable", "decodable", "cv_opened", "n_frames", "n_frames_source", "fps", "width",
                "height", "duration_s", "codec", "pix_fmt", "bit_rate", "container", "n_frames_header_cv",
                "n_frames_ffprobe", "n_frames_decoded", "fps_cv", "fps_ffprobe", "fourcc_cv", "ffprobe_ok",
                "size_bytes", "decode_check", "error"]


def find_ffprobe() -> str | None:
    beside = Path(sys.executable).with_name("ffprobe")  # conda env bin/ (no `conda activate` needed)
    return str(beside) if beside.is_file() else shutil.which("ffprobe")


def _fraction(text) -> float | None:
    try:
        num, den = str(text).split("/")
        return float(num) / float(den) if float(den) else None
    except (ValueError, ZeroDivisionError):
        return None


def _int(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _float(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def ffprobe_video(path: Path, ffprobe: str) -> dict:
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration"
           ":format=duration,bit_rate,format_name", "-of", "json", str(path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=FFPROBE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"ffprobe_ok": False, "ffprobe_error": "timeout"}
    streams = []
    fmt = {}
    if res.returncode == 0:
        try:
            data = json.loads(res.stdout or "{}")
            streams, fmt = data.get("streams") or [], data.get("format") or {}
        except json.JSONDecodeError:
            pass
    if not streams:
        return {"ffprobe_ok": False, "ffprobe_error": (res.stderr.strip() or "no video stream")[:300]}
    s = streams[0]
    return {
        "ffprobe_ok": True,
        "codec": s.get("codec_name"),
        "pix_fmt": s.get("pix_fmt"),
        "width_ffprobe": _int(s.get("width")),
        "height_ffprobe": _int(s.get("height")),
        "fps_ffprobe": _fraction(s.get("avg_frame_rate")) or _fraction(s.get("r_frame_rate")),
        "n_frames_ffprobe": _int(s.get("nb_frames")),
        "duration_ffprobe": _float(s.get("duration")) or _float(fmt.get("duration")),
        "bit_rate": _int(fmt.get("bit_rate")),
        "container": fmt.get("format_name"),
    }


def opencv_probe(path: Path, decode_check: str) -> dict:
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    out = {"cv_opened": bool(cap.isOpened()), "decodable": False, "n_frames_decoded": None}
    try:
        if not out["cv_opened"]:
            out["cv_error"] = "OpenCV could not open the file"
            return out
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        out.update(
            fps_cv=float(cap.get(cv2.CAP_PROP_FPS)) or None,
            n_frames_header_cv=int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT))) or None,
            width_cv=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None,
            height_cv=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None,
            fourcc_cv="".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") or None,
        )
        if decode_check == "none":
            out["decodable"] = None
        elif decode_check == "first":
            ok, frame = cap.read()
            out["decodable"] = bool(ok and frame is not None)
        elif decode_check == "full":
            count = 0
            while cap.grab():
                count += 1
            out["n_frames_decoded"] = count
            out["decodable"] = count > 0
        else:
            raise ValueError(decode_check)
        if out["decodable"] is False:
            out["cv_error"] = "no frame could be decoded"
    finally:
        cap.release()
    return out


def probe_video(path: str | Path, use_ffprobe: bool = True, decode_check: str = "first") -> dict:
    path = Path(path)
    rec: dict = {"decode_check": decode_check, "error": None}
    if not path.is_file():
        rec.update(cv_opened=False, decodable=False, readable=False, error="file not found")
        return rec
    rec["size_bytes"] = path.stat().st_size
    rec.update(opencv_probe(path, decode_check))
    ffprobe = find_ffprobe() if use_ffprobe else None
    if ffprobe:
        rec.update(ffprobe_video(path, ffprobe))
    else:
        rec["ffprobe_ok"] = None

    # canonical values: exact decoded count > ffprobe stream count > OpenCV header estimate
    for src, key in (("decoded", "n_frames_decoded"), ("ffprobe", "n_frames_ffprobe"), ("opencv_header", "n_frames_header_cv")):
        if rec.get(key):
            rec["n_frames"], rec["n_frames_source"] = int(rec[key]), src
            break
    else:
        rec["n_frames"], rec["n_frames_source"] = None, None
    rec["fps"] = rec.get("fps_ffprobe") or rec.get("fps_cv")
    rec["width"] = rec.get("width_ffprobe") or rec.get("width_cv")
    rec["height"] = rec.get("height_ffprobe") or rec.get("height_cv")
    rec["codec"] = rec.get("codec") or rec.get("fourcc_cv")
    rec["duration_s"] = rec["n_frames"] / rec["fps"] if rec["n_frames"] and rec["fps"] else None
    rec["readable"] = bool(rec["cv_opened"] and rec["decodable"] is not False and rec["n_frames"])
    errors = [rec.get("cv_error"), rec.get("ffprobe_error")]
    rec["error"] = "; ".join(e for e in errors if e) or None
    return rec


def _cache_key(rel_path, size, mtime_ns, use_ffprobe, decode_check) -> str:
    return f"{rel_path}|{size}|{mtime_ns}|{int(bool(use_ffprobe))}|{decode_check}"


def _probe_job(args):
    key, rel_path, abs_path, use_ffprobe, decode_check = args
    try:
        rec = probe_video(abs_path, use_ffprobe, decode_check)
    except Exception as exc:  # never let one bad file kill the batch
        rec = {"cv_opened": False, "decodable": False, "readable": False, "error": f"{type(exc).__name__}: {exc}"}
    rec.update(rel_path=rel_path, cache_key=key)
    return rec


def _load_cache(path: Path) -> dict[str, dict]:
    cache = {}
    if path.is_file():
        with open(path) as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    cache[rec["cache_key"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue  # a line cut off by a killed job
    return cache


def collect_metadata(files: pd.DataFrame, root: str | Path, cache_path: str | Path, statuses,
                     use_ffprobe: bool = True, decode_check: str = "first", workers: int = 1,
                     progress: bool = True) -> pd.DataFrame:
    root, cache_path = Path(root), Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    todo = files[files["status"].isin(statuses)]
    jobs = [(_cache_key(r.rel_path, r.size_bytes, r.mtime_ns, use_ffprobe, decode_check), r.rel_path,
             str(root / r.rel_path), use_ffprobe, decode_check) for r in todo.itertuples(index=False)]
    cache = _load_cache(cache_path)
    pending = [j for j in jobs if j[0] not in cache]
    log.info("metadata: %d videos, %d cached, %d to probe (workers=%d, decode_check=%s)",
             len(jobs), len(jobs) - len(pending), len(pending), workers, decode_check)
    if pending:
        with open(cache_path, "a") as fh:
            pool = Pool(workers) if workers > 1 else None
            try:
                results = pool.imap_unordered(_probe_job, pending) if pool else map(_probe_job, pending)
                for rec in tqdm(results, total=len(pending), desc="probe videos", unit="video",
                                disable=not progress, mininterval=2, file=sys.stdout):
                    fh.write(to_json(rec) + "\n")
                    fh.flush()
                    cache[rec["cache_key"]] = rec
            finally:
                if pool:
                    pool.close()
                    pool.join()
    recs = [cache[j[0]] for j in jobs]
    meta = pd.DataFrame(recs).reindex(columns=META_COLUMNS) if recs else pd.DataFrame(columns=META_COLUMNS)
    return meta
