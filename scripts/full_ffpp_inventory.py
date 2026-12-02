#!/usr/bin/env python3
"""Parallel FF++ inventory using only MP4 container metadata for large inputs.

Optional --cache-level adds resumable full downloads for selected levels. Runs
are checkpointed per video. This verifies the inventory, geometry and frame
counts, with no assertions about decoded frames or manipulation effects.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import sys
from threading import local
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ffpp_dip.dataset.splits import expected_sources, load_splits  # noqa: E402

BASE = "https://kaldir.vc.in.tum.de/faceforensics/v3/"
METHODS = ("original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
LEVELS = ("c40", "c23", "c0")
THREAD = local()
MAX_ATOM = 4 * 1024 ** 2
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def items(levels, limit=None):
    sources = expected_sources(load_splits(REPO / "configs/ffpp_splits"))
    for level in levels:
        directory = "raw" if level == "c0" else level
        for target in sorted(sources)[:limit]:
            source = sources[target]
            for method in METHODS:
                if method == "original":
                    path = f"original_sequences/youtube/{directory}/videos/{target}.mp4"
                else:
                    path = f"manipulated_sequences/{method}/{directory}/videos/{target}_{source}.mp4"
                yield {"level": level, "method": method, "target_id": target,
                       "source_id": source if method != "original" else "", "path": path}


def session():
    if not hasattr(THREAD, "session"):
        http = requests.Session()
        http.headers["Accept-Encoding"] = "identity"
        http.mount("https://", HTTPAdapter(max_retries=Retry(
            total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
        )))
        THREAD.session = http
    return THREAD.session


def span(url, start, stop):
    with session().get(url, headers={"Range": f"bytes={start}-{stop}"}, stream=True, timeout=(8, 15)) as response:
        response.raise_for_status()
        match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
        if response.status_code != 206 or match is None:
            raise ValueError("range request did not return HTTP 206")
        lo, hi, total = map(int, match.groups())
        if (lo, hi) != (start, min(stop, total - 1)):
            raise ValueError("server returned a different byte range")
        data = response.content
        if len(data) != hi - lo + 1:
            raise ValueError("incomplete byte range")
        return data, total


def atom_header(data, offset, end):
    size, name = struct.unpack_from(">I4s", data, offset)
    header = 8
    if size == 1:
        size = struct.unpack_from(">Q", data, offset + 8)[0]
        header = 16
    if size == 0:
        size = end - offset
    if size < header or offset + size > end:
        raise ValueError(f"invalid MP4 box {name!r}")
    return size, header, name


def boxes(data):
    position = 0
    while position + 8 <= len(data):
        size, header, name = atom_header(data, position, len(data))
        yield name, data[position + header:position + size]
        position += size


def child(data, name):
    return next(payload for tag, payload in boxes(data) if tag == name)


def video_metadata(moov):
    for tag, track in boxes(moov):
        if tag != b"trak":
            continue
        media = child(track, b"mdia")
        if child(media, b"hdlr")[8:12] != b"vide":
            continue
        header = child(media, b"mdhd")
        if header[0] == 0:
            timescale, ticks = struct.unpack_from(">II", header, 12)
        elif header[0] == 1:
            timescale, ticks = struct.unpack_from(">IQ", header, 20)
        else:
            raise ValueError("unrecognised media header version")
        sample_table = child(child(media, b"minf"), b"stbl")
        sample_description = child(sample_table, b"stsd")
        width, height = struct.unpack_from(">HH", sample_description, 8 + 32)
        count = struct.unpack_from(">I", child(sample_table, b"stsz"), 8)[0]
        if not all((timescale, ticks, width, height, count)):
            raise ValueError("empty video track")
        return {"width": width, "height": height, "n_frames": count,
                "fps": round(count * timescale / ticks, 8)}
    raise ValueError("missing video track")


def metadata(fetch, file_size=None):
    head, total = fetch(0, 511)
    if file_size is not None and total != file_size:
        raise ValueError("video file size changed")
    offset = 0
    segment, segment_start = head, 0
    while offset + 8 <= total:
        head_offset = offset - segment_start
        if head_offset + 16 > len(segment):
            last = total - 1 if total - offset <= MAX_ATOM else offset + 15
            segment, check = fetch(offset, last)
            if check != total:
                raise ValueError("file size changed between ranges")
            segment_start, head_offset = offset, 0
        size, header, name = atom_header(segment, head_offset, total - segment_start)
        if name == b"moov":
            if size > MAX_ATOM:
                raise ValueError("MP4 header unexpectedly large")
            begin, last = offset + header, offset + size - 1
            if last - segment_start < len(segment):
                body = segment[begin - segment_start:last + 1 - segment_start]
            else:
                body, check = fetch(begin, last)
                if check != total:
                    raise ValueError("file size changed between ranges")
            return {**video_metadata(body), "bytes": total}
        offset += size
    raise ValueError("missing MP4 movie metadata")


def local_metadata(path):
    total = path.stat().st_size
    with path.open("rb") as handle:
        def fetch(start, stop):
            handle.seek(start)
            return handle.read(stop - start + 1), total
        return metadata(fetch, total)


def cache_video(url, path, total):
    if path.is_file() and path.stat().st_size == total:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".mp4.part")
    start = partial.stat().st_size if partial.is_file() else 0
    if start == total:
        partial.replace(path)
        return
    if start > total:
        start = 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with session().get(url, headers=headers, stream=True, timeout=(8, 20)) as response:
        response.raise_for_status()
        if start and response.status_code == 206:
            match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if match is None or tuple(map(int, match.groups())) != (start, total - 1, total):
                raise ValueError("unexpected resume byte range")
        elif response.status_code == 200:
            start = 0
        else:
            raise ValueError("unexpected download response")
        with partial.open("ab" if start else "wb") as file:
            for chunk in response.iter_content(128 * 1024):
                file.write(chunk)
    if partial.stat().st_size != total:
        raise ValueError("download size differs from inventory")
    partial.replace(path)


def index_video(item, roots, cache_root, cache_levels):
    url = BASE + item["path"]
    try:
        for root in roots:
            video = root / item["path"]
            if video.is_file():
                info = local_metadata(video)
                return {**item, **info, "status": "ok", "media_cached": True, "error": ""}
        cached = item["level"] in cache_levels
        if cached and item["level"] == "c40" and not (cache_root / item["path"]).with_suffix(".mp4.part").exists():
            path = cache_root / item["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".mp4.part")
            with session().get(url, stream=True, timeout=(8, 20)) as response:
                response.raise_for_status()
                total = int(response.headers["Content-Length"])
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(128 * 1024):
                        handle.write(chunk)
            if partial.stat().st_size != total:
                raise ValueError("download is incomplete")
            info = local_metadata(partial)
            partial.replace(path)
        else:
            info = metadata(lambda start, stop: span(url, start, stop))
            if cached:
                cache_video(url, cache_root / item["path"], info["bytes"])
        return {**item, **info, "status": "ok", "media_cached": cached, "error": ""}
    except (OSError, ValueError, KeyError, StopIteration, struct.error, requests.RequestException) as exc:
        return {**item, "status": "failed", "media_cached": False, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, action="append", default=[], help="reuse a local FF++ tree")
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    parser.add_argument("--cache-level", nargs="+", choices=LEVELS, default=[])
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, help="limit targets per level for a pilot")
    args = parser.parse_args()
    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error("workers and pilot limit must be positive")
    if args.cache_level and args.cache_root is None:
        parser.error("--cache-level requires --cache-root")
    args.out.mkdir(parents=True, exist_ok=True)
    roots = args.root + ([args.cache_root] if args.cache_root else [])
    if args.cache_root:
        args.cache_root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(args.cache_root).free < 2 * 1024**3:
            parser.error("at least 2 GiB of free space is needed for media caching")
    all_items = list(items(dict.fromkeys(args.levels), args.limit))
    start = time.monotonic()
    database = sqlite3.connect(args.out / "inventory.sqlite")
    with database:
        database.execute("CREATE TABLE IF NOT EXISTS media (path TEXT PRIMARY KEY, result TEXT NOT NULL)")
    done = {path: json.loads(result) for path, result in database.execute("SELECT path, result FROM media")}
    todo = [item for item in all_items if done.get(item["path"], {}).get("status") != "ok"
            or (item["level"] in args.cache_level and not done[item["path"]]["media_cached"])]
    print(f"{len(all_items):,} planned videos, {len(todo):,} to process, {args.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(lambda task: index_video(task, roots, args.cache_root, args.cache_level), todo), 1):
            done[row["path"]] = row
            database.execute("INSERT OR REPLACE INTO media VALUES (?, ?)", (row["path"], json.dumps(row)))
            if index % 25 == 0:
                database.commit()
            if index % 100 == 0:
                print(f"{index:,}/{len(todo):,} processed in {time.monotonic() - start:.1f}s", flush=True)
    database.commit()
    database.close()
    rows = [done[item["path"]] for item in all_items]
    with (args.out / "inventory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["level", "method", "target_id", "source_id", "path",
                                        "width", "height", "n_frames", "fps", "bytes", "status", "media_cached", "error"])
        writer.writeheader()
        writer.writerows(rows)
    totals = Counter((row["level"], row["status"]) for row in rows)
    for level in args.levels:
        ok = totals[level, "ok"]
        gb = sum(row["bytes"] for row in rows if row["level"] == level and row["status"] == "ok") / 1e9
        print(f"{level}: {ok:,} ok, {totals[level, 'failed']:,} failed, {gb:.3f} GB of source media")
    print(f"Finished in {time.monotonic() - start:.1f}s")
    return int(any(row["status"] != "ok" for row in rows))


if __name__ == "__main__":
    sys.exit(main())
