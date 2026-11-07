#!/usr/bin/env python
"""Record what the official download script will fetch for `-n N`, with server file sizes.

Replicates the selection logic of the official download-FaceForensics.py
(first N entries of v3/misc/filelist.json; originals = flattened pairs,
manipulated = a_b, b_a per pair) and HEADs every file to get Content-Length.
Nothing is downloaded except filelist.json (~21 kB). Output TSV columns:
compression, category, name, http_status, size_bytes
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

SERVERS = {"EU2": "https://kaldir.vc.in.tum.de/faceforensics/v3/"}
CATEGORIES = {"original": "original_sequences/youtube", "Deepfakes": "manipulated_sequences/Deepfakes",
              "Face2Face": "manipulated_sequences/Face2Face", "FaceSwap": "manipulated_sequences/FaceSwap",
              "NeuralTextures": "manipulated_sequences/NeuralTextures"}


def selection(filelist: list, n: int) -> tuple[list[str], list[str]]:
    originals = [i for pair in filelist for i in pair][:n]
    manipulated = [x for pair in filelist for x in ("_".join(pair), "_".join(pair[::-1]))][:n]
    return originals, manipulated


def head(url: str) -> tuple[str, str]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            return str(r.status), r.headers.get("Content-Length") or ""
    except Exception as exc:  # report, don't crash
        return f"{type(exc).__name__}", ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--num_videos", type=int, required=True)
    ap.add_argument("-c", "--compression", nargs="+", default=["raw"], choices=["raw", "c23", "c40"])
    ap.add_argument("--server", default="EU2", choices=sorted(SERVERS))
    ap.add_argument("--out", required=True, help="output TSV")
    args = ap.parse_args()
    base = SERVERS[args.server]
    filelist = json.loads(urllib.request.urlopen(base + "misc/filelist.json", timeout=60).read())
    originals, manipulated = selection(filelist, args.num_videos)
    if sorted(m.split("_")[0] for m in manipulated) != sorted(originals):
        print("WARNING: manipulated targets differ from original ids (odd N?)", file=sys.stderr)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for comp in args.compression:
        for cat, path in CATEGORIES.items():
            for name in originals if cat == "original" else manipulated:
                status, size = head(f"{base}{path}/{comp}/videos/{name}.mp4")
                rows.append(f"{comp}\t{cat}\t{name}\t{status}\t{size}")
                print(f"\r{len(rows)} files checked", end="", flush=True)
    out.write_text("compression\tcategory\tname\thttp_status\tsize_bytes\n" + "\n".join(rows) + "\n")
    print(f"\nwrote {out} ({len(rows)} rows); original ids: {' '.join(originals)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
