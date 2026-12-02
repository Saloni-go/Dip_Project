#!/usr/bin/env python
"""Cross-dataset data: a fixed subset of Google/Jigsaw DeepFakeDetection (DFD), stored in the FF++ layout.

    python scripts/prepare_dfd.py --out <data root, e.g. .../data/DFD> --comps c23 c40 [--n-actors 25] [--dry-run]

DFD is distributed by the FF++ authors with the same access and the same raw/c23/c40 encodings:
  originals  original_sequences/actors/<comp>/videos/<actor>__<scene>.mp4            (363 videos, 28 actors)
  fakes      manipulated_sequences/DeepFakeDetection/<comp>/videos/<actor>_<other>__<scene>__<hash>.mp4  (3068)
A fake <A>_<B>__<scene>__<hash> is the original <A>__<scene> (background, pose, timing) with B's face swapped in,
so it is paired with original <A>__<scene> exactly like FF++ <target>_<source> with original <target>.

Selection (fixed, seed 2026; no look at the content): actors with >= 2 scenes that have fakes, sorted, n_actors of
them drawn at random; per actor 2 such scenes at random; per original ONE fake at random. Ids: the two originals of
actor k get 3-digit ids (2k, 2k+1) and form one "split pair" (a, b), so cross-fitting folds never separate videos of
the same person. Files are renamed to the FF++ scheme so the whole pipeline runs unchanged:
  original_sequences/youtube/<comp>/videos/<a>.mp4                 (DFD original, NOT a YouTube video)
  manipulated_sequences/DeepFakeDetection/<comp>/videos/<a>_<b>.mp4  (the chosen DFD fake of original a; b is only
                                                                   the partner id of the split pair, not the face donor)
Writes <out>/dfd_mapping.csv (id <-> DFD names, donor actor), <out>/README.txt, <out>/server_manifest.tsv (server
Content-Length of every file, under the local names, for scripts/validate_download.py) and configs/dfd_splits/*.json
(all pairs in "test"; train/val empty). Re-running skips files that already exist with the server's size.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

BASE = "https://kaldir.vc.in.tum.de/faceforensics/v3/"
LIST_URL = BASE + "misc/deepfake_detection_filenames.json"
REPO = Path(__file__).resolve().parents[1]


def parse_fake(name: str) -> tuple[str, str, str]:
    ids, scene, _hash = name.split("__")
    target, donor = ids.split("_")
    return target, donor, scene


def select(filelist: dict, n_actors: int, seed: int) -> list[dict]:
    originals = set(filelist["actors"])
    fakes = defaultdict(list)
    for f in sorted(filelist["DeepFakesDetection"]):
        t, d, s = parse_fake(f)
        if f"{t}__{s}" in originals:
            fakes[f"{t}__{s}"].append(f)
    by_actor = defaultdict(list)
    for o in sorted(fakes):
        by_actor[o.split("__")[0]].append(o)
    eligible = sorted(a for a, v in by_actor.items() if len(v) >= 2)
    rng = random.Random(seed)
    actors = sorted(rng.sample(eligible, min(n_actors, len(eligible))))
    rows = []
    for k, a in enumerate(actors):
        scenes = sorted(rng.sample(by_actor[a], 2))
        ids = (f"{2 * k:03d}", f"{2 * k + 1:03d}")
        for j, o in enumerate(scenes):
            fake = rng.choice(fakes[o])
            rows.append({"id": ids[j], "partner_id": ids[1 - j], "actor": a, "scene": o.split("__")[1],
                         "dfd_original": o, "dfd_fake": fake, "donor_actor": parse_fake(fake)[1],
                         "n_fakes_available": len(fakes[o])})
    return rows


def remote_size(url: str) -> int | None:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            return int(r.headers.get("Content-Length"))
    except Exception:
        return None


def fetch(url: str, dest: Path, tries: int = 20) -> tuple[int, int | None]:
    """Download url to dest; returns (local size, server size). Resumable: data goes to .<name>.part and an
    interrupted transfer continues with an HTTP Range request (slow or unstable links, raw videos of ~0.7 GB)."""
    size = remote_size(url)
    if dest.is_file() and size is not None and dest.stat().st_size == size:
        return size, size
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.part")
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.is_file() else 0
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:        # server ignored the range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as fh:
                    while chunk := r.read(1 << 20):
                        fh.write(chunk)
            got = part.stat().st_size
            if size is not None and got != size:
                raise OSError(f"size {got} != server {size}")
            os.replace(part, dest)
            return got, size
        except Exception as exc:  # noqa: BLE001 - keep the partial file, resume on the next attempt
            print(f"  attempt {attempt}/{tries} {url}: {exc} (have {part.stat().st_size if part.is_file() else 0} bytes)",
                  flush=True)
            time.sleep(min(300, 15 * attempt))
    raise RuntimeError(f"download failed: {url}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--comps", nargs="+", default=["c23", "c40"], choices=["raw", "c23", "c40"])
    ap.add_argument("--n-actors", type=int, default=25)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ids", nargs="*", help="download only these ids (e.g. a raw subset)")
    ap.add_argument("--splits-dir", default=str(REPO / "configs" / "dfd_splits"))
    ap.add_argument("--filelist", help="local copy of deepfake_detection_filenames.json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser()
    src = Path(a.filelist).read_text() if a.filelist else urllib.request.urlopen(LIST_URL, timeout=60).read()
    rows = select(json.loads(src), a.n_actors, a.seed)
    print(f"{len(rows)} originals from {len({r['actor'] for r in rows})} actors, "
          f"{len({r['scene'] for r in rows})} scenes, {len({r['donor_actor'] for r in rows})} donor actors")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "dfd_mapping.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "README.txt").write_text(__doc__)
    sd = Path(a.splits_dir)
    sd.mkdir(parents=True, exist_ok=True)
    pairs = sorted({tuple(sorted((r["id"], r["partner_id"]))) for r in rows})
    for name, content in (("train", []), ("val", []), ("test", [list(p) for p in pairs])):
        (sd / f"{name}.json").write_text(json.dumps(content) + "\n")
    if a.dry_run:
        for r in rows:
            print(r)
        return 0
    todo = [r for r in rows if not a.ids or r["id"] in set(a.ids)]
    total, manifest = 0, []
    for comp in a.comps:
        for r in todo:
            for cat, url, dest in (
                    ("original", f"{BASE}original_sequences/actors/{comp}/videos/{r['dfd_original']}.mp4",
                     out / "original_sequences/youtube" / comp / "videos" / f"{r['id']}.mp4"),
                    ("DeepFakeDetection", f"{BASE}manipulated_sequences/DeepFakeDetection/{comp}/videos/{r['dfd_fake']}.mp4",
                     out / "manipulated_sequences/DeepFakeDetection" / comp / "videos" / f"{r['id']}_{r['partner_id']}.mp4")):
                got, size = fetch(url, dest)
                total += got
                manifest.append(f"{comp}\t{cat}\t{dest.stem}\t200\t{size if size is not None else ''}")
            print(f"[{time.strftime('%F %T')}] {comp} pair {r['id']} done ({total / 1e9:.2f} GB)", flush=True)
        print(f"[{time.strftime('%F %T')}] {comp}: {len(todo)} pairs done, {total / 1e9:.2f} GB so far", flush=True)
    (out / "server_manifest.tsv").write_text("compression\tcategory\tname\thttp_status\tsize_bytes\n"
                                             + "\n".join(manifest) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
