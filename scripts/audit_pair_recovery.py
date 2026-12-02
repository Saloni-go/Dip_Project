#!/usr/bin/env python3
"""Find previously excluded FF++ pairs and test crop/time recovery on held-out frames."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.dataset.recovery import audit_pair  # noqa: E402
from ffpp_dip.utils.io import atomic_write_df  # noqa: E402
from ffpp_dip.video.reader import VideoReadError  # noqa: E402

INVENTORY = REPO / "results/main50/evaluation/runs/main/experiments/availability/availability.csv"
SAMPLED = REPO / "results/compression50/evaluation/runs/compression/experiments/decoding/frame_alignment.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="FF++ root with original and manipulated sequences")
    parser.add_argument("--out", required=True, type=Path, help="CSV with fit and held-out diagnostics")
    parser.add_argument("--compression", choices=["c0", "c23", "c40"], required=True)
    parser.add_argument("--target", action="append", help="restrict the run to selected target IDs")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    dtype = {"target_id": str, "source_id": str}
    inventory = pd.read_csv(INVENTORY, dtype=dtype)
    sampled = pd.read_csv(SAMPLED, dtype=dtype, usecols=["category", "target_id", "compression"])
    # The matched compression study reused one manifest. Verify the comparison
    # levels agree before using their sampled identifiers as the retained set.
    retained = {
        level: set(zip(group["category"], group["target_id"]))
        for level, group in sampled.groupby("compression")
    }
    if retained["c23"] != retained["c40"]:
        raise ValueError("The c23 and c40 files disagree on the included target/method keys")
    path_col = f"path_{args.compression}"
    originals = inventory[inventory["category"] == "original"].set_index("target_id")[path_col]
    rows = []
    for row in inventory.to_dict("records"):
        method, target = row["category"], row["target_id"]
        if method == "original" or (method, target) in retained["c40"]:
            continue
        if args.target and target not in args.target:
            continue
        orig = args.root / originals[target]
        fake = args.root / row[path_col]
        try:
            result = audit_pair(orig, fake) if orig.is_file() and fake.is_file() else {"status": "missing_input"}
        except VideoReadError as exc:
            result = {"status": "decode_error", "detail": str(exc)}
        rows.append({"compression": args.compression, "method": method, "target_id": target,
                     "source_id": row["source_id"], "original_rel_path": originals[target],
                     "fake_rel_path": row[path_col], **result})
    if not rows:
        parser.error("no excluded pairs match the requested targets")
    table = pd.DataFrame(rows)
    atomic_write_df(table, args.out)
    print(table.groupby(["method", "status"]).size().to_string())


if __name__ == "__main__":
    main()
