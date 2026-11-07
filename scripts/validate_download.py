#!/usr/bin/env python
"""Validate a downloaded FF++ subset (run after `prepare_dataset.py all`).

    python scripts/validate_download.py --config configs/pilot.yaml \
        --server-manifest outputs/pilot/server_manifest_raw.tsv
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip import pipeline  # noqa: E402
from ffpp_dip.config import load_config, resolve_path  # noqa: E402
from ffpp_dip.dataset.validate import read_server_manifest, render_markdown, validate_download  # noqa: E402
from ffpp_dip.utils.io import atomic_write_df, atomic_write_json, read_table  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402
from ffpp_dip.utils.storage import log_storage  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--server-manifest", required=True)
    ap.add_argument("--title", default="FaceForensics++ download validation")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging(resolve_path(cfg["logging"]["dir"]), "validate_download")
    log = logging.getLogger("validate_download")
    P = pipeline.output_paths(cfg)
    root = pipeline.dataset_root(cfg)
    files, summary = validate_download(root, read_server_manifest(resolve_path(args.server_manifest)),
                                       read_table(P["meta"]), read_table(P["pairs_annotated"]))
    du = subprocess.run(["du", "-sb", str(root)], capture_output=True, text=True).stdout.split()
    n_entries = sum(1 for _ in root.rglob("*"))
    summary["storage"] = {"dataset_root": str(root), "du_bytes": int(du[0]) if du else None,
                          "entries_under_root": n_entries, "checks": log_storage([root, P["out"]])}
    out = P["out"] / "validation"
    atomic_write_df(files, out / "validation_files.csv")
    atomic_write_json(summary, out / "validation_summary.json")
    (out / "validation_report.md").write_text(render_markdown(summary, args.title))
    log.info("validation %s: %d/%d files, %d/%d usable pairs -> %s", summary["status"], summary["present_files"],
             summary["expected_files"], summary["usable_pairs"], summary["expected_pairs"], out)
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
