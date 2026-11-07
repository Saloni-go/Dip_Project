#!/usr/bin/env python
"""Face preprocessing CLI (after prepare_dataset.py has built the frame manifest).

    python scripts/preprocess_faces.py run       --config configs/pilot.yaml
    python scripts/preprocess_faces.py visualize --config configs/pilot.yaml
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip import pipeline  # noqa: E402
from ffpp_dip.config import load_config, resolve_path  # noqa: E402
from ffpp_dip.faces.preprocess import faces_dir, run_preprocess  # noqa: E402
from ffpp_dip.faces.store import FaceCropStore  # noqa: E402
from ffpp_dip.faces.visualize import crop_sheet, failure_sheet  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402
from ffpp_dip.utils.storage import log_storage  # noqa: E402


def visualize(cfg, n: int, seed: int) -> list[Path]:
    store = FaceCropStore(faces_dir(cfg))
    vdir = resolve_path(cfg["faces"]["visualization_dir"])
    root = pipeline.dataset_root(cfg)
    out = [crop_sheet(store, root, vdir / "crop_samples.png", n=n, seed=seed)]
    f = failure_sheet(store, root, vdir / "failed_detections.png")
    return out + ([f] if f else [])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "visualize", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", help="override dataset.root")
    ap.add_argument("--out", help="override outputs.dir")
    ap.add_argument("--vis-dir", help="override faces.visualization_dir")
    ap.add_argument("--log-dir", help="override logging.dir")
    ap.add_argument("--detector", choices=["mtcnn", "color_blob"], help="override faces.detector")
    ap.add_argument("--max-targets", type=int, help="only the first N target ids (smoke tests)")
    ap.add_argument("--seed", type=int, default=0, help="sample selection for the crop sheet")
    args = ap.parse_args(argv)
    ov: dict = {}
    if args.root:
        ov.setdefault("dataset", {})["root"] = args.root
    if args.out:
        ov.setdefault("outputs", {})["dir"] = args.out
    if args.log_dir:
        ov.setdefault("logging", {})["dir"] = args.log_dir
    if args.vis_dir:
        ov.setdefault("faces", {})["visualization_dir"] = args.vis_dir
    if args.detector:
        ov.setdefault("faces", {})["detector"] = args.detector
    cfg = load_config(args.config, ov)
    setup_logging(resolve_path(cfg["logging"]["dir"]), f"faces_{args.step}", cfg["logging"]["level"])
    log = logging.getLogger("preprocess_faces")
    log_storage([faces_dir(cfg)])
    t0 = time.time()
    if args.step in ("run", "all"):
        run_preprocess(cfg, max_targets=args.max_targets)
    if args.step in ("visualize", "all"):
        for p in visualize(cfg, int(cfg["faces"]["n_visual_samples"]), args.seed):
            log.info("wrote %s", p)
    log.info("done in %.1fs", time.time() - t0)
    log_storage([faces_dir(cfg)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
