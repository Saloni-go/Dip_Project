#!/usr/bin/env python
"""Resampling-artifact branch (Li et al., 2025: spectral correlation with a contrario false-alarm control).

Requires the face index from scripts/preprocess_faces.py (native crops are re-read from the videos).

    python scripts/resampling_analysis.py extract --config configs/pilot.yaml
    python scripts/resampling_analysis.py compare --config configs/pilot.yaml
    python scripts/resampling_analysis.py plot    --config configs/pilot.yaml
    python scripts/resampling_analysis.py detect  --image some.png [--compression c0]   # single image
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.analysis.runner import branch_dir  # noqa: E402
from ffpp_dip.config import load_config, resolve_path  # noqa: E402
from ffpp_dip.resampling.compare import run_compare  # noqa: E402
from ffpp_dip.resampling.detector import ResamplingDetector, candidate_original_sizes  # noqa: E402
from ffpp_dip.resampling.extract import run_extract, settings  # noqa: E402
from ffpp_dip.resampling.features import log_nfa  # noqa: E402
from ffpp_dip.resampling.plots import run_plots  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402
from ffpp_dip.utils.storage import log_storage  # noqa: E402


def detect_single(cfg, image: str, compression: str) -> int:
    import cv2
    import numpy as np
    bgr = cv2.imread(image, cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"cannot read {image}")
        return 2
    s = settings(cfg)
    res = ResamplingDetector(s).detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), compression)
    print(f"{image}: {res.shape}, preprocessing {res.preproc_info}, jpeg handling {res.jpeg_handling}")
    for ax, nfa in res.nfa.items():
        lg = log_nfa(nfa)
        sig = np.flatnonzero(nfa < float(s["epsilon"]))
        d = int(np.argmin(lg))
        print(f"  {ax:5s} min log10 NFA {lg[d]:8.2f} at d={d}; {len(sig)} distances with NFA < {s['epsilon']}: "
              f"{sig.tolist()[:12]}{' ...' if len(sig) > 12 else ''}")
        if lg[d] < np.log10(float(s["epsilon"])):
            print(f"        candidate original sizes for d={d}: {candidate_original_sizes(d, len(lg))[:8]}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "compare", "plot", "all", "detect"])
    ap.add_argument("--config", default=str(REPO / "configs" / "pilot.yaml"))
    ap.add_argument("--out", help="override outputs.dir")
    ap.add_argument("--root", help="override dataset.root")
    ap.add_argument("--vis-dir", help="override resampling.plots.dir")
    ap.add_argument("--log-dir", help="override logging.dir")
    ap.add_argument("--variant", choices=["paper", "official_code"], help="override resampling.variant")
    ap.add_argument("--max-shards", type=int)
    ap.add_argument("--image", help="detect: input image")
    ap.add_argument("--compression", default="c0", help="detect: c0 (uncompressed) or c23/c40/jpeg")
    args = ap.parse_args(argv)
    ov: dict = {}
    for key, sect, field in ((args.out, "outputs", "dir"), (args.root, "dataset", "root"),
                             (args.log_dir, "logging", "dir"), (args.variant, "resampling", "variant")):
        if key:
            ov.setdefault(sect, {})[field] = key
    cfg = load_config(args.config, ov)
    if args.vis_dir:
        cfg["resampling"]["plots"]["dir"] = args.vis_dir
    if args.step == "detect":
        if not args.image:
            ap.error("detect needs --image")
        return detect_single(cfg, args.image, args.compression)
    setup_logging(resolve_path(cfg["logging"]["dir"]), f"resampling_{args.step}", cfg["logging"]["level"])
    log = logging.getLogger("resampling_analysis")
    log_storage([branch_dir(cfg, "resampling")])
    w = cfg["resampling"]["workers"]
    workers = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or 1)) if w in (None, "auto") else int(w)
    t0 = time.time()
    steps = ["extract", "compare", "plot"] if args.step == "all" else [args.step]
    for i, step in enumerate(steps, 1):
        log.info("[step %d/%d] %s", i, len(steps), step)
        if step == "extract":
            run_extract(cfg, workers=workers, max_shards=args.max_shards)
        elif step == "compare":
            run_compare(cfg)
        else:
            run_plots(cfg)
    log.info("done in %.1fs", time.time() - t0)
    log_storage([branch_dir(cfg, "resampling")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
