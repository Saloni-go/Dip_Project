#!/usr/bin/env python
"""Colour-domain analysis branch (luminance / chrominance channels and high-pass residuals, Talib et al. 2025).

Requires the face crops from scripts/preprocess_faces.py.

    python scripts/colour_analysis.py extract --config configs/pilot.yaml
    python scripts/colour_analysis.py compare --config configs/pilot.yaml
    python scripts/colour_analysis.py plot    --config configs/pilot.yaml
    python scripts/colour_analysis.py all     --config configs/pilot.yaml
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.analysis.runner import branch_dir, run_branch  # noqa: E402
from ffpp_dip.config import load_config, resolve_path  # noqa: E402
from ffpp_dip.colour.branch import ColourBranch  # noqa: E402
from ffpp_dip.colour.compare import run_compare  # noqa: E402
from ffpp_dip.colour.plots import run_plots  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402
from ffpp_dip.utils.storage import log_storage  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "compare", "plot", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="override outputs.dir")
    ap.add_argument("--root", help="override dataset.root")
    ap.add_argument("--vis-dir", help="override colour.plots.dir")
    ap.add_argument("--log-dir", help="override logging.dir")
    ap.add_argument("--max-shards", type=int, help="only the first N face shards (smoke runs)")
    args = ap.parse_args(argv)
    ov: dict = {}
    if args.out:
        ov.setdefault("outputs", {})["dir"] = args.out
    if args.root:
        ov.setdefault("dataset", {})["root"] = args.root
    if args.log_dir:
        ov.setdefault("logging", {})["dir"] = args.log_dir
    cfg = load_config(args.config, ov)
    if args.vis_dir:
        cfg["colour"]["plots"]["dir"] = args.vis_dir
    setup_logging(resolve_path(cfg["logging"]["dir"]), f"colour_{args.step}", cfg["logging"]["level"])
    log = logging.getLogger("colour_analysis")
    log_storage([branch_dir(cfg, "colour")])
    from ffpp_dip.colour.spaces import check_conventions
    checks = check_conventions(cfg["colour"]["precision"])
    log.info("OpenCV colour conventions self-check: %s", "all ok" if all(checks.values()) else checks)
    if not all(checks.values()):
        raise SystemExit("colour convention self-check failed - see log")
    t0 = time.time()
    steps = ["extract", "compare", "plot"] if args.step == "all" else [args.step]
    for i, step in enumerate(steps, 1):
        log.info("[step %d/%d] %s", i, len(steps), step)
        if step == "extract":
            run_branch(cfg, ColourBranch(), max_shards=args.max_shards)
        elif step == "compare":
            run_compare(cfg)
        else:
            run_plots(cfg)
    log.info("done in %.1fs", time.time() - t0)
    log_storage([branch_dir(cfg, "colour")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
