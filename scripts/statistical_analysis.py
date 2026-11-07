#!/usr/bin/env python
"""Integrated statistical evaluation of the analysis branches.

    python scripts/statistical_analysis.py integrate --config configs/pilot.yaml   # common long table
    python scripts/statistical_analysis.py analyze   --config configs/pilot.yaml   # stats -> runs/<run_name>/
    python scripts/statistical_analysis.py plot      --config configs/pilot.yaml   # figures from saved results only
    python scripts/statistical_analysis.py all       --config configs/pilot.yaml
Inputs: <outputs.dir>/{wavelet,spatial,resampling,colour}/features.parquet (any subset present).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.config import load_config, resolve_path  # noqa: E402
from ffpp_dip.evaluation.integrate import run_integrate  # noqa: E402
from ffpp_dip.evaluation.pipeline import run_dir, run_evaluation  # noqa: E402
from ffpp_dip.evaluation.plots import run_plots  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402
from ffpp_dip.utils.storage import log_storage  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["integrate", "analyze", "plot", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", help="override evaluation.run_name")
    ap.add_argument("--out", help="override outputs.dir")
    ap.add_argument("--families", nargs="+", help="subset of wavelet spatial resampling colour")
    ap.add_argument("--mixed-model", action="store_true", help="also fit random-intercept models")
    ap.add_argument("--force-integrate", action="store_true")
    args = ap.parse_args(argv)
    ov: dict = {"evaluation": {}}
    if args.out:
        ov["outputs"] = {"dir": args.out}
    if args.run_name:
        ov["evaluation"]["run_name"] = args.run_name
    if args.families:
        ov["evaluation"]["families"] = args.families
    cfg = load_config(args.config, ov)
    if args.mixed_model:
        cfg["evaluation"]["inference"]["mixed_model"] = True
    rd = run_dir(cfg)
    log_path = setup_logging(resolve_path(cfg["logging"]["dir"]), f"evaluation_{args.step}", cfg["logging"]["level"])
    log = logging.getLogger("statistical_analysis")
    log.info("run %s -> %s (log %s)", cfg["evaluation"]["run_name"], rd, log_path)
    log_storage([rd])
    t0 = time.time()
    if args.step in ("integrate",):
        run_integrate(cfg)
    if args.step in ("analyze", "all"):
        run_evaluation(cfg, force_integrate=args.force_integrate or args.step == "all")
    if args.step in ("plot", "all"):
        run_plots(cfg, rd, resolve_path(cfg["evaluation"]["plots"]["dir"]) / cfg["evaluation"]["run_name"])
    rd.mkdir(parents=True, exist_ok=True)
    with open(rd / "logs.txt", "a") as fh:
        fh.write(f"{time.strftime('%F %T')} step={args.step} log={log_path}\n")
    log.info("done in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
