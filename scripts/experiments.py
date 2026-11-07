#!/usr/bin/env python
"""Cross-manipulation and compression experiments (after the branches and statistical_analysis.py analyze).

    python scripts/experiments.py availability --config configs/compression_study.yaml   # read-only scan
    python scripts/experiments.py controls     --config configs/compression_study.yaml
    python scripts/experiments.py cross_method --config configs/pilot.yaml
    python scripts/experiments.py compression  --config configs/compression_study.yaml
    python scripts/experiments.py decoding     --config configs/compression_study.yaml [--write-iframe-manifest]
    python scripts/experiments.py plot         --config configs/compression_study.yaml
    python scripts/experiments.py all          --config configs/compression_study.yaml
Never downloads data.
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
from ffpp_dip.experiments import pipeline as X  # noqa: E402
from ffpp_dip.experiments.plots import run_plots  # noqa: E402
from ffpp_dip.utils.io import atomic_write_json  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402

STEPS = ["availability", "controls", "cross_method", "compression", "decoding"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS + ["plot", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", help="override evaluation.run_name")
    ap.add_argument("--write-iframe-manifest", action="store_true",
                    help="decoding: also write sampling/frame_manifest_iframe.parquet (does not replace the default)")
    ap.add_argument("--allow-failed-controls", action="store_true")
    args = ap.parse_args(argv)
    ov = {"evaluation": {"run_name": args.run_name}} if args.run_name else None
    cfg = load_config(args.config, ov)
    log_path = setup_logging(resolve_path(cfg["logging"]["dir"]), f"experiments_{args.step}", cfg["logging"]["level"])
    log = logging.getLogger("experiments")
    exp = X.exp_dir(cfg)
    exp.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cfg, exp / f"config_{args.step}.json")
    t0 = time.time()
    steps = STEPS if args.step == "all" else ([] if args.step == "plot" else [args.step])
    results = {}
    for i, step in enumerate(steps, 1):
        log.info("[step %d/%d] %s", i, len(steps), step)
        if step == "availability":
            results[step] = X.run_availability(cfg)
        elif step == "controls":
            results[step] = X.run_controls_step(cfg)
            if results[step]["failed"] and not args.allow_failed_controls:
                log.error("controls failed: %s - fix or pass --allow-failed-controls", results[step]["failed"])
                return 3
        elif step == "cross_method":
            results[step] = X.run_cross_method(cfg)
        elif step == "compression":
            results[step] = X.run_compression(cfg)
        elif step == "decoding":
            results[step] = X.run_decoding(cfg, args.write_iframe_manifest)
    if args.step in ("plot", "all"):
        run_plots(cfg, exp, resolve_path(cfg["experiments"]["plots"]["dir"]))
    atomic_write_json({"steps": steps, "results": results, "log": str(log_path)}, exp / f"summary_{args.step}.json")
    log.info("done in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
