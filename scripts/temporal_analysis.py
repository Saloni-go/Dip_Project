#!/usr/bin/env python
"""Temporal analysis: clips of consecutive frames, one face window per clip, frame-to-frame features.

    python scripts/temporal_analysis.py extract --config configs/temporal_pilot.yaml [--workers N]
Then the usual statistics / combination on the families tstatic + temporal (see the config):
    python scripts/statistical_analysis.py all --config configs/temporal_pilot.yaml
    python scripts/combination_analysis.py all --config configs/temporal_pilot.yaml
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

from ffpp_dip.config import load_config, resolve_path  # noqa: E402
from ffpp_dip.temporal.extract import run_extract  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    setup_logging(resolve_path(cfg["logging"]["dir"]), f"temporal_{a.step}", cfg["logging"]["level"])
    w = a.workers or (int(os.environ.get("SLURM_CPUS_PER_TASK", "1")) if cfg["temporal"]["workers"] == "auto"
                      else int(cfg["temporal"]["workers"]))
    t0 = time.time()
    run_extract(cfg, workers=w)
    logging.getLogger("temporal").info("done in %.0fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
