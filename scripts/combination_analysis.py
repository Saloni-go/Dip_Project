#!/usr/bin/env python
"""Combination of the four feature families, within and across compression levels.

    python scripts/combination_analysis.py run  --config configs/compression50.yaml
    python scripts/combination_analysis.py plot --config configs/compression50.yaml
    python scripts/combination_analysis.py all  --config configs/compression50.yaml
Reads <outputs.dir>/{wavelet,spatial,resampling,colour}/features.parquet; writes <outputs.dir>/combination/.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.combination import pipeline as C  # noqa: E402
from ffpp_dip.combination.plots import run_plots  # noqa: E402
from ffpp_dip.config import load_config, resolve_path  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "plot", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--repeats", type=int, help="override combination.n_repeats")
    ap.add_argument("--n-null", type=int, help="override combination.n_null")
    ap.add_argument("--n-bootstrap", type=int, help="override combination.n_bootstrap")
    args = ap.parse_args(argv)
    ov = {k: v for k, v in {"n_repeats": args.repeats, "n_null": args.n_null, "n_bootstrap": args.n_bootstrap}.items()
          if v is not None}
    cfg = load_config(args.config, {"combination": ov} if ov else None)
    log_path = setup_logging(resolve_path(cfg["logging"]["dir"]), f"combination_{args.step}", cfg["logging"]["level"])
    log = logging.getLogger("combination")
    t0 = time.time()
    if args.step in ("run", "all"):
        C.run(cfg)
    if args.step in ("plot", "all"):
        paths = run_plots(cfg, C.comb_dir(cfg), resolve_path(cfg["combination"]["plots"]["dir"]))
        log.info("%d figures written", len(paths))
    log.info("done in %.1fs (log %s)", time.time() - t0, log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
