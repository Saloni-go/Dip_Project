#!/usr/bin/env python
"""Compression analysis with the repeated-CV combination framework (report Section II.18).

    python scripts/compression_cv.py run  --config configs/compression_cv.yaml             # CV + bootstrap + null + plots
    python scripts/compression_cv.py run  --config configs/compression_cv_grid16.yaml      # item 4: grid-fixed resampling
    python scripts/compression_cv.py run  --config configs/compression_cv.yaml --no-null   # skip the permutation null
    python scripts/compression_cv.py plot --config configs/compression_cv.yaml             # figures from saved results
Inputs : <inputs_dir>/<branch>/features.parquet (all levels). Outputs: <out_dir>/runs/<run_name>/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.compression_cv.pipeline import run, run_dir  # noqa: E402
from ffpp_dip.compression_cv.plots import run_plots  # noqa: E402
from ffpp_dip.config import resolve_path  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) and v else v
    return out


def load(path: str | Path) -> dict:
    """compression_cv section of a config; a top-level `base:` file is read first and overridden."""
    raw = yaml.safe_load(open(resolve_path(path)))
    cc = raw.get("compression_cv", {})
    return _merge(load(raw["base"]), cc) if raw.get("base") else cc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "plot"])
    ap.add_argument("--config", default="configs/compression_cv.yaml")
    ap.add_argument("--run-name")
    ap.add_argument("--inputs-dir", help="folder with <branch>/features.parquet for all levels (overrides inputs_dir)")
    ap.add_argument("--n-jobs", type=int)
    ap.add_argument("--no-null", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace THIS run directory only")
    a = ap.parse_args(argv)
    cc = load(a.config)
    if a.inputs_dir:
        cc["inputs_dir"] = a.inputs_dir
    if a.run_name:
        cc["run_name"] = a.run_name
    if a.n_jobs:
        cc["n_jobs"] = a.n_jobs
    setup_logging(resolve_path("logs"), f"compression_cv_{a.step}")
    rd = run(cc, force=a.force, do_null=not a.no_null) if a.step == "run" else run_dir(cc)
    run_plots(rd, resolve_path(cc["plots_dir"]) / cc["run_name"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
