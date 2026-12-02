#!/usr/bin/env python
"""Feature-combination study: logistic regression and gradient boosting on the existing crop features.

    python scripts/combination_cv.py run  --config configs/combination_cv.yaml            # CV + null + plots
    python scripts/combination_cv.py run  --config configs/combination_cv.yaml --no-null  # skip the permutation null
    python scripts/combination_cv.py plot --config configs/combination_cv.yaml            # figures from saved results
Inputs : <inputs_dir>/{wavelet,spatial,colour,resampling}/features.parquet. Outputs: <out_dir>/runs/<run_name>/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.combination_cv.pipeline import run, run_dir  # noqa: E402
from ffpp_dip.combination_cv.plots import run_plots  # noqa: E402
from ffpp_dip.config import resolve_path  # noqa: E402
from ffpp_dip.utils.logs import setup_logging  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "plot"])
    ap.add_argument("--config", default="configs/combination_cv.yaml")
    ap.add_argument("--run-name")
    ap.add_argument("--inputs-dir", help="folder with {wavelet,spatial,colour,resampling}/features.parquet "
                    "(overrides combination.inputs_dir)")
    ap.add_argument("--n-jobs", type=int)
    ap.add_argument("--no-null", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace THIS run directory only")
    a = ap.parse_args(argv)
    cc = yaml.safe_load(open(a.config))["combination"]
    if a.inputs_dir:
        cc["inputs_dir"] = a.inputs_dir
    if a.run_name:
        cc["run_name"] = a.run_name
    if a.n_jobs:
        cc["n_jobs"] = a.n_jobs
    setup_logging(resolve_path("logs"), f"combination_{a.step}")
    rd = run(cc, force=a.force, do_null=not a.no_null) if a.step == "run" else run_dir(cc)
    run_plots(rd, resolve_path(cc["plots_dir"]) / cc["run_name"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
