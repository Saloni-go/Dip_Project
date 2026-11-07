"""Logging to stdout + a timestamped file in logs/ (job id appended under SLURM)."""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path


def setup_logging(log_dir: str | Path, run_name: str, level: str = "INFO") -> Path:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID")
    path = log_dir / f"{run_name}_{time.strftime('%Y%m%d-%H%M%S')}{'_job' + job if job else ''}.log"
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        root.addHandler(handler)
    return path
