#!/usr/bin/env python
"""Dataset preparation CLI (run through SLURM on ADA, see README).

    python scripts/prepare_dataset.py {inspect,metadata,align,manifest,all} --config configs/default.yaml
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
from ffpp_dip.utils.logs import setup_logging  # noqa: E402
from ffpp_dip.utils.storage import log_storage  # noqa: E402

STEPS = {"inspect": [pipeline.run_inspect], "metadata": [pipeline.run_metadata],
         "manifest": [pipeline.run_manifest],
         "align": [pipeline.run_align],
         "all": [pipeline.run_inspect, pipeline.run_metadata, pipeline.run_align, pipeline.run_manifest]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=sorted(STEPS))
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--root", help="override dataset.root")
    ap.add_argument("--out", help="override outputs.dir")
    ap.add_argument("--log-dir", help="override logging.dir")
    ap.add_argument("--workers", type=int, help="override metadata.workers")
    ap.add_argument("--decode-check", choices=["none", "first", "full"], help="override metadata.decode_check")
    args = ap.parse_args(argv)

    overrides: dict = {}
    if args.root:
        overrides.setdefault("dataset", {})["root"] = args.root
    if args.out:
        overrides.setdefault("outputs", {})["dir"] = args.out
    if args.log_dir:
        overrides.setdefault("logging", {})["dir"] = args.log_dir
    if args.workers:
        overrides.setdefault("metadata", {})["workers"] = args.workers
    if args.decode_check:
        overrides.setdefault("metadata", {})["decode_check"] = args.decode_check
    cfg = load_config(args.config, overrides)

    log_path = setup_logging(resolve_path(cfg["logging"]["dir"]), f"prepare_{args.step}", cfg["logging"]["level"])
    log = logging.getLogger("prepare_dataset")
    log.info("config=%s log=%s", args.config, log_path)
    paths = [p for p in (cfg["dataset"].get("root") and pipeline.dataset_root(cfg),
                         pipeline.output_paths(cfg)["out"]) if p]
    log_storage(paths)
    t0 = time.time()
    steps = STEPS[args.step]
    for i, fn in enumerate(steps, 1):
        log.info("[step %d/%d] %s", i, len(steps), fn.__name__)
        fn(cfg)
    log.info("done in %.1fs", time.time() - t0)
    log_storage(paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
