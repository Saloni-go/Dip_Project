#!/usr/bin/env python
"""Numerical cross-check of our resampling detector against the authors' reference implementation.

Run in the TESTING phase (not yet executed). Setup, outside this repo and outside the dip-ffpp env:
    git clone https://github.com/li-yanhao/ird ~/ffpp_tools/ird          # GPL-3.0, used only as an oracle
    conda create -n ird-ref -c conda-forge python=3.11 numpy scipy numba scikit-image pytorch-cpu pyyaml
    pip install iio ; (cd ~/ffpp_tools/ird && bash compile.sh)            # C++ TV denoiser
Then:
    conda run -n ird-ref python scripts/validate_resampling_vs_reference.py --ird ~/ffpp_tools/ird --mode reference
        -> writes reference NFA curves (npz) for the authors' example images
    python scripts/validate_resampling_vs_reference.py --ird ~/ffpp_tools/ird --mode ours
        -> runs our detector with variant=official_code (must match the reference closely) and
           variant=paper (documented differences), prints max |log10 NFA| differences and detected distances.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
IMAGES = ["img/baboon.png", "img/baboon_666.png"]          # 512 -> 666: expected d = +-512 mod 666 = {154, 512}
PREPROCS = ["rt", "none"]                                   # TV needs the compiled C++ binary; add "tv" when built
OURS = {"rt": "rank", "none": "none", "tv": "tv"}


def run_reference(ird: Path, out: Path) -> None:
    sys.path.insert(0, str(ird))
    import iio  # noqa: F401  (reference dependency)
    from src.ird import detect_resampling_with_cross_val, detect_resampling
    from src.misc import rgb2luminance
    res = {}
    for name in IMAGES:
        img = rgb2luminance(iio.read(str(ird / name)))
        for pp in PREPROCS:
            param = {"rt_size": 3} if pp == "rt" else None
            res[f"{Path(name).stem}__{pp}__v"] = detect_resampling(img, pp, 0.10, 20, "vertical", False, False,
                                                                   param, max_distance=img.shape[0] - 1)
            res[f"{Path(name).stem}__{pp}__cv"] = detect_resampling_with_cross_val(img, pp, 0.10, 20, False, False, param)
    np.savez(out, **res)
    print(f"wrote {out} ({len(res)} curves)")


def run_ours(ird: Path, ref_path: Path) -> None:
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from ffpp_dip.config import DEFAULTS
    from ffpp_dip.resampling.detector import ResamplingDetector
    from ffpp_dip.resampling.features import log_nfa
    ref = np.load(ref_path)
    base = {k: v for k, v in DEFAULTS["resampling"].items() if k not in ("plots", "compare", "workers")}
    for name in IMAGES:
        rgb = cv2.cvtColor(cv2.imread(str(ird / name)), cv2.COLOR_BGR2RGB)
        for pp in PREPROCS:
            for variant in ("official_code", "paper"):
                res = ResamplingDetector({**base, "variant": variant, "preprocess": OURS[pp]}).detect(rgb, "c0")
                for ax_ref, ax_ours in (("v", "v"), ("cv", "cv_h")):
                    r = log_nfa(ref[f"{Path(name).stem}__{pp}__{ax_ref}"])
                    o = log_nfa(res.nfa[ax_ours])
                    n = min(len(r), len(o))
                    diff = np.abs(r[:n] - o[:n])
                    print(f"{name:20s} {pp:4s} {variant:13s} {ax_ref:2s}  max|dlogNFA| {diff.max():8.3f}  "
                          f"argmin ref {int(np.argmin(r))} / ours {int(np.argmin(o))}  "
                          f"min ref {r.min():7.2f} / ours {o.min():7.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ird", type=Path, required=True)
    ap.add_argument("--mode", choices=["reference", "ours"], required=True)
    ap.add_argument("--ref-out", type=Path, default=REPO / "outputs" / "resampling_reference_curves.npz")
    a = ap.parse_args()
    run_reference(a.ird, a.ref_out) if a.mode == "reference" else run_ours(a.ird, a.ref_out)
