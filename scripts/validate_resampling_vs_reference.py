#!/usr/bin/env python
"""Numerical cross-check of our resampling detector against the authors' reference implementation
(github.com/li-yanhao/ird, GPL-3.0; used only as an oracle, nothing copied).

Step 1 - authors' code, in its own env (ird-ref), outside this repo:
    ~/miniforge3/envs/ird-ref/bin/python scripts/validate_resampling_vs_reference.py --mode reference \
        --ird ~/ffpp_tools/ird --out reports/reference_check
Step 2 - our code (dip-ffpp env), compares and writes table + figure:
    python scripts/validate_resampling_vs_reference.py --mode ours --ird ~/ffpp_tools/ird --out reports/reference_check

Cases: the authors' example images (baboon 512 px = original, baboon_666 = upsampled 512 -> 666;
pashmina JPEG pair), preprocessing rank transform ("rt") and none, single axis (rows) and the
bidirectional cross-validated curve. Our detector runs in two variants: official_code (should match
the reference numerically) and paper (our default; may differ only through the documented points).
TV preprocessing is not compared: the authors' TV is a separate C++ program not built here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CASES = [  # image, is_jpeg, expected distances (theory: +-M mod N), note
    ("img/baboon.png", False, [], "original 512x512, not resampled"),
    ("img/baboon_666.png", False, [154, 512], "512 -> 666 upsampled"),
    ("img/pashmina.jpg", True, [], "original JPEG"),
    ("img/pashmina_720.jpg", True, None, "resampled JPEG (factor not given)"),
]
PREPROCS = ["rt", "none"]
OURS = {"rt": "rank", "none": "none"}
LOG_FLOOR = -300.0


def lognfa(x):
    with np.errstate(divide="ignore"):
        return np.maximum(np.log10(np.asarray(x, dtype=float)), LOG_FLOOR)


def read_rgb(path: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def run_reference(ird: Path, out: Path) -> None:
    sys.path.insert(0, str(ird))
    from src.ird import detect_resampling, detect_resampling_with_cross_val
    from src.misc import rgb2luminance
    res = {}
    for name, is_jpeg, _, _ in CASES:
        img = rgb2luminance(read_rgb(ird / name).astype(np.float64))
        for pp in PREPROCS:
            param = {"rt_size": 3} if pp == "rt" else None
            key = f"{Path(name).stem}__{pp}"
            res[key + "__v"] = detect_resampling(img, pp, 0.10, 20, "vertical", is_jpeg, False, param,
                                                 max_distance=img.shape[0] - 1)
            res[key + "__cv"] = detect_resampling_with_cross_val(img, pp, 0.10, 20, is_jpeg, False, param)
            print(f"reference {key}: min log10 NFA v {lognfa(res[key + '__v']).min():.2f}, cv {lognfa(res[key + '__cv']).min():.2f}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "reference_curves.npz", **res)
    print(f"wrote {out / 'reference_curves.npz'} ({len(res)} curves)")


def summarize(curve, expected):
    lg = lognfa(curve)
    d = int(np.argmin(lg))
    sig = np.flatnonzero(lg < 0)
    row = {"min_log10_nfa": float(lg[d]), "d_star": d, "n_distances_nfa_lt_1": int(len(sig)),
           "significant_distances": " ".join(map(str, sig[:12])) + (" ..." if len(sig) > 12 else "")}
    if expected:
        near = [e + s for e in expected for s in (-1, 0, 1) if 0 <= e + s < len(lg)]
        row["min_log10_nfa_at_expected"] = float(lg[near].min())
        row["d_star_is_expected"] = d in near
    return row


def run_ours(ird: Path, out: Path) -> None:
    sys.path.insert(0, str(REPO / "src"))
    import pandas as pd
    from ffpp_dip.config import DEFAULTS
    from ffpp_dip.resampling.detector import ResamplingDetector
    ref = np.load(out / "reference_curves.npz")
    base = {k: v for k, v in DEFAULTS["resampling"].items() if k not in ("plots", "compare", "workers")}
    rows, curves = [], {}
    for name, is_jpeg, expected, note in CASES:
        rgb = read_rgb(ird / name)
        stem = Path(name).stem
        for pp in PREPROCS:
            key = f"{stem}__{pp}"
            for ax_ref, ax_ours in (("v", "v"), ("cv", "cv_h")):
                r = ref[f"{key}__{ax_ref}"]
                rows.append({"image": stem, "note": note, "preproc": pp, "curve": ax_ref, "implementation": "authors (reference)",
                             "max_abs_diff_log10_nfa_vs_reference": 0.0, **summarize(r, expected)})
                curves[(stem, pp, ax_ref, "authors")] = lognfa(r)
            for variant in ("official_code", "paper"):
                det = ResamplingDetector({**base, "variant": variant, "preprocess": OURS[pp],
                                          "jpeg_suppression": bool(is_jpeg)})
                res = det.detect(rgb, "jpeg" if is_jpeg else "c0")
                for ax_ref, ax_ours in (("v", "v"), ("cv", "cv_h")):
                    o, r = res.nfa[ax_ours], ref[f"{key}__{ax_ref}"]
                    n = min(len(o), len(r))
                    diff = float(np.max(np.abs(lognfa(o[:n]) - lognfa(r[:n]))))
                    rows.append({"image": stem, "note": note, "preproc": pp, "curve": ax_ref,
                                 "implementation": f"ours ({variant})", "max_abs_diff_log10_nfa_vs_reference": diff,
                                 **summarize(o, expected)})
                    curves[(stem, pp, ax_ref, variant)] = lognfa(o)
    table = pd.DataFrame(rows)
    table.to_csv(out / "reference_comparison.csv", index=False)
    print(table[["image", "preproc", "curve", "implementation", "min_log10_nfa", "d_star", "n_distances_nfa_lt_1",
                 "max_abs_diff_log10_nfa_vs_reference"]].round(3).to_string(index=False))
    plot(curves, out / "reference_curves.png")


def plot(curves, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(REPO / "src"))
    from ffpp_dip.viz.style import apply_style
    apply_style()
    images = ["baboon", "baboon_666", "pashmina", "pashmina_720"]
    fig, axes = plt.subplots(len(images), 2, figsize=(13, 2.9 * len(images)), squeeze=False)
    style = {"authors": ("#0b0b0b", 2.2, "-"), "official_code": ("#eb6834", 1.3, "--"), "paper": ("#2a78d6", 1.1, "-")}
    for i, img in enumerate(images):
        for j, pp in enumerate(PREPROCS):
            ax = axes[i, j]
            for impl, (col, lw, ls) in style.items():
                c = curves.get((img, pp, "cv", impl))
                if c is not None:
                    lab = {"authors": "authors' code", "official_code": "ours (official_code)", "paper": "ours (paper)"}[impl]
                    ax.plot(np.arange(len(c)), c, color=col, lw=lw, ls=ls, label=lab)
            ax.axhline(0, color="#c3c2b7", lw=1, ls=":")
            ax.set_title(f"{img} - preprocessing {pp} - cross-validated", fontsize=9)
            ax.set_ylabel("log10 NFA(d)")
            if i == len(images) - 1:
                ax.set_xlabel("distance d")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ird", type=Path, required=True)
    ap.add_argument("--mode", choices=["reference", "ours"], required=True)
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "reference_check")
    a = ap.parse_args()
    run_reference(a.ird, a.out) if a.mode == "reference" else run_ours(a.ird, a.out)
