#!/usr/bin/env python
"""Copy the Part II figures from /share1 into reports/figures/{main50,compression50} (downscaled)."""
from pathlib import Path

from PIL import Image

V = Path("/share1/saloni.goyal/dip_ffpp/visualizations")
R = Path(__file__).resolve().parent / "figures"
MAX_W = 1700
FIGS = {
    "main50/clustering_c0.png": "main50/evaluation/main/clustering_c0.png",
    "main50/effect_by_family_c0.png": "main50/evaluation/main/effect_by_family_c0.png",
    "main50/detection_rates.png": "main50/resampling/detection_rates.png",
    "main50/pattern_counts.png": "experiments/cross_method/pattern_counts.png",
    "main50/hist_distance_ratio.png": "main50/colour/hist_distance_ratio.png",
    "main50/d_ratio_native.png": "main50/resampling/d_ratio_native.png",
    "compression50/retention_wavelet.png": "compression50/experiments/compression/retention_wavelet.png",
    "compression50/stability_wavelet.png": "compression50/experiments/compression/stability_wavelet.png",
    "compression50/stability_spatial.png": "compression50/experiments/compression/stability_spatial.png",
    "compression50/stability_colour.png": "compression50/experiments/compression/stability_colour.png",
    "compression50/ccc_vs_retention.png": "compression50/experiments/compression/ccc_vs_retention.png",
    "compression50/frame_types.png": "compression50/experiments/decoding/frame_types.png",
    "compression50/combination_featuresets.png": "compression50/combination/featuresets_auc_frame.png",
    "compression50/combination_transfer.png": "compression50/combination/transfer_logreg_auc_frame.png",
    "compression50/combination_vs_compression.png": "compression50/combination/vs_compression_auc_frame.png",
}
for name, src in FIGS.items():
    p = V / src
    if not p.is_file():
        print(f"missing (skipped): {src}")
        continue
    im = Image.open(p).convert("RGB")
    if im.width > MAX_W:
        im = im.resize((MAX_W, round(im.height * MAX_W / im.width)), Image.LANCZOS)
    (R / name).parent.mkdir(parents=True, exist_ok=True)
    im.save(R / name, optimize=True)
    print(f"{name}: {im.size}")
