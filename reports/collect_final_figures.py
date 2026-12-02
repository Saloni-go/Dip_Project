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
# Section II.14 (H.264 grid fix): comparison figures written by scripts/grid16_comparison.py to the home
# directory on ADA (the fix's outputs are there because /share1 was near its file quota).
H = Path.home() / "dip_ffpp_results" / "comparison"
EXTRA = {"main50/grid16_d_ratio.png": H / "main50" / "d_ratio.png",
         "compression50/grid16_rates.png": H / "compression50" / "rates.png",
         # Section II.16 (temporal analysis), written by scripts/temporal_summary.py
         "compression50/temporal_key_effects.png": H.parent / "temporal_summary" / "compression50" / "key_effects.png",
         # Section II.19 (cross-dataset, DFD), written by scripts/cross_dataset.py to ~/dip_dfd on ADA
         "dfd50/transfer.png": Path.home() / "dip_dfd/outputs/dfd50/cross_dataset/transfer.png",
         "dfd50/replication_scatter.png": Path.home() / "dip_dfd/outputs/dfd50/cross_dataset/replication_scatter.png",
         "dfd50/temporal_transfer.png": Path.home() / "dip_dfd/outputs/dfd50/cross_dataset_temporal/transfer.png"}
for name, src in list(FIGS.items()) + list(EXTRA.items()):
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
