#!/usr/bin/env python
"""Copy the figures used in reports/pilot_report.md from /share1 into reports/figures/pilot (downscaled).

Run on the ADA login node (reads /share1):  python reports/collect_pilot_figures.py
"""
from pathlib import Path

from PIL import Image

V = Path("/share1/saloni.goyal/dip_ffpp/visualizations")
OUT = Path(__file__).resolve().parent / "figures" / "pilot"
MAX_W = 1700
FIGS = {  # report name -> source (relative to V); (crop_top_fraction)
    "crop_samples.jpg": ("pilot/faces/crop_samples.png", 0.025),
    "clustering_c0.png": ("pilot/evaluation/main/clustering_c0.png", 0),
    "effect_by_family_c0.png": ("pilot/evaluation/main/effect_by_family_c0.png", 0),
    "subbands_NeuralTextures.jpg": ("pilot/wavelet/subbands_NeuralTextures_599_f00005.png", 0),
    "scale_profile.png": ("pilot/spatial/scale_profile.png", 0),
    "detection_rates.png": ("pilot/resampling/detection_rates.png", 0),
    "resampling_example_NeuralTextures.jpg": ("pilot/resampling/example_NeuralTextures_599_f00005.png", 0),
    "luma_vs_chroma.png": ("pilot/colour/luma_vs_chroma.png", 0),
    "retention_wavelet.png": ("compression/experiments/compression/retention_wavelet.png", 0),
    "stability_wavelet.png": ("compression/experiments/compression/stability_wavelet.png", 0),
    "frame_types.png": ("compression/experiments/decoding/frame_types.png", 0),
}

OUT.mkdir(parents=True, exist_ok=True)
for name, (src, crop_top) in FIGS.items():
    im = Image.open(V / src).convert("RGB")
    if crop_top:
        im = im.crop((0, int(im.height * crop_top), im.width, im.height))
    if im.width > MAX_W:
        im = im.resize((MAX_W, round(im.height * MAX_W / im.width)), Image.LANCZOS)
    im.save(OUT / name, **({'quality': 88, 'optimize': True} if name.endswith('.jpg') else {'optimize': True}))
    print(f"{name}: {im.size} {(OUT / name).stat().st_size // 1024} kB  <- {src}")
