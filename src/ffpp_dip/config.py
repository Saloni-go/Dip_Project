"""YAML configuration loading with defaults and validation.

Relative paths in the config are resolved against the repository root, so the
same config works from any working directory (login node or SLURM job).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULTS: dict[str, Any] = {
    "dataset": {
        "root": None,
        "compressions": ["c0"],
        "methods": ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"],
        "expected_pairs": "splits",  # "splits" | "none" | [[a, b], ...]
        "splits_dir": "configs/ffpp_splits",
        "id_subset": None,
        "video_extensions": [".mp4"],
    },
    "metadata": {"use_ffprobe": True, "decode_check": "first", "workers": "auto"},
    "sampling": {
        "strategy": "uniform",
        "n_frames": 32,
        "margin_frames": 0,
        "jitter": False,
        "seed": 2026,
        "align_across_compressions": True,
        "write_csv": True,
    },
    "faces": {
        "detector": "mtcnn",              # mtcnn | color_blob (synthetic tests only)
        "device": "cpu",
        "mtcnn": {"min_face_size": 20, "thresholds": [0.6, 0.7, 0.7], "factor": 0.709},
        "min_confidence": 0.9,
        "select": "largest",              # largest | most_confident
        "box_source": "original",         # original | self
        "detect_on_manipulated": True,    # QA detection on fakes when box_source=original
        "enlarge": 1.3,
        "boundary": "shift",              # shift | pad
        "output_size": 224,
        "interpolation": "auto",          # auto | area | linear | cubic | lanczos
        "targets_per_shard": 5,
        "batch_size": 16,
        "visualization_dir": "visualizations/faces",
        "n_visual_samples": 8,
    },
    "wavelet": {
        "wavelet": "haar",                # Marini et al.: one-level Haar DWT per RGB channel
        "level": 1,
        "mode": "periodization",          # 224x224 -> exactly four 112x112 sub-bands
        "scale": "uint8",                 # uint8: coefficients in 0-255 intensity units | unit: /255
        "hist_bins": 128,
        "detail_hist_range": 64.0,        # detail histograms on [-64, 64] (uint8 units), overflow in end bins
        "near_zero_threshold": 1.0,       # |c| below this (uint8 units) counts as "near zero"
        "percentiles": [1, 5, 25, 50, 75, 95, 99],
        "chunk_size": 128,                # crops transformed at once (memory bound)
        "accumulate_maps": True,          # mean |coef| maps and paired |fake|-|real| maps
        "compare": {"levels": ["frame", "video"], "fdr_alpha": 0.05, "top_k": 15},
        "plots": {"dir": "visualizations/wavelet", "n_examples": 2, "seed": 0,
                  "distribution_stats": ["energy", "abs_mean", "kurtosis", "hist_entropy"],
                  "heatmap_stats": ["energy", "abs_mean", "kurtosis"]},
    },
    "spatial": {
        "channels": ["Y"],                # Y = BT.601 luma from RGB; any of Y, R, G, B
        "n_levels": 5,                    # Laplacian residual scales (MLPN uses five)
        "sobel_ksize": 3,
        "laplacian_ksize": 1,             # 1 -> 4-neighbour kernel [[0,1,0],[1,-4,1],[0,1,0]]
        "stat_border": 2,                 # pixels ignored at every map border in the statistics
        "hist_bins": 64,
        "hist_ranges": {"gauss": [0.0, 255.0], "lpyr": [-32.0, 32.0], "gradmag": [0.0, 256.0],
                        "lapresp": [-64.0, 64.0]},
        "edge_thresholds": [32.0, 128.0], # Sobel-magnitude thresholds (0-255 input) for edge density
        "orientation_bins": 8,            # gradient orientation histogram over [0, 180) degrees
        "orientation_min_magnitude": 4.0, # pixels with weaker gradients get zero orientation weight
        "percentiles": [1, 5, 25, 50, 75, 95, 99],
        "chunk_size": 64,
        "accumulate_maps": True,          # mean |Laplacian residual| / gradient maps per level
        "compare": {"levels": ["frame", "video"], "fdr_alpha": 0.05, "top_k": 15},
        "plots": {"dir": "visualizations/spatial", "n_examples": 2, "seed": 0,
                  "distribution_features": [["lpyr", "energy"], ["gradmag", "abs_mean"],
                                            ["gradmag", "edge_density_t32"], ["lapresp", "var"]],
                  "profile_features": [["lpyr", "energy"], ["lpyr", "kurtosis"], ["gradmag", "abs_mean"],
                                       ["gradmag", "edge_density_t32"], ["lapresp", "var"],
                                       ["gradmag", "ori_coherence"]],
                  "heatmap_stats": ["energy", "abs_mean", "kurtosis"]},
    },
    "outputs": {"dir": "outputs/prep"},
    "logging": {"dir": "logs", "level": "INFO"},
}


def _merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def resolve_path(path: str | Path | None, base: Path = REPO_ROOT) -> Path | None:
    """Expand ``~`` and make relative paths relative to the repo root."""
    if path is None:
        return None
    p = Path(path).expanduser()
    return p if p.is_absolute() else base / p


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = DEFAULTS
    if path is not None:
        with open(path) as fh:
            cfg = _merge(cfg, yaml.safe_load(fh) or {})
    cfg = _merge(cfg, overrides)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    from .dataset.layout import METHODS, canonical_compression

    ds = cfg["dataset"]
    bad = [m for m in ds["methods"] if m not in METHODS]
    if bad:
        raise ValueError(f"unknown methods {bad}; allowed: {list(METHODS)}")
    for c in ds["compressions"]:
        canonical_compression(c)
    ep = ds["expected_pairs"]
    if not (ep in ("splits", "none", None) or isinstance(ep, list)):
        raise ValueError("dataset.expected_pairs must be 'splits', 'none' or a list of [target, source] pairs")
    s = cfg["sampling"]
    if s["strategy"] != "uniform":
        raise ValueError("only sampling.strategy='uniform' is implemented")
    if int(s["n_frames"]) < 1 or int(s["margin_frames"]) < 0:
        raise ValueError("sampling.n_frames must be >= 1 and sampling.margin_frames >= 0")
    f = cfg["faces"]
    if f["detector"] not in ("mtcnn", "color_blob") or f["box_source"] not in ("original", "self") \
            or f["boundary"] not in ("shift", "pad") or f["select"] not in ("largest", "most_confident"):
        raise ValueError("invalid faces.detector / box_source / boundary / select")
    if float(f["enlarge"]) < 1.0 or int(f["output_size"]) < 8 or int(f["targets_per_shard"]) < 1:
        raise ValueError("faces.enlarge must be >= 1, output_size >= 8, targets_per_shard >= 1")
    w = cfg["wavelet"]
    if int(w["level"]) != 1:
        raise ValueError("wavelet.level must be 1 (one-level DWT as in the reference paper)")
    if w["scale"] not in ("uint8", "unit") or int(w["hist_bins"]) < 8 or float(w["detail_hist_range"]) <= 0:
        raise ValueError("invalid wavelet.scale / hist_bins / detail_hist_range")
    sp = cfg["spatial"]
    if not set(sp["channels"]) <= {"Y", "R", "G", "B"} or not sp["channels"]:
        raise ValueError("spatial.channels must be a non-empty subset of Y, R, G, B")
    if int(sp["n_levels"]) < 1 or int(sp["sobel_ksize"]) not in (1, 3, 5, 7) or int(sp["laplacian_ksize"]) not in (1, 3, 5):
        raise ValueError("invalid spatial.n_levels / sobel_ksize / laplacian_ksize")
    if cfg["metadata"]["decode_check"] not in ("none", "first", "full"):
        raise ValueError("metadata.decode_check must be one of none|first|full")
