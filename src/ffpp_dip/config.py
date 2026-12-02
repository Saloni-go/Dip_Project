"""YAML configuration loading with defaults and validation.

Relative paths in the config are resolved against the repository root, so the
same config works from any working directory (login node or SLURM job).
"""
from __future__ import annotations

import copy
import os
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
        "alignment_check": {"enabled": True, "n_frames": 8, "max_offset": 3, "tolerance_db": 0.5,
                            "min_fraction": 0.8, "downscale": 4},
        # Per-frame time mapping fake -> original (dataset/alignment.py, frame_map_pair) for datasets whose fakes are
        # not index-aligned (DFD). When enabled it replaces alignment_check; sampled original frames are j(k).
        "frame_map": {"enabled": False, "downscale": 10, "min_psnr_db": 30.0, "min_margin_db": 0.5, "window": 15,
                      "max_dev": 2},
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
        "manifest_variant": "uniform",    # uniform (default) | iframe (experiments/decoding.py writes it)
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
        "box_reference": "per_compression",  # per_compression | c0 | c23 | c40 (shared crop window across levels)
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
    "resampling": {
        "variant": "paper",               # paper | official_code (reference implementation behaviour)
        "sources": ["native", "control"], # native = original-resolution crop window; control = 224 crops (known resize)
        "preprocess": "auto",             # auto: rank for c0, tv for c23/c40 (paper Sec. III-B/IV-A) | rank | tv | none
        "rank_half_size": 3,              # 7x7 neighbourhood (paper App. F)
        "tv_lambda": 1.0,                 # paper App. F
        "tv_dt": 0.248,                   # IPOL Chambolle code [15]
        "tv_tolerance": 0.001,            # IPOL Chambolle code [15]
        "tv_max_iter": 5000,              # safeguard (not in [15])
        "patch_ratio": 0.10,              # l = round(0.10 N), reference code WINDOW_RATIO
        "r": 20,                          # local-maximum half range, reference code NB_NEIGHBOR
        "directions": "both",
        "cross_validation": True,         # paper Sec. III-D
        "beta": 0.005,                    # reference code TOL_RATIO
        "jpeg_suppression": "auto",       # auto: off for c0, on for c23/c40 (H.264 extension - see docs) | true | false
        "jpeg_block": 8,                  # paper Sec. III-C
        "jpeg_post_suppress": 3,          # paper Sec. III-C
        "epsilon": 1.0,                   # a contrario default
        "reference_log_thresholds": {"rank": -5.0, "tv": -7.0, "none": -17.0},  # reference code LOG_THRESHOLDS
        "store_curves": True,
        "workers": "auto",
        "compare": {"levels": ["frame", "video"], "fdr_alpha": 0.05},
        "plots": {"dir": "visualizations/resampling", "n_examples": 1, "seed": 0},
    },
    "colour": {
        "luminance_channels": ["Y", "L", "V"],                     # Talib et al. l = {L, Y, V}
        "chrominance_channels": ["Cb", "Cr", "a", "b", "H", "S"],  # Talib et al. c = {a, b, Cb, Cr, H, S}
        "rgb_channels": ["R", "G", "B"],                           # reference only (not in the paper)
        "precision": "uint8",             # uint8 = OpenCV 8-bit conversion | float = same units, no rounding
        "stat_border": 2,                 # ignore 2 px per side (border-extrapolated residuals)
        "hist_bins": 64,
        "hp_hist_range": 64.0,            # residual histograms on [-64, 64] (8-bit units)
        "percentiles": [1, 5, 25, 50, 75, 95, 99],
        "hue_mode": "paper",              # paper = linear filter on H only | circular = also wrap-aware hue residual
        "hue_min_saturation": 20.0,       # hue statistics only where S >= 20 (hue defined)
        "chunk_size": 64,
        "accumulate_maps": True,
        "map_channels": ["Y", "Cb", "Cr"],
        "compare": {"levels": ["frame", "video"], "fdr_alpha": 0.05},
        "plots": {"dir": "visualizations/colour", "n_examples": 1, "seed": 0,
                  "heatmaps": [["raw", "mean"], ["raw", "std"], ["hp", "energy"], ["hp", "kurtosis"]],
                  "distributions": [["raw", "std"], ["hp", "energy"], ["hp", "hist_entropy"]],
                  "hist_distance": "js"},
    },
    "evaluation": {
        "run_name": "main",
        "families": ["wavelet", "spatial", "resampling", "colour"],
        "compressions": None,             # None = every compression level present in the branch outputs
        "exclude_patterns": [r"^rs_.*_(status|preproc|error)$",
                             r"^rs_.*_(N_v|N_h|n_patches|n_tests_[vh]|tv_iterations|jpeg_handling)$",
                             r"^rs_.*_d_star_", r"^rs_control_"],
        "inference": {"n_permutations": 10000, "exact_max": 16, "n_bootstrap": 2000, "ci_level": 0.95,
                      "ovl_bins": 50, "mixed_model": False, "seed": 2026},
        "multiple_testing": {"p_column": "p_signflip_video", "methods": ["bh", "by", "holm"],
                             "scopes": ["primary", "global"]},
        "interpretation": {"alpha": 0.05, "magnitude_thresholds": [0.2, 0.5, 0.8], "min_videos": 5,
                           "ovl_high": 0.8, "attenuation_flag": 0.5, "shortlist_k": 12, "redundancy_rho": 0.9},
        "plots": {"dir": "visualizations/evaluation", "n_feature_plots": 6},
        "dir_name": "evaluation",         # <outputs.dir>/<dir_name>/ (integrated tables + runs)
    },
    "experiments": {
        "reference_level": "c0",
        "n_permutations": 10000, "exact_max": 16, "seed": 2026,
        "ccc_stable": 0.9,                # concordance above which a feature counts as compression-stable
        "retained_min": 0.5,              # d_av(level) / d_av(ref) needed to call a signal retained
        "shift_large": 0.5,               # |standardized compression shift| flagged as sensitive
        "alignment_max_offset": 2,
        "iframe_n_frames": 16, "iframe_min_frames": 4,
        "profile_k": 20, "trajectory_k": 4,
        "plots": {"dir": "visualizations/experiments"},
    },
    "temporal": {
        # Clips of consecutive frames (same indices in the original and its fakes), one face window per clip
        # detected on the original (no box jitter); features in temporal/features.py.
        "n_clips": 8, "clip_length": 8, "margin_frames": 0,
        "inner_frac": 0.5, "band": [0.6, 0.9],   # face core and ring around the face-box edge (crop fractions)
        "targets": None,                  # None = every target of the study's manifest; or a list of ids (pilot)
        "box_source": "original",         # self detects independently in each video
        "box_reference": None,            # e.g. c0: one window per clip from the c0 original, reused at every level
        "workers": "auto",
    },
    "combination": {
        # Do the four families carry more information together than alone? Cross-fitted models with folds
        # grouped by official split pair {a, b} (a_b contains b's face, so grouping by target alone would leak
        # identities). Folds are shared across compression levels, so train-c0 -> test-c40 is also leak-free.
        "families": ["wavelet", "spatial", "resampling", "colour"],
        "tasks": ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "any"],  # any = real vs every fake
        "levels": None,                   # None = every compression level present
        "n_folds": 5, "n_repeats": 3, "inner_folds": 3,
        "Cs": [0.001, 0.01, 0.1, 1.0],    # L2 logistic regression, C chosen by inner grouped CV (AUC)
        "max_iter": 3000,
        "family_ablation": True,          # each family alone + all-but-one family (logistic regression)
        "hgb_feature_sets": ["all"],      # gradient boosting (interactions) on these feature sets
        "hgb": {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 40,
                "l2_regularization": 1.0},
        "mixed_training": True,           # also train on all levels pooled (feature set "all")
        "n_null": 20, "null_level": "c0", # video-label permutations within split pairs (logreg, all features)
        "n_bootstrap": 500,               # cluster bootstrap over split pairs for the AUC intervals
        "top_k": 15,
        "seed": 2026,
        "n_jobs": "auto",                 # auto = $SLURM_CPUS_PER_TASK (1 on the login node)
        "plots": {"dir": "visualizations/combination"},
        "dir_name": "combination",        # <outputs.dir>/<dir_name>/
    },
    "outputs": {"dir": "outputs/prep"},
    # Optional per-branch output directory names under outputs.dir (e.g. {resampling: resampling_grid16}
    # for a re-run with other settings next to the original results); every reader and writer uses them.
    "branch_dirs": {},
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


STORAGE_DIRS = ("data", "outputs", "visualizations")


def resolve_path(path: str | Path | None, base: Path = REPO_ROOT) -> Path | None:
    """Expand ``~`` and make relative paths relative to the repo root.

    On ADA the repo's data/, outputs/ and visualizations/ are symlinks into /share1, which only the
    login nodes can see. SLURM jobs stage these directories to node-local scratch and export
    DIP_STORAGE (scripts/slurm/_env.sh); relative paths starting with one of STORAGE_DIRS are then
    resolved under $DIP_STORAGE instead of the repo.
    """
    if path is None:
        return None
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    storage = os.environ.get("DIP_STORAGE")
    if storage and p.parts and p.parts[0] in STORAGE_DIRS:
        return Path(storage) / p
    return base / p


def _read_yaml(path: str | Path, depth: int = 0) -> dict:
    """YAML with optional inheritance: a top-level `base: <path>` (relative to the repo root) is loaded
    first and this file's values are merged over it."""
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    base = data.pop("base", None)
    if base is not None:
        if depth > 5:
            raise ValueError(f"config inheritance too deep at {path}")
        data = _merge(_read_yaml(resolve_path(base), depth + 1), data)
    return data


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = DEFAULTS
    if path is not None:
        cfg = _merge(cfg, _read_yaml(path))
    cfg = _merge(cfg, overrides)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    from .dataset.layout import METHODS, OTHER_KNOWN_METHODS, canonical_compression

    ds = cfg["dataset"]
    allowed = list(METHODS) + list(OTHER_KNOWN_METHODS)   # DeepFakeDetection: cross-dataset study (configs/dfd*.yaml)
    bad = [m for m in ds["methods"] if m not in allowed]
    if bad:
        raise ValueError(f"unknown methods {bad}; allowed: {allowed}")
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
    rs = cfg["resampling"]
    if rs["variant"] not in ("paper", "official_code") or rs["preprocess"] not in ("auto", "rank", "tv", "none") \
            or rs["directions"] not in ("both", "v", "h") or not set(rs["sources"]) <= {"native", "control"}:
        raise ValueError("invalid resampling.variant / preprocess / directions / sources")
    if not 0 < float(rs["patch_ratio"]) < 0.5 or int(rs["r"]) < 1 or float(rs["epsilon"]) <= 0:
        raise ValueError("invalid resampling.patch_ratio / r / epsilon")
    co = cfg["colour"]
    from .colour.spaces import CHANNELS as _COLOUR_CHANNELS
    for key, grp in (("luminance_channels", "luma"), ("chrominance_channels", "chroma"), ("rgb_channels", "rgb")):
        bad = [c for c in co[key] if c not in _COLOUR_CHANNELS or _COLOUR_CHANNELS[c].group != grp]
        if bad:
            raise ValueError(f"colour.{key}: {bad} are not {grp} channels")
    if co["precision"] not in ("uint8", "float") or co["hue_mode"] not in ("paper", "circular"):
        raise ValueError("invalid colour.precision / hue_mode")
    br = cfg["faces"].get("box_reference", "per_compression")
    if br != "per_compression":
        canonical_compression(br)
    if cfg["sampling"].get("manifest_variant", "uniform") not in ("uniform", "iframe"):
        raise ValueError("sampling.manifest_variant must be uniform or iframe")
    if cfg["metadata"]["decode_check"] not in ("none", "first", "full"):
        raise ValueError("metadata.decode_check must be one of none|first|full")
