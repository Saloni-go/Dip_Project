"""Resampling-branch figures.

  example_<method>_<target>_f<frame>.png  one matched pair (native crops): luminance, preprocessed
                                          residual, log|DFT|, and log10 NFA(d) curves along both
                                          axes and after cross validation, real vs fake, with the
                                          epsilon and reference thresholds
  lognfa_min_<source>.png                 distribution of min log10 NFA per category
  detection_rates.png                     detection rate (Wilson 95% CI) per category, source, rule
  d_ratio_<source>.png                    histogram of d*/N of detected crops per category
  mean_curves_<source>.png                median log10 NFA versus d/N per category (curves resampled
                                          onto a common d/N grid for display only)
  positive_control.png                    control crops: detected distance vs expected +-crop_side mod 224
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..analysis.runner import branch_dir, load_features
from ..config import resolve_path
from ..faces.preprocess import faces_dir
from ..faces.store import FaceCropStore
from ..video.reader import iter_frames_at
from ..viz.common import boxes, category_legend, clean_axes
from ..viz.style import AXIS, CATEGORY_COLORS, INK_2, LABELS, MUTED, SEQUENTIAL, SHORT, apply_style, ordered_categories, save
from .compare import run_compare
from .detector import ResamplingDetector, expected_distances
from .extract import load_curves, settings
from .features import log_nfa

log = logging.getLogger(__name__)
AX_LABEL = {"v": "first axis (rows)", "h": "second axis (columns)", "cv_v": "rows, cross-validated",
            "cv_h": "columns, cross-validated"}


def _native_crop(root: Path, row) -> np.ndarray:
    import cv2
    for _, bgr in iter_frames_at(root / row["rel_path"], [int(row["frame_index"])]):
        y0, y1, x0, x1 = (int(row[k]) for k in ("crop_y0", "crop_y1", "crop_x0", "crop_x1"))
        return cv2.cvtColor(np.ascontiguousarray(bgr[y0:y1, x0:x1]), cv2.COLOR_BGR2RGB)
    raise RuntimeError("frame not read")


def plot_example(real: np.ndarray, fake: np.ndarray, method: str, compression: str, s: dict, title: str,
                 out: Path) -> Path:
    apply_style()
    det = ResamplingDetector(s)
    rr = det.detect(real, compression, keep_residual=True)
    rf = det.detect(fake, compression, keep_residual=True)
    ref = s["reference_log_thresholds"].get(rr.preproc_info["preproc"])
    axes_keys = [a for a in ("v", "h", "cv_v") if a in rr.nfa]
    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.1])
    for row, (res, img, lab) in enumerate([(rr, real, "real"), (rf, fake, LABELS[method])]):
        panels = [(img, None, f"{lab}: crop {img.shape[0]}px"),
                  (res.residual, "gray", f"{lab}: {res.preproc_info['preproc']} residual"),
                  (np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(res.residual, norm="ortho")))), SEQUENTIAL,
                   f"{lab}: log(1+|DFT|)")]
        for k, (im, cmap, t) in enumerate(panels):
            ax = fig.add_subplot(gs[row, 2 * k:2 * k + 2])
            ax.imshow(im, cmap=cmap)
            ax.set_title(t, fontsize=9)
            clean_axes(ax)
    for k, a in enumerate(axes_keys):
        ax = fig.add_subplot(gs[2, 2 * k:2 * k + 2])
        for res, col, lab in ((rr, CATEGORY_COLORS["original"], "Real"), (rf, CATEGORY_COLORS[method], LABELS[method])):
            ax.plot(np.arange(len(res.nfa[a])), log_nfa(res.nfa[a]), color=col, linewidth=1.2, label=lab)
        ax.axhline(np.log10(float(s["epsilon"])), color=AXIS, linewidth=1, linestyle="--")
        if ref is not None:
            ax.axhline(ref, color=MUTED, linewidth=1, linestyle=":")
        ax.set_xlabel("distance d (spectral components)")
        ax.set_ylabel("log10 NFA(d)")
        ax.set_title(AX_LABEL[a], fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(f"{title}\ndashed: epsilon = {s['epsilon']}; dotted: reference threshold of the authors' code "
                 f"(not calibrated for face crops)", fontsize=10)
    fig.tight_layout()
    return save(fig, out)


def plot_lognfa_distribution(feats: pd.DataFrame, src: str, s: dict, out: Path) -> Path:
    apply_style()
    f = feats[feats[f"rs_{src}_status"] == "ok"]
    cat = np.where(f["role"] == "original", "original", f["method"])
    cats = ["original"] + ordered_categories(set(cat) - {"original"})
    data = [f.loc[cat == c, f"rs_{src}_lognfa_min"].to_numpy() for c in cats]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    boxes(ax, data, range(1, len(cats) + 1), [CATEGORY_COLORS[c] for c in cats], 0.6)
    ax.axhline(np.log10(float(s["epsilon"])), color=AXIS, linewidth=1, linestyle="--")
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels([SHORT[c] for c in cats])
    ax.set_ylabel("min_d log10 NFA (decision curves)")
    ax.set_title(f"Most significant spectral-correlation distance per crop ({src} crops)")
    ax.grid(axis="x", visible=False)
    return save(fig, out)


def plot_detection_rates(rates: pd.DataFrame, out: Path) -> Path:
    apply_style()
    combos = [(s, r) for s in rates["source"].unique() for r in rates["rule"].unique()]
    fig, axes = plt.subplots(1, len(combos), figsize=(4.4 * len(combos), 3.8), squeeze=False)
    for ax, (src, rule) in zip(axes[0], combos):
        g = rates[(rates["source"] == src) & (rates["rule"] == rule)]
        cats = ["original"] + ordered_categories(set(g["category"]) - {"original"})
        g = g.set_index("category").reindex(cats)
        x = np.arange(len(cats))
        ax.bar(x, g["rate"], 0.65, color=[CATEGORY_COLORS[c] for c in cats],
               yerr=[g["rate"] - g["ci_low"], g["ci_high"] - g["rate"]],
               error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3})
        for xi, (rate, n) in enumerate(zip(g["rate"], g["n"])):
            if np.isfinite(rate):
                ax.text(xi, min(rate + 0.06, 1.02), f"{rate:.0%}\nn={int(n)}", ha="center", fontsize=7, color=INK_2)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[c] for c in cats])
        ax.set_ylim(0, 1.15)
        ax.set_title(f"{src}: {rule}", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("share of crops called resampled")
    fig.tight_layout()
    return save(fig, out)


def plot_d_ratio(feats: pd.DataFrame, src: str, axis: str, out: Path) -> Path | None:
    f = feats[(feats[f"rs_{src}_status"] == "ok") & (feats[f"rs_{src}_detected_eps"] == 1)]
    col = f"rs_{src}_d_ratio_{axis}"
    if f.empty or col not in f.columns:
        return None
    apply_style()
    cat = np.where(f["role"] == "original", "original", f["method"])
    cats = ["original"] + ordered_categories(set(cat) - {"original"})
    fig, axes = plt.subplots(len(cats), 1, figsize=(7, 1.4 * len(cats) + 1), sharex=True, squeeze=False)
    bins = np.linspace(0, 1, 51)
    for ax, c in zip(axes[:, 0], cats):
        v = f.loc[cat == c, col]
        ax.hist(v, bins=bins, color=CATEGORY_COLORS[c])
        ax.set_ylabel(f"{SHORT[c]}\n(n={len(v)})", fontsize=8)
    axes[-1, 0].set_xlabel("d* / N  (detected crops only)")
    fig.suptitle(f"Where the most significant distance lies ({src} crops, {AX_LABEL[axis]})", fontsize=10)
    fig.tight_layout()
    return save(fig, out)


def plot_mean_curves(cfg: dict, feats: pd.DataFrame, src: str, axis: str, out: Path, grid: int = 200) -> Path | None:
    curves = load_curves(cfg, src, axis)
    if not curves:
        return None
    apply_style()
    f = feats[feats["sample_id"].isin(curves.keys())]
    cat = np.where(f["role"] == "original", "original", f["method"])
    cats = ["original"] + ordered_categories(set(cat) - {"original"})
    xs = np.linspace(0, 1, grid, endpoint=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in cats:
        ids = f.loc[cat == c, "sample_id"]
        stack = np.stack([np.interp(xs, np.arange(len(curves[i])) / len(curves[i]), curves[i]) for i in ids])
        ax.plot(xs, np.median(stack, axis=0), color=CATEGORY_COLORS[c], label=f"{LABELS[c]} (n={len(ids)})")
    ax.set_xlabel("d / N")
    ax.set_ylabel("median log10 NFA")
    ax.set_title(f"Median NFA curve per category ({src} crops, {AX_LABEL[axis]}; display interpolation)")
    ax.legend(fontsize=7)
    return save(fig, out)


def plot_positive_control(feats: pd.DataFrame, out: Path) -> Path | None:
    col = "rs_control_d_star_cv_v" if "rs_control_d_star_cv_v" in feats.columns else "rs_control_d_star_v"
    if "rs_control_status" not in feats.columns or col not in feats.columns or "crop_side" not in feats.columns:
        return None
    f = feats[feats["rs_control_status"] == "ok"]
    if f.empty:
        return None
    apply_style()
    exp_main = []
    for side, d in zip(f["crop_side"], f[col]):
        e = expected_distances(int(side), 224, include_neighbours=False)
        exp_main.append(min(e, key=lambda x: abs(x - d)) if e else np.nan)
    exp_main = np.asarray(exp_main, dtype=float)
    det = (f["rs_control_detected_eps"] == 1).to_numpy()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(exp_main[det], f.loc[det, col], s=10, color=CATEGORY_COLORS["original"], label="detected")
    ax.scatter(exp_main[~det], f.loc[~det, col], s=10, color=MUTED, label="not detected")
    ax.plot([0, 224], [0, 224], color=AXIS, linewidth=1)
    ax.set_xlabel("expected distance (nearest of +-crop_side mod 224)")
    ax.set_ylabel("most significant distance d*")
    ax.set_title("Positive control: 224x224 crops resized from crop_side px")
    ax.legend(fontsize=7)
    return save(fig, out)


def run_plots(cfg: dict) -> list[Path]:
    from ..pipeline import dataset_root

    rs = cfg["resampling"]
    ps = rs["plots"]
    s = settings(cfg)
    vdir = resolve_path(ps["dir"])
    comp_dir = branch_dir(cfg, "resampling") / "comparison"
    if not (comp_dir / "detection_rates.csv").is_file():
        run_compare(cfg)
    feats = load_features(cfg, "resampling")
    rates = pd.read_csv(comp_dir / "detection_rates.csv")
    store = FaceCropStore(faces_dir(cfg))
    meta = store.meta.set_index("sample_id")
    feats = feats.join(meta[["crop_side"]], on="sample_id") if "crop_side" not in feats.columns else feats
    paths: list[Path] = []

    if "native" in rs["sources"]:
        root = dataset_root(cfg)
        pairs = store.pairs()
        for m in ordered_categories(pairs["method"].unique()):
            pm = pairs[pairs["method"] == m]
            for r in pm.sample(n=min(int(ps["n_examples"]), len(pm)), random_state=int(ps["seed"])).itertuples():
                real_row, fake_row = meta.loc[r.sample_id_real], meta.loc[r.sample_id_fake]
                if bool(real_row["crop_padded"]):
                    continue
                paths.append(plot_example(_native_crop(root, real_row), _native_crop(root, fake_row), m,
                                          real_row["compression"], s,
                                          f"{LABELS[m]} vs real - target {r.target_id}, frame {int(r.frame_index)} (native crops)",
                                          vdir / f"example_{m}_{r.target_id}_f{int(r.frame_index):05d}.png"))
    for src in rs["sources"]:
        if f"rs_{src}_status" not in feats.columns:
            continue
        paths.append(plot_lognfa_distribution(feats, src, s, vdir / f"lognfa_min_{src}.png"))
        axis = "cv_v" if rs["cross_validation"] else "v"
        for p in (plot_d_ratio(feats, src, axis, vdir / f"d_ratio_{src}.png"),
                  plot_mean_curves(cfg, feats, src, axis, vdir / f"mean_curves_{src}.png")):
            if p:
                paths.append(p)
    paths.append(plot_detection_rates(rates, vdir / "detection_rates.png"))
    if "control" in rs["sources"]:
        p = plot_positive_control(feats, vdir / "positive_control.png")
        if p:
            paths.append(p)
    log.info("resampling: wrote %d figures to %s", len(paths), vdir)
    return paths
