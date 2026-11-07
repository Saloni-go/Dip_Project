"""Spatial-branch figures (a fixed, small set of PNGs).

  pyramid_<method>_<target>_f<frame>.png    Gaussian levels and Laplacian residuals, real vs fake,
                                            and |L_fake| - |L_real| per scale (first channel)
  gradients_<method>_<target>_f<frame>.png  Sobel gradient magnitude per scale, real / fake /
                                            difference, plus orientation histograms at scale 0
  distributions_<map>_<stat>.png            per-scale box plots: Real vs each manipulation
  scale_profile.png                         d_z per scale and method for selected (map, stat)
  energy_ratio_profile.png                  median paired log2(E_fake / E_real) per scale (IQR band)
  effect_dz_<stat>.png                      heatmap methods x (map, scale)
  top_features_dz.png                       strongest |d_z| features per method
  mean_pairdiff_<map>.png                   mean |map_fake| - |map_real| per scale (aligned crops)
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..analysis.runner import branch_dir, load_accumulators, load_features
from ..config import resolve_path
from ..faces.preprocess import faces_dir
from ..faces.store import FaceCropStore
from ..stats.paired import paired_table
from ..viz.common import boxes, category_legend, category_values, clean_axes, effect_heatmap, top_features_bars
from ..viz.style import (AXIS, CATEGORY_COLORS, DIVERGING, INK, INK_2, LABELS, SEQUENTIAL, SHORT, apply_style,
                         ordered_categories, save)
from .compare import PROFILE_MAPS, feature_columns, run_compare
from .features import SpatialSpec, crop_maps, feature_name
from .gradients import orientation_statistics

log = logging.getLogger(__name__)
MAP_LABELS = {"gauss": "Gaussian level", "lpyr": "Laplacian residual", "gradmag": "gradient magnitude",
              "lapresp": "Laplacian response"}


def _lim(arrays, q: float = 99.5) -> float:
    v = float(np.percentile(np.abs(np.concatenate([np.ravel(a) for a in arrays])), q))
    return v if v > 0 else 1.0


def plot_pyramid_example(real: np.ndarray, fake: np.ndarray, spec: SpatialSpec, title: str, out: Path) -> Path:
    apply_style()
    ch = spec.channels[0]
    mr, mf = crop_maps(real, ch, spec), crop_maps(fake, ch, spec)
    n = spec.n_levels
    rows = [("G real", "gauss", mr), ("G fake", "gauss", mf), ("L real", "lpyr", mr), ("L fake", "lpyr", mf),
            ("|L fake| - |L real|", "diff", None)]
    fig, axes = plt.subplots(len(rows), n + 1, figsize=(2.3 * (n + 1), 2.3 * len(rows)), squeeze=False)
    for r, (label, kind, maps) in enumerate(rows):
        for k in range(n + 1):
            ax = axes[r, k]
            clean_axes(ax)
            if kind == "gauss":
                ax.imshow(maps["gauss"][k], cmap="gray", vmin=0, vmax=255)
            elif k == n:
                ax.axis("off")
                continue
            elif kind == "lpyr":
                lim = _lim([mr["lpyr"][k], mf["lpyr"][k]])
                ax.imshow(maps["lpyr"][k], cmap=DIVERGING, vmin=-lim, vmax=lim)
            else:
                d = np.abs(mf["lpyr"][k]) - np.abs(mr["lpyr"][k])
                lim = _lim([d])
                ax.imshow(d, cmap=DIVERGING, vmin=-lim, vmax=lim)
            if r == 0:
                ax.set_title(f"k={k} ({mr['gauss'][k].shape[1]}px)", fontsize=8)
            if k == 0:
                ax.set_ylabel(label, fontsize=9, color=INK_2)
    fig.suptitle(f"{title}\nchannel {ch}; residuals: signed, shared scale per level; "
                 "difference: blue = less detail in fake, red = more", fontsize=10)
    fig.tight_layout()
    return save(fig, out)


def plot_gradient_example(real: np.ndarray, fake: np.ndarray, spec: SpatialSpec, method: str, title: str,
                          out: Path) -> Path:
    apply_style()
    ch = spec.channels[0]
    mr, mf = crop_maps(real, ch, spec), crop_maps(fake, ch, spec)
    n = spec.n_levels
    fig, axes = plt.subplots(3, n + 1, figsize=(2.4 * (n + 1), 7.4), squeeze=False)
    for k in range(n):
        vmax = float(np.percentile(np.concatenate([mr["gradmag"][k].ravel(), mf["gradmag"][k].ravel()]), 99.5)) or 1.0
        d = mf["gradmag"][k] - mr["gradmag"][k]
        lim = _lim([d])
        for r, (img, cmap, lo, hi) in enumerate([(mr["gradmag"][k], SEQUENTIAL, 0, vmax),
                                                  (mf["gradmag"][k], SEQUENTIAL, 0, vmax),
                                                  (d, DIVERGING, -lim, lim)]):
            ax = axes[r, k]
            ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
            clean_axes(ax)
            if r == 0:
                ax.set_title(f"k={k}", fontsize=8)
            if k == 0:
                ax.set_ylabel(["|grad| real", "|grad| fake", "fake - real"][r], fontsize=9, color=INK_2)
    ax = axes[0, n]
    o_r = orientation_statistics(mr["gx"][0][None], mr["gy"][0][None], spec.ori_bins, spec.ori_min_mag)
    o_f = orientation_statistics(mf["gx"][0][None], mf["gy"][0][None], spec.ori_bins, spec.ori_min_mag)
    centers = (np.arange(spec.ori_bins) + 0.5) * 180.0 / spec.ori_bins
    width = 180.0 / spec.ori_bins * 0.4
    ax.bar(centers - width / 2, [o_r[f"ori_h{i}"][0] for i in range(spec.ori_bins)], width,
           color=CATEGORY_COLORS["original"], label="Real")
    ax.bar(centers + width / 2, [o_f[f"ori_h{i}"][0] for i in range(spec.ori_bins)], width,
           color=CATEGORY_COLORS[method], label=LABELS[method])
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_title("orientation share, k=0", fontsize=8)
    ax.set_xlabel("gradient direction (deg)")
    ax.legend(fontsize=7)
    axes[1, n].axis("off")
    axes[2, n].axis("off")
    fig.suptitle(f"{title}\nchannel {ch}; Sobel |grad| per Gaussian level (shared scale real/fake)", fontsize=10)
    fig.tight_layout()
    return save(fig, out)


def plot_feature_distributions(paired: pd.DataFrame, channel: str, map_type: str, stat: str, n_levels: int,
                               out: Path) -> Path:
    apply_style()
    cats = ["original"] + ordered_categories(paired["method"].unique())
    levels = [k for k in range(n_levels + (1 if map_type == "gauss" else 0))
              if f"{feature_name(channel, map_type, k, stat)}__real" in paired.columns]
    fig, axes = plt.subplots(1, len(levels), figsize=(3.3 * len(levels), 3.3), squeeze=False)
    for ax, k in zip(axes[0], levels):
        data = category_values(paired, feature_name(channel, map_type, k, stat), cats)
        boxes(ax, data, range(1, len(cats) + 1), [CATEGORY_COLORS[c] for c in cats], 0.6)
        ax.set_xticks(range(1, len(cats) + 1))
        ax.set_xticklabels([SHORT[c] for c in cats])
        ax.set_title(f"scale k={k}", fontsize=9)
        ax.grid(axis="x", visible=False)
    category_legend(fig, cats, y=1.1)
    fig.suptitle(f"{MAP_LABELS[map_type]} '{stat}' (channel {channel}) per scale: real vs manipulated", y=1.18)
    fig.tight_layout()
    return save(fig, out)


def plot_scale_profile(comp: pd.DataFrame, items, channel: str, out: Path) -> Path:
    """d_z versus scale, one line per method, one panel per (map, stat)."""
    apply_style()
    methods = ordered_categories(comp["method"].unique())
    ncol = min(3, len(items))
    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.3 * nrow), squeeze=False)
    for ax, (m, stat) in zip(axes.ravel(), items):
        sub = comp[(comp["map"] == m) & (comp["stat"] == stat) & (comp["channel"] == channel)]
        for meth in methods:
            s = sub[sub["method"] == meth].sort_values("level")
            if s.empty:
                continue
            ax.plot(s["level"], s["d_z"], color=CATEGORY_COLORS[meth], marker="o", markersize=5, label=LABELS[meth])
            ax.annotate(SHORT[meth], (s["level"].iloc[-1], s["d_z"].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=7, color=INK_2, va="center")
        ax.axhline(0, color=AXIS, linewidth=1, zorder=0)
        ax.set_xlabel("scale k (0 = finest)")
        ax.set_ylabel("d_z (fake - real)")
        ax.set_title(f"{MAP_LABELS[m]}: {stat}", fontsize=9)
        ax.set_xticks(sorted(sub["level"].unique()))
    for ax in axes.ravel()[len(items):]:
        ax.axis("off")
    category_legend(fig, methods, y=1.03)
    fig.suptitle(f"Paired effect size across scales (channel {channel})", y=1.08)
    fig.tight_layout()
    return save(fig, out)


def plot_energy_ratio_profile(profile: pd.DataFrame, channel: str, out: Path) -> Path:
    apply_style()
    methods = ordered_categories(profile["method"].unique())
    maps = [m for m in PROFILE_MAPS if m in set(profile["map"])]
    fig, axes = plt.subplots(1, len(maps), figsize=(4.8 * len(maps), 3.6), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], maps):
        sub = profile[(profile["map"] == m) & (profile["channel"] == channel)]
        for meth in methods:
            s = sub[sub["method"] == meth].sort_values("level")
            if s.empty:
                continue
            col = CATEGORY_COLORS[meth]
            ax.fill_between(s["level"], s["q25"], s["q75"], color=col, alpha=0.15, linewidth=0)
            ax.plot(s["level"], s["median_log2_energy_ratio"], color=col, marker="o", markersize=5, label=LABELS[meth])
        ax.axhline(0, color=AXIS, linewidth=1, zorder=0)
        ax.set_title(MAP_LABELS[m])
        ax.set_xlabel("scale k (0 = finest)")
        ax.set_xticks(sorted(sub["level"].unique()))
    axes[0, 0].set_ylabel("median log2(E_fake / E_real), IQR band")
    category_legend(fig, methods, y=1.05)
    fig.tight_layout()
    return save(fig, out)


def plot_effect_heatmap(comp: pd.DataFrame, stat: str, channel: str, n_levels: int, out: Path, alpha: float) -> Path:
    methods = ordered_categories(comp["method"].unique())
    cols = [(m, k) for m in PROFILE_MAPS for k in range(n_levels)]
    idx = comp.set_index(["method", "feature"])
    mat = np.full((len(methods), len(cols)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for i, meth in enumerate(methods):
        for j, (m, k) in enumerate(cols):
            key = (meth, feature_name(channel, m, k, stat))
            if key in idx.index:
                mat[i, j] = idx.loc[key, "d_z"]
                sig[i, j] = bool(idx.loc[key, "q_wilcoxon"] < alpha)
    return effect_heatmap(mat, [LABELS[m] for m in methods], [f"{m}\nk={k}" for m, k in cols], sig,
                          f"Paired effect size of '{stat}' per map and scale (channel {channel}; * BH q < {alpha})",
                          "d_z (fake - real)", out)


def plot_mean_pairdiff(acc: dict, map_type: str, n_levels: int, out: Path) -> Path | None:
    methods = ordered_categories({k.split("__")[1] for k in acc if k.startswith(f"{map_type}pairdiff_sum__")})
    if not methods:
        return None
    apply_style()
    fig, axes = plt.subplots(len(methods), n_levels, figsize=(2.6 * n_levels + 1, 2.6 * len(methods)), squeeze=False)
    for k in range(n_levels):
        mats = [acc[f"{map_type}pairdiff_sum__{m}__{k}"] / acc[f"pairdiff_n__{m}"] for m in methods]
        lim = _lim(mats)
        for i, (m, mat) in enumerate(zip(methods, mats)):
            ax = axes[i, k]
            ax.imshow(mat, cmap=DIVERGING, vmin=-lim, vmax=lim)
            clean_axes(ax)
            if i == 0:
                ax.set_title(f"k={k}", fontsize=9)
            if k == 0:
                ax.set_ylabel(f"{LABELS[m]}\n(n={int(acc[f'pairdiff_n__{m}'])})", fontsize=9, color=INK_2)
    fig.suptitle(f"Mean paired |{map_type}_fake| - |{map_type}_real| per scale "
                 "(blue = weaker in fake, red = stronger; colour scale per column)", fontsize=10, color=INK)
    fig.tight_layout()
    return save(fig, out)


def run_plots(cfg: dict) -> list[Path]:
    sp = cfg["spatial"]
    ps = sp["plots"]
    spec = SpatialSpec.from_settings(sp)
    ch = spec.channels[0]
    vdir = resolve_path(ps["dir"])
    comp_dir = branch_dir(cfg, "spatial") / "comparison"
    if not (comp_dir / "comparison_frame.csv").is_file():
        run_compare(cfg)
    comp = pd.read_csv(comp_dir / "comparison_frame.csv")
    profile = pd.read_csv(comp_dir / "scale_profile.csv")
    feats = load_features(cfg, "spatial")
    paired = paired_table(feats, feature_columns(feats), "frame")
    paths: list[Path] = []

    store = FaceCropStore(faces_dir(cfg))
    pairs = store.pairs()
    for m in ordered_categories(pairs["method"].unique()):
        pm = pairs[pairs["method"] == m]
        for r in pm.sample(n=min(int(ps["n_examples"]), len(pm)), random_state=int(ps["seed"])).itertuples():
            real = store.crop(r.shard_real, r.shard_row_real)
            fake = store.crop(r.shard_fake, r.shard_row_fake)
            tag = f"{m}_{r.target_id}_f{int(r.frame_index):05d}"
            title = f"{LABELS[m]} vs real - target {r.target_id}, frame {int(r.frame_index)}"
            paths.append(plot_pyramid_example(real, fake, spec, title, vdir / f"pyramid_{tag}.png"))
            paths.append(plot_gradient_example(real, fake, spec, m, title, vdir / f"gradients_{tag}.png"))

    for m, stat in ps["distribution_features"]:
        paths.append(plot_feature_distributions(paired, ch, m, stat, spec.n_levels, vdir / f"distributions_{m}_{stat}.png"))
    paths.append(plot_scale_profile(comp, [tuple(x) for x in ps["profile_features"]], ch, vdir / "scale_profile.png"))
    paths.append(plot_energy_ratio_profile(profile, ch, vdir / "energy_ratio_profile.png"))
    for stat in ps["heatmap_stats"]:
        paths.append(plot_effect_heatmap(comp, stat, ch, spec.n_levels, vdir / f"effect_dz_{stat}.png",
                                         float(sp["compare"]["fdr_alpha"])))
    paths.append(top_features_bars(comp, int(sp["compare"]["top_k"]), vdir / "top_features_dz.png",
                                   f"Top {int(sp['compare']['top_k'])} spatial features by |paired effect size|", "sp_"))
    acc = load_accumulators(cfg, "spatial")
    for m in ("lpyr", "gradmag"):
        p = plot_mean_pairdiff(acc, m, spec.n_levels, vdir / f"mean_pairdiff_{m}.png")
        if p:
            paths.append(p)
    log.info("spatial: wrote %d figures to %s", len(paths), vdir)
    return paths
