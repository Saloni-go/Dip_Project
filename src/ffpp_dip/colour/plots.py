"""Colour-branch figures.

  channels_<method>_<target>_f<frame>.png  matched real/fake crop: every configured channel (raw)
                                           for real and fake, grouped luma | chroma
  residuals_<method>_<target>_f<frame>.png high-pass residuals of the same channels, real / fake /
                                           |R_fake| - |R_real|
  histograms_<raw|hp>.png                  pooled channel histograms per category (real vs methods)
  luma_vs_chroma.png                       median and max |d_z| per (group, map) for each method:
                                           where do the manipulations differ more - luminance or
                                           chrominance, raw values or residuals
  effect_dz_<map>_<stat>.png               heatmap methods x channels (luma channels | chroma channels)
  distributions_<map>_<stat>.png           per-channel box plots: Real vs each manipulation
  hist_distance_ratio.png                  median paired histogram distance / real-vs-real baseline
  mean_pairdiff_hp.png                     mean |R_fake| - |R_real| maps for map_channels
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..analysis.runner import branch_dir, load_accumulators, load_arrays, load_features
from ..config import resolve_path
from ..faces.preprocess import faces_dir
from ..faces.store import FaceCropStore
from ..stats.paired import paired_table
from ..viz.common import boxes, category_legend, category_values, clean_axes, effect_heatmap
from ..viz.style import (AXIS, CATEGORY_COLORS, DIVERGING, INK_2, LABELS, SHORT, apply_style, ordered_categories, save)
from .compare import feature_columns, run_compare
from .features import ColourSpec, colour_maps, feature_name
from .spaces import CHANNELS

log = logging.getLogger(__name__)


def _ordered_channels(spec: ColourSpec) -> list[str]:
    order = {"luma": 0, "chroma": 1, "rgb": 2}
    return sorted(spec.channels, key=lambda c: (order[CHANNELS[c].group], spec.channels.index(c)))


def _lim(arrs, q=99.5) -> float:
    v = float(np.percentile(np.abs(np.concatenate([np.ravel(a) for a in arrs])), q))
    return v or 1.0


def plot_channel_example(real, fake, spec: ColourSpec, title: str, out: Path) -> Path:
    apply_style()
    chans = _ordered_channels(spec)
    mr, mf = colour_maps(real[None], spec), colour_maps(fake[None], spec)
    fig, axes = plt.subplots(2, len(chans) + 1, figsize=(1.9 * (len(chans) + 1), 4.4), squeeze=False)
    for r, (img, mm, lab) in enumerate(((real, mr, "real"), (fake, mf, "fake"))):
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(f"{lab} RGB", fontsize=8)
        clean_axes(axes[r, 0])
        for j, ch in enumerate(chans, start=1):
            info = CHANNELS[ch]
            ax = axes[r, j]
            ax.imshow(mm[ch]["raw"][0], cmap="twilight" if info.circular else "gray", vmin=info.lo, vmax=info.hi)
            ax.set_title(f"{ch} ({info.group}, {info.space})" if r == 0 else ch, fontsize=7)
            clean_axes(ax)
    fig.suptitle(f"{title}\nchannels in OpenCV 8-bit units (see colour/spaces.py); hue shown with a cyclic colour map",
                 fontsize=9)
    fig.tight_layout()
    return save(fig, out)


def plot_residual_example(real, fake, spec: ColourSpec, title: str, out: Path) -> Path:
    apply_style()
    chans = _ordered_channels(spec)
    mr, mf = colour_maps(real[None], spec), colour_maps(fake[None], spec)
    fig, axes = plt.subplots(3, len(chans), figsize=(1.9 * len(chans), 6.2), squeeze=False)
    for j, ch in enumerate(chans):
        a, b = mr[ch]["hp"][0], mf[ch]["hp"][0]
        lim = _lim([a, b])
        d = np.abs(b) - np.abs(a)
        dl = _lim([d])
        for r, (img, lo, hi) in enumerate(((a, -lim, lim), (b, -lim, lim), (d, -dl, dl))):
            axes[r, j].imshow(img, cmap=DIVERGING, vmin=lo, vmax=hi)
            clean_axes(axes[r, j])
        axes[0, j].set_title(f"{ch} ({CHANNELS[ch].group})", fontsize=8)
    for r, lab in enumerate(("R real", "R fake", "|R fake| - |R real|")):
        axes[r, 0].set_ylabel(lab, fontsize=8, color=INK_2)
    fig.suptitle(f"{title}\nhigh-pass residual R = I * [[0,-1,0],[-1,4,-1],[0,-1,0]] (Talib et al. Eq. 2-3), "
                 "shared colour scale per channel", fontsize=9)
    fig.tight_layout()
    return save(fig, out)


def plot_pooled_histograms(cfg: dict, feats: pd.DataFrame, spec: ColourSpec, map_type: str, out: Path) -> Path | None:
    chans = [c for c in _ordered_channels(spec) if map_type in spec.maps(c)]
    if not chans:
        return None
    apply_style()
    cat_of = dict(zip(feats["sample_id"], np.where(feats["role"] == "original", "original", feats["method"])))
    cats = ["original"] + ordered_categories(set(cat_of.values()) - {"original"})
    ncol = min(4, len(chans))
    nrow = int(np.ceil(len(chans) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.6 * nrow), squeeze=False)
    for ax, ch in zip(axes.ravel(), chans):
        try:
            ids, arr = load_arrays(cfg, "colour", f"hist_{ch}_{map_type}")
        except KeyError:
            ax.axis("off")
            continue
        edges = spec.edges(ch, map_type)
        centers = (edges[:-1] + edges[1:]) / 2
        labels = np.array([cat_of.get(str(s)) for s in ids])
        for c in cats:
            h = arr[labels == c].sum(axis=0).astype(float)
            if h.sum():
                ax.plot(centers, h / h.sum(), color=CATEGORY_COLORS[c], linewidth=1.4)
        ax.set_title(f"{ch} ({CHANNELS[ch].group})", fontsize=9)
        if map_type != "raw":
            ax.set_yscale("log")
    for ax in axes.ravel()[len(chans):]:
        ax.axis("off")
    category_legend(fig, cats, y=1.04)
    fig.suptitle(f"Pooled {'channel' if map_type == 'raw' else 'high-pass residual'} histograms per category", y=1.09)
    fig.tight_layout()
    return save(fig, out)


def plot_luma_vs_chroma(summary: pd.DataFrame, out: Path) -> Path:
    apply_style()
    methods = ordered_categories(summary["method"].unique())
    combos = [(g, m) for g in ("luma", "chroma", "rgb", "cross") for m in ("raw", "hp", "hpc")
              if ((summary["group"] == g) & (summary["map"] == m)).any()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=False)
    w = 0.8 / max(1, len(methods))
    for ax, col, lab in ((axes[0], "median_abs_d_z", "median |d_z| over features"),
                         (axes[1], "max_abs_d_z", "max |d_z| over features")):
        for k, meth in enumerate(methods):
            vals = []
            for g, m in combos:
                s = summary[(summary["group"] == g) & (summary["map"] == m) & (summary["method"] == meth)]
                vals.append(float(s[col].iloc[0]) if len(s) else np.nan)
            ax.bar(np.arange(len(combos)) + (k - (len(methods) - 1) / 2) * w, vals, w * 0.9,
                   color=CATEGORY_COLORS[meth], label=LABELS[meth])
        ax.set_xticks(range(len(combos)))
        ax.set_xticklabels([f"{g}\n{m}" for g, m in combos])
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    category_legend(fig, methods, y=1.06)
    fig.suptitle("Luminance vs chrominance: size of real-vs-fake differences (paired d_z), raw channels vs residuals",
                 y=1.13)
    fig.tight_layout()
    return save(fig, out)


def plot_effect_heatmap(comp: pd.DataFrame, spec: ColourSpec, map_type: str, stat: str, alpha: float, out: Path) -> Path | None:
    chans = [c for c in _ordered_channels(spec) if map_type in spec.maps(c)]
    methods = ordered_categories(comp["method"].unique())
    idx = comp.set_index(["method", "feature"])
    mat = np.full((len(methods), len(chans)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for i, m in enumerate(methods):
        for j, ch in enumerate(chans):
            key = (m, feature_name(ch, map_type, stat))
            if key in idx.index:
                mat[i, j] = idx.loc[key, "d_z"]
                sig[i, j] = bool(idx.loc[key, "q_wilcoxon"] < alpha)
    if not np.isfinite(mat).any():
        return None
    return effect_heatmap(mat, [LABELS[m] for m in methods], [f"{c}\n{CHANNELS[c].group}" for c in chans], sig,
                          f"Paired effect size of {map_type} '{stat}' per channel (* BH q < {alpha} within group)",
                          "d_z (fake - real)", out)


def plot_distributions(paired: pd.DataFrame, spec: ColourSpec, map_type: str, stat: str, out: Path) -> Path:
    apply_style()
    chans = [c for c in _ordered_channels(spec) if f"{feature_name(c, map_type, stat)}__real" in paired.columns]
    cats = ["original"] + ordered_categories(paired["method"].unique())
    ncol = min(4, len(chans))
    nrow = int(np.ceil(len(chans) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.9 * nrow), squeeze=False)
    for ax, ch in zip(axes.ravel(), chans):
        data = category_values(paired, feature_name(ch, map_type, stat), cats)
        boxes(ax, data, range(1, len(cats) + 1), [CATEGORY_COLORS[c] for c in cats], 0.6)
        ax.set_xticks(range(1, len(cats) + 1))
        ax.set_xticklabels([SHORT[c] for c in cats])
        ax.set_title(f"{ch} ({CHANNELS[ch].group})", fontsize=9)
        ax.grid(axis="x", visible=False)
    for ax in axes.ravel()[len(chans):]:
        ax.axis("off")
    category_legend(fig, cats, y=1.04)
    fig.suptitle(f"{map_type} '{stat}' per channel: real vs manipulated (matched frames)", y=1.09)
    fig.tight_layout()
    return save(fig, out)


def plot_hist_distance_ratio(pair_d: pd.DataFrame, distance: str, out: Path) -> Path | None:
    d = pair_d[pair_d["distance"] == distance]
    if d.empty:
        return None
    apply_style()
    methods = ordered_categories(d["method"].unique())
    combos = d[["group", "channel", "map"]].drop_duplicates().sort_values(["map", "group", "channel"])
    mat = np.full((len(methods), len(combos)), np.nan)
    for i, m in enumerate(methods):
        for j, (g, ch, mp) in enumerate(combos.itertuples(index=False)):
            s = d[(d["method"] == m) & (d["channel"] == ch) & (d["map"] == mp)]
            if len(s):
                mat[i, j] = np.log2(s["ratio_to_baseline"].iloc[0])
    return effect_heatmap(mat, [LABELS[m] for m in methods], [f"{ch}\n{mp}" for _, ch, mp in combos.itertuples(index=False)],
                          None, f"log2( median {distance} distance real-vs-fake / real-vs-real baseline )",
                          "log2 ratio (0 = like two real frames)", out, cell_fmt="{:+.1f}")


def plot_mean_pairdiff(acc: dict, out: Path) -> Path | None:
    keys = [k for k in acc if k.startswith("hppairdiff_sum__")]
    if not keys:
        return None
    apply_style()
    methods = ordered_categories({k.split("__")[1] for k in keys})
    chans = sorted({k.split("__")[2] for k in keys}, key=lambda c: (CHANNELS[c].group != "luma", c))
    fig, axes = plt.subplots(len(methods), len(chans), figsize=(2.8 * len(chans) + 1, 2.8 * len(methods)), squeeze=False)
    for j, ch in enumerate(chans):
        mats = [acc[f"hppairdiff_sum__{m}__{ch}"] / acc[f"pairdiff_n__{m}"] for m in methods]
        lim = _lim(mats)
        for i, (m, mat) in enumerate(zip(methods, mats)):
            axes[i, j].imshow(mat, cmap=DIVERGING, vmin=-lim, vmax=lim)
            clean_axes(axes[i, j])
            if i == 0:
                axes[i, j].set_title(f"{ch} ({CHANNELS[ch].group})", fontsize=9)
            if j == 0:
                axes[i, j].set_ylabel(LABELS[m], fontsize=9, color=INK_2)
    fig.suptitle("Mean paired |R_fake| - |R_real| of the high-pass residual (blue weaker in fake, red stronger)", fontsize=10)
    fig.tight_layout()
    return save(fig, out)


def run_plots(cfg: dict) -> list[Path]:
    cs = cfg["colour"]
    ps = cs["plots"]
    spec = ColourSpec.from_settings(cs)
    vdir = resolve_path(ps["dir"])
    cdir = branch_dir(cfg, "colour") / "comparison"
    if not (cdir / "comparison_frame.csv").is_file():
        run_compare(cfg)
    comp = pd.read_csv(cdir / "comparison_frame.csv")
    summary = pd.read_csv(cdir / "group_summary.csv")
    pair_d = pd.read_csv(cdir / "pair_hist_distances.csv")
    feats = load_features(cfg, "colour")
    paired = paired_table(feats, feature_columns(feats), "frame")
    alpha = float(cs["compare"]["fdr_alpha"])
    paths: list[Path] = []
    store = FaceCropStore(faces_dir(cfg))
    pairs = store.pairs()
    for m in ordered_categories(pairs["method"].unique()):
        pm = pairs[pairs["method"] == m]
        for r in pm.sample(n=min(int(ps["n_examples"]), len(pm)), random_state=int(ps["seed"])).itertuples():
            real, fake = store.crop(r.shard_real, r.shard_row_real), store.crop(r.shard_fake, r.shard_row_fake)
            tag = f"{m}_{r.target_id}_f{int(r.frame_index):05d}"
            title = f"{LABELS[m]} vs real - target {r.target_id}, frame {int(r.frame_index)}"
            paths.append(plot_channel_example(real, fake, spec, title, vdir / f"channels_{tag}.png"))
            paths.append(plot_residual_example(real, fake, spec, title, vdir / f"residuals_{tag}.png"))
    for mp in ("raw", "hp"):
        p = plot_pooled_histograms(cfg, feats, spec, mp, vdir / f"histograms_{mp}.png")
        if p:
            paths.append(p)
    paths.append(plot_luma_vs_chroma(summary, vdir / "luma_vs_chroma.png"))
    for mp, st in ps["heatmaps"]:
        p = plot_effect_heatmap(comp, spec, mp, st, alpha, vdir / f"effect_dz_{mp}_{st}.png")
        if p:
            paths.append(p)
    for mp, st in ps["distributions"]:
        paths.append(plot_distributions(paired, spec, mp, st, vdir / f"distributions_{mp}_{st}.png"))
    p = plot_hist_distance_ratio(pair_d, ps["hist_distance"], vdir / "hist_distance_ratio.png")
    if p:
        paths.append(p)
    p = plot_mean_pairdiff(load_accumulators(cfg, "colour"), vdir / "mean_pairdiff_hp.png")
    if p:
        paths.append(p)
    log.info("colour: wrote %d figures to %s", len(paths), vdir)
    return paths
