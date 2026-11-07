"""Wavelet-branch figures (a fixed, small set of PNGs - never one per frame).

  subbands_<method>_<target>_f<frame>.png  example decomposition of one matched real/fake pair:
                                           crops, |fake-real|, then per channel LL and the three
                                           detail bands (real, fake, |fake|-|real|)
  distributions_<stat>.png                 per-feature box plots: Real vs each manipulation
  energy_comparison.png                    share of detail energy per band (mean +/- 95% CI) and
                                           paired log2(E_fake / E_real) per band and method
  effect_dz_<stat>.png                     heatmap of paired effect size d_z, methods x (channel, band)
  top_features_dz.png                      strongest |d_z| features per method
  mean_pairdiff_maps.png                   mean |c_fake| - |c_real| maps (spatial location of change)
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from ..analysis.runner import branch_dir, load_accumulators, load_features
from ..config import resolve_path
from ..faces.preprocess import faces_dir
from ..faces.store import FaceCropStore
from ..stats.paired import paired_table
from ..viz.style import (AXIS, CATEGORY_COLORS, DIVERGING, INK, INK_2, LABELS, MUTED, SEQUENTIAL, SHORT, SURFACE,
                         apply_style, ordered_categories, save)
from .compare import EPS, feature_columns, run_compare
from .features import feature_name
from .transform import BANDS, CHANNELS, DETAIL_BANDS, dwt_rgb

log = logging.getLogger(__name__)


def _clean_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _legend(fig, cats, **kw) -> None:
    handles = [Patch(facecolor=CATEGORY_COLORS[c], edgecolor="none", label=LABELS[c]) for c in cats]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.02), **kw)


def plot_subband_example(crop_real: np.ndarray, crop_fake: np.ndarray, title: str, out: Path,
                         wavelet: str = "haar", mode: str = "periodization") -> Path:
    apply_style()
    cr, cf = dwt_rgb(crop_real, wavelet, mode), dwt_rgb(crop_fake, wavelet, mode)
    fig = plt.figure(figsize=(17, 8.6))
    gs = GridSpec(4, 10, figure=fig, height_ratios=[1.2, 1, 1, 1], hspace=0.3, wspace=0.06)
    head = [(crop_real, "real crop", None), (crop_fake, "manipulated crop", None),
            (np.abs(crop_fake.astype(np.int16) - crop_real.astype(np.int16)).sum(axis=-1), "|fake - real| (sum over RGB)",
             SEQUENTIAL)]
    for k, (img, t, cmap) in enumerate(head):
        ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2])
        ax.imshow(img, cmap=cmap)
        ax.set_title(t, fontsize=9)
        _clean_axes(ax)
    titles = ["LL real"] + [f"{b} real" for b in DETAIL_BANDS] + [f"{b} fake" for b in DETAIL_BANDS] + \
             [f"{b} |fake|-|real|" for b in DETAIL_BANDS]
    d_idx = [BANDS.index(b) for b in DETAIL_BANDS]
    for ci, ch in enumerate(CHANNELS):
        det_r = [np.log1p(np.abs(cr[ci, b])) for b in d_idx]
        det_f = [np.log1p(np.abs(cf[ci, b])) for b in d_idx]
        diffs = [np.abs(cf[ci, b]) - np.abs(cr[ci, b]) for b in d_idx]
        vmax = float(np.percentile(np.concatenate([a.ravel() for a in det_r + det_f]), 99.5)) or 1.0
        lim = float(np.percentile(np.abs(np.concatenate([a.ravel() for a in diffs])), 99.5)) or 1.0
        panels = [(cr[ci, 0], "gray", None, None)] + [(a, SEQUENTIAL, 0, vmax) for a in det_r + det_f] + \
                 [(a, DIVERGING, -lim, lim) for a in diffs]
        for j, (img, cmap, lo, hi) in enumerate(panels):
            ax = fig.add_subplot(gs[ci + 1, j])
            ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
            _clean_axes(ax)
            if ci == 0:
                ax.set_title(titles[j], fontsize=8)
            if j == 0:
                ax.set_ylabel(ch, rotation=0, labelpad=14, fontsize=11, color=INK_2)
    fig.suptitle(f"{title}\ndetail bands: log(1+|c|), shared scale per channel; "
                 "difference: blue = weaker in fake, red = stronger in fake", fontsize=10, color=INK)
    return save(fig, out)


def _category_values(paired: pd.DataFrame, feature: str, cats: list[str]) -> list[np.ndarray]:
    real = paired.drop_duplicates("match_key")[f"{feature}__real"].dropna().to_numpy()
    return [real] + [paired.loc[paired["method"] == m, f"{feature}__fake"].dropna().to_numpy() for m in cats[1:]]


def _boxes(ax, data, positions, colors, width) -> None:
    bp = ax.boxplot(data, positions=positions, widths=width, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "linewidth": 1.4}, whiskerprops={"color": MUTED, "linewidth": 1},
                    capprops={"color": MUTED, "linewidth": 1}, boxprops={"linewidth": 0})
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_edgecolor(SURFACE)


def plot_feature_distributions(paired: pd.DataFrame, features: list[str], out: Path, title: str) -> Path:
    apply_style()
    cats = ["original"] + ordered_categories(paired["method"].unique())
    n = len(features)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow), squeeze=False)
    for ax, feat in zip(axes.ravel(), features):
        data = _category_values(paired, feat, cats)
        _boxes(ax, data, range(1, len(cats) + 1), [CATEGORY_COLORS[c] for c in cats], 0.6)
        ax.set_xticks(range(1, len(cats) + 1))
        ax.set_xticklabels([SHORT[c] for c in cats])
        ax.set_title(feat.removeprefix("wav_").replace("_", " "), fontsize=9)
        ax.grid(axis="x", visible=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    _legend(fig, cats)
    fig.suptitle(title, y=1.07, fontsize=11)
    fig.tight_layout()
    return save(fig, out)


def plot_energy_comparison(paired: pd.DataFrame, out: Path) -> Path:
    apply_style()
    methods = ordered_categories(paired["method"].unique())
    cats = ["original"] + methods
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.8), sharey="row", squeeze=False)
    w_bar = 0.8 / len(cats)
    w_box = 0.8 / max(1, len(methods))
    for ci, ch in enumerate(CHANNELS):
        ax = axes[0, ci]
        for k, cat in enumerate(cats):
            means, errs = [], []
            for b in DETAIL_BANDS:
                feat = feature_name(ch, b, "energy_rel_detail")
                v = _category_values(paired, feat, cats)[k]
                means.append(v.mean() if len(v) else np.nan)
                errs.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
            x = np.arange(len(DETAIL_BANDS)) + (k - (len(cats) - 1) / 2) * w_bar
            ax.bar(x, means, w_bar * 0.9, yerr=errs, color=CATEGORY_COLORS[cat], label=LABELS[cat],
                   error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 2})
        ax.set_xticks(range(len(DETAIL_BANDS)))
        ax.set_xticklabels(DETAIL_BANDS)
        ax.set_title(f"{ch}: share of detail energy (mean, 95% CI)")
        ax.grid(axis="x", visible=False)

        ax2 = axes[1, ci]
        data, pos, cols = [], [], []
        for bi, b in enumerate(DETAIL_BANDS):
            feat = feature_name(ch, b, "energy")
            for k, m in enumerate(methods):
                g = paired[paired["method"] == m]
                r = np.log2((g[f"{feat}__fake"] + EPS) / (g[f"{feat}__real"] + EPS)).dropna().to_numpy()
                data.append(r)
                pos.append(bi + (k - (len(methods) - 1) / 2) * w_box)
                cols.append(CATEGORY_COLORS[m])
        _boxes(ax2, data, pos, cols, w_box * 0.85)
        ax2.axhline(0, color=AXIS, linewidth=1, zorder=0)
        ax2.set_xticks(range(len(DETAIL_BANDS)))
        ax2.set_xticklabels(DETAIL_BANDS)
        ax2.set_title(f"{ch}: paired log2(E_fake / E_real)")
        ax2.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("fraction of LH+HL+HH energy")
    axes[1, 0].set_ylabel("log2 energy ratio (0 = unchanged)")
    _legend(fig, cats)
    fig.tight_layout()
    return save(fig, out)


def plot_effect_heatmap(comp: pd.DataFrame, stat: str, out: Path, value: str = "d_z", alpha: float = 0.05) -> Path:
    apply_style()
    sub = comp[comp["stat"] == stat]
    methods = ordered_categories(sub["method"].unique())
    cols = [(ch, b) for ch in CHANNELS for b in BANDS]
    mat = np.full((len(methods), len(cols)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    idx = sub.set_index(["method", "channel", "band"])
    for i, m in enumerate(methods):
        for j, (ch, b) in enumerate(cols):
            if (m, ch, b) in idx.index:
                row = idx.loc[(m, ch, b)]
                mat[i, j] = row[value]
                sig[i, j] = bool(row.get("q_wilcoxon", 1.0) < alpha)
    lim = float(np.nanmax(np.abs(mat))) if np.isfinite(mat).any() else 1.0
    fig, ax = plt.subplots(figsize=(12, 0.7 * len(methods) + 2.0))
    im = ax.imshow(mat, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{ch}\n{b}" for ch, b in cols])
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([LABELS[m] for m in methods])
    ax.grid(False)
    for i in range(len(methods)):
        for j in range(len(cols)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:+.2f}{'*' if sig[i, j] else ''}", ha="center", va="center", fontsize=7,
                        color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label(f"{value} (fake - real)")
    cb.outline.set_visible(False)
    ax.set_title(f"Paired effect size of wavelet '{stat}' per channel and sub-band  (* BH q < {alpha})")
    return save(fig, out)


def plot_top_features(comp: pd.DataFrame, k: int, out: Path) -> Path:
    apply_style()
    methods = ordered_categories(comp["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(4.4 * len(methods), 0.32 * k + 1.6), squeeze=False)
    lim = float(comp.groupby("method").head(k)["d_z"].abs().max()) if len(comp) else 1.0
    for ax, m in zip(axes[0], methods):
        top = comp[comp["method"] == m].sort_values("abs_d_z", ascending=False).head(k)[::-1]
        ax.barh(range(len(top)), top["d_z"], color=CATEGORY_COLORS[m], height=0.7)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([f.removeprefix("wav_") for f in top["feature"]], fontsize=7)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_xlim(-lim * 1.05, lim * 1.05)
        ax.set_title(LABELS[m])
        ax.set_xlabel("d_z (fake - real)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Top {k} wavelet features by |paired effect size|", fontsize=11)
    fig.tight_layout()
    return save(fig, out)


def plot_mean_maps(acc: dict, out: Path) -> Path | None:
    methods = ordered_categories(k.split("__", 1)[1] for k in acc if k.startswith("pairdiff_sum__"))
    if not methods:
        return None
    apply_style()
    maps = {m: (acc[f"pairdiff_sum__{m}"] / acc[f"pairdiff_n__{m}"]).mean(axis=0) for m in methods}  # avg over RGB
    d_idx = [BANDS.index(b) for b in DETAIL_BANDS]
    lim = float(np.percentile(np.abs(np.stack([maps[m][d_idx] for m in methods])), 99.5)) or 1.0
    fig, axes = plt.subplots(len(methods), len(DETAIL_BANDS), figsize=(3.0 * len(DETAIL_BANDS) + 1, 3.0 * len(methods)),
                             squeeze=False)
    im = None
    for i, m in enumerate(methods):
        for j, b in enumerate(DETAIL_BANDS):
            ax = axes[i, j]
            im = ax.imshow(maps[m][BANDS.index(b)], cmap=DIVERGING, vmin=-lim, vmax=lim)
            _clean_axes(ax)
            if i == 0:
                ax.set_title(b)
            if j == 0:
                ax.set_ylabel(f"{LABELS[m]}\n(n={int(acc[f'pairdiff_n__{m}'])})", fontsize=9, color=INK_2)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("mean |c_fake| - |c_real| (RGB average)")
    cb.outline.set_visible(False)
    fig.suptitle("Where detail energy changes: mean paired difference of |coefficients| (aligned crops)", fontsize=11)
    return save(fig, out)


def run_plots(cfg: dict) -> list[Path]:
    w = cfg["wavelet"]
    ps = w["plots"]
    vdir = resolve_path(ps["dir"])
    comp_dir = branch_dir(cfg, "wavelet") / "comparison"
    if not (comp_dir / "comparison_frame.csv").is_file():
        run_compare(cfg)
    comp = pd.read_csv(comp_dir / "comparison_frame.csv")
    feats = load_features(cfg, "wavelet")
    paired = paired_table(feats, feature_columns(feats), "frame")
    paths: list[Path] = []

    store = FaceCropStore(faces_dir(cfg))
    pairs = store.pairs()
    for m in ordered_categories(pairs["method"].unique()):
        pm = pairs[pairs["method"] == m]
        for r in pm.sample(n=min(int(ps["n_examples"]), len(pm)), random_state=int(ps["seed"])).itertuples():
            real = store.crop(r.shard_real, r.shard_row_real)
            fake = store.crop(r.shard_fake, r.shard_row_fake)
            paths.append(plot_subband_example(
                real, fake, f"{LABELS[m]} vs real - target {r.target_id}, frame {int(r.frame_index)}",
                vdir / f"subbands_{m}_{r.target_id}_f{int(r.frame_index):05d}.png", w["wavelet"], w["mode"]))

    for stat in ps["distribution_stats"]:
        feats_list = [feature_name(ch, b, stat) for ch in CHANNELS for b in DETAIL_BANDS]
        paths.append(plot_feature_distributions(paired, feats_list, vdir / f"distributions_{stat}.png",
                                                f"Wavelet detail-band '{stat}': real vs manipulated (matched frames)"))
    paths.append(plot_energy_comparison(paired, vdir / "energy_comparison.png"))
    for stat in ps["heatmap_stats"]:
        paths.append(plot_effect_heatmap(comp, stat, vdir / f"effect_dz_{stat}.png",
                                         alpha=float(w["compare"]["fdr_alpha"])))
    paths.append(plot_top_features(comp, int(w["compare"]["top_k"]), vdir / "top_features_dz.png"))
    maps_png = plot_mean_maps(load_accumulators(cfg, "wavelet"), vdir / "mean_pairdiff_maps.png")
    if maps_png:
        paths.append(maps_png)
    log.info("wavelet: wrote %d figures to %s", len(paths), vdir)
    return paths
