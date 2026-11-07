"""Reusable plotting pieces for the analysis branches (style from viz/style.py)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .style import AXIS, CATEGORY_COLORS, DIVERGING, INK, LABELS, MUTED, SURFACE, apply_style, ordered_categories, save


def clean_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def category_legend(fig, cats, y: float = 1.02) -> None:
    handles = [Patch(facecolor=CATEGORY_COLORS[c], edgecolor="none", label=LABELS[c]) for c in cats]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, y))


def boxes(ax, data, positions, colors, width) -> None:
    bp = ax.boxplot(data, positions=list(positions), widths=width, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "linewidth": 1.4}, whiskerprops={"color": MUTED, "linewidth": 1},
                    capprops={"color": MUTED, "linewidth": 1}, boxprops={"linewidth": 0})
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_edgecolor(SURFACE)


def category_values(paired: pd.DataFrame, feature: str, cats: list[str]) -> list[np.ndarray]:
    """[real values (once per matched frame), fake values per method in `cats[1:]` order]."""
    real = paired.drop_duplicates("match_key")[f"{feature}__real"].dropna().to_numpy()
    return [real] + [paired.loc[paired["method"] == m, f"{feature}__fake"].dropna().to_numpy() for m in cats[1:]]


def effect_heatmap(mat: np.ndarray, row_labels, col_labels, sig: np.ndarray | None, title: str, value_label: str,
                   out: Path, cell_fmt: str = "{:+.2f}") -> Path:
    apply_style()
    lim = float(np.nanmax(np.abs(mat))) if np.isfinite(mat).any() else 1.0
    lim = lim or 1.0
    fig, ax = plt.subplots(figsize=(max(6.0, 0.62 * len(col_labels) + 2.5), 0.7 * len(row_labels) + 2.0))
    im = ax.imshow(mat, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                star = "*" if sig is not None and sig[i, j] else ""
                ax.text(j, i, cell_fmt.format(mat[i, j]) + star, ha="center", va="center", fontsize=7, color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label(value_label)
    cb.outline.set_visible(False)
    ax.set_title(title)
    return save(fig, out)


def top_features_bars(comp: pd.DataFrame, k: int, out: Path, title: str, prefix: str = "") -> Path:
    apply_style()
    methods = ordered_categories(comp["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(4.6 * len(methods), 0.32 * k + 1.6), squeeze=False)
    lim = float(comp.sort_values("abs_d_z", ascending=False).groupby("method").head(k)["d_z"].abs().max() or 1.0)
    for ax, m in zip(axes[0], methods):
        top = comp[comp["method"] == m].sort_values("abs_d_z", ascending=False).head(k)[::-1]
        ax.barh(range(len(top)), top["d_z"], color=CATEGORY_COLORS[m], height=0.7)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([f.removeprefix(prefix) for f in top["feature"]], fontsize=7)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_xlim(-lim * 1.05, lim * 1.05)
        ax.set_title(LABELS[m])
        ax.set_xlabel("d_z (fake - real)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return save(fig, out)
