"""Figures from the saved compression_cv results only (style: viz/style.py).

  auc_by_level_<metric>.png       within-level AUC vs level per task: best single, each family alone, all four
                                  (LR, GBM); seed SD bars; shaded = below the 95th percentile of the null
  transfer_<model>_<metric>.png   train level x test level matrices per task (bold: within level)
  contribution_by_level.png       per family: alone AUC - 0.5, LOFO drop and permutation importance vs level
  retention_scatter.png           statistical retention (II.6) vs predictive retention, per method x family
  grid16_resampling.png           (report builder) resampling-alone and LOFO before / after the grid fix
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..viz.style import AXIS, CATEGORY_COLORS, INK, MUTED, SEQUENTIAL, SHORT, apply_style, save

log = logging.getLogger(__name__)
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
TASKS = METHODS + ["any"]
FAMS = ["wavelet", "spatial", "colour", "resampling"]
LEVELS = ["c0", "c23", "c40"]
TITLE = {**{m: f"Real vs {m}" for m in METHODS}, "any": "Real vs any fake"}
FAM_COLOR = {"wavelet": "#7b61c9", "spatial": "#1baf7a", "colour": "#eb6834", "resampling": "#c79a12"}
MODEL_COLOR = {"lr": CATEGORY_COLORS["original"], "gbm": INK, "single": MUTED}


def fig_auc_by_level(within: pd.DataFrame, null: pd.DataFrame | None, metric: str, out: Path):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(14, 3.0), sharey=True)
    x = np.arange(len(LEVELS))
    for ax, task in zip(axes, TASKS):
        w = within[within["task"] == task]
        if null is not None and len(null):
            n = null[(null["task"] == task) & (null["metric"] == metric) & (null["model"] == "lr")
                     & (null["train_level"] == null["test_level"])].set_index("test_level")["null_q95"].reindex(LEVELS)
            if n.notna().any():
                ax.fill_between(x, 0.35, n.to_numpy(float), color="#f0efec", zorder=0, step=None)
        ax.axhline(0.5, color=AXIS, lw=1, ls=":")

        def line(fset, model, **kw):
            d = w[(w["fset"] == fset) & (w["model"] == model)].set_index("level").reindex(LEVELS)
            ax.errorbar(x, d[f"{metric}_mean"], yerr=d[f"{metric}_std"], capsize=2, **kw)
        for f in FAMS:
            line(f, "lr", color=FAM_COLOR[f], lw=1, alpha=0.7, marker=".", label=f"{f} alone (LR)")
        line("single_best", "single", color=MUTED, ls="--", lw=1.2, marker="s", ms=3, label="best single feature")
        line("all", "lr", color=MODEL_COLOR["lr"], lw=2, marker="o", ms=4, label="all four, LR")
        line("all", "gbm", color=MODEL_COLOR["gbm"], lw=1.5, marker="^", ms=4, label="all four, GBM")
        ax.set_xticks(x, LEVELS)
        ax.set_title(TITLE[task], fontsize=9)
        ax.set_ylim(0.35, 1.0)
    axes[0].set_ylabel(metric.replace("_", " ") + " (within level)")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.suptitle("Within-level held-out AUC vs compression (mean +- SD over seeds; shaded: below the 95th percentile "
                 "of the label-permutation null, LR)", fontsize=10, x=0.02, ha="left", y=1.04)
    save(fig, out / f"auc_by_level_{metric}.png")


def fig_transfer(summ_own: pd.DataFrame, out: Path, model="lr", metric="frame_auc"):
    s = summ_own[(summ_own["fset"] == "all") & (summ_own["model"] == model)]
    if s.empty:
        return
    rows = [r for r in LEVELS + ["mixed"] if r in set(s["train_level"])]
    fig, axes = plt.subplots(1, len(TASKS), figsize=(14, 2.6))
    for ax, task in zip(axes, TASKS):
        ax.grid(False)
        M = s[s["task"] == task].pivot_table(index="train_level", columns="test_level", values=f"{metric}_mean")
        M = M.reindex(index=rows, columns=LEVELS)
        ax.imshow(M.to_numpy(float), cmap=SEQUENTIAL, vmin=0.5, vmax=1.0, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iloc[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.8 else INK,
                            fontweight="bold" if rows[i] == LEVELS[j] else "normal")
        ax.set_xticks(range(len(LEVELS)), [f"test {c}" for c in LEVELS], fontsize=7)
        # row labels only on the first panel: on every panel they ran into the cells of the panel to the left
        ax.set_yticks(range(len(rows)), [f"train {r}" for r in rows] if ax is axes[0] else [], fontsize=7)
        ax.set_title(TITLE[task], fontsize=9)
    fig.subplots_adjust(wspace=0.08)
    fig.suptitle(f"Cross-compression transfer, all four families, {'logistic regression' if model == 'lr' else 'gradient boosting'}"
                 f" ({metric.replace('_', ' ')}, held-out split pairs; bold = within level)", fontsize=10, x=0.02,
                 ha="left", y=1.06)
    save(fig, out / f"transfer_{model}_{metric}.png")


def fig_contribution(contrib: pd.DataFrame, out: Path):
    c = contrib[contrib["family"].isin(FAMS)]
    if c.empty:
        return
    panels = [("alone_lr", "family alone: AUC - 0.5", 0.5), ("lofo_lr", "leave-one-family-out drop (LR)", 0.0),
              ("perm_lr", "permutation importance (LR)", 0.0)]
    panels = [p for p in panels if p[0] in c]
    fig, axes = plt.subplots(len(panels), len(TASKS), figsize=(14, 2.2 * len(panels)), sharex=True, squeeze=False)
    x = np.arange(len(LEVELS))
    for i, (col, lab, centre) in enumerate(panels):
        for j, task in enumerate(TASKS):
            ax = axes[i, j]
            ax.axhline(0, color=AXIS, lw=1)
            for f in FAMS:
                d = c[(c["method"] == task) & (c["family"] == f)].set_index("level").reindex(LEVELS)
                ax.plot(x, d[col] - centre, marker="o", ms=3, color=FAM_COLOR[f], label=f)
            if i == 0:
                ax.set_title(TITLE[task], fontsize=9)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
            ax.set_xticks(x, LEVELS)
    axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.suptitle("Predictive contribution of each family within each compression level (held-out frame AUC)",
                 fontsize=10, x=0.02, ha="left", y=1.02)
    save(fig, out / "contribution_by_level.png")


def fig_retention(cmp: pd.DataFrame, out: Path):
    if cmp.empty or "stat_retention" not in cmp:
        return
    c = cmp[cmp["family"].isin(FAMS)]
    lv = [x for x in LEVELS if x in set(c["level"])]
    fig, axes = plt.subplots(1, len(lv), figsize=(4.6 * len(lv), 4.0), sharey=True, squeeze=False)
    for ax, L in zip(axes[0], lv):
        d = c[c["level"] == L]
        ax.axhline(0, color=AXIS, lw=1)
        ax.axhline(1, color=AXIS, lw=1, ls=":")
        ax.axvline(0.5, color=AXIS, lw=1, ls=":")
        ax.axhline(0.5, color=AXIS, lw=1, ls=":")
        for r in d.itertuples():
            if not (np.isfinite(r.stat_retention) and np.isfinite(r.pred_retention_alone)):
                continue
            ax.scatter(r.stat_retention, r.pred_retention_alone, color=FAM_COLOR[r.family],
                       marker={"Deepfakes": "o", "Face2Face": "s", "FaceSwap": "^", "NeuralTextures": "D"}[r.method],
                       s=36, edgecolor="white", lw=0.5, zorder=3)
            ax.annotate(SHORT[r.method], (r.stat_retention, r.pred_retention_alone), fontsize=6,
                        xytext=(3, 2), textcoords="offset points", color=MUTED)
        ax.set_xlim(-0.05, 1.05)
        ax.set_title(f"{L} vs c0", fontsize=9)
        ax.set_xlabel("statistical retention: share of c0-supported\ndifferences retained (II.6)", fontsize=8)
    axes[0, 0].set_ylabel("predictive retention: (AUC_L - 0.5) / (AUC_c0 - 0.5)\nfamily alone, LR", fontsize=8)
    for f in FAMS:
        axes[0, -1].scatter([], [], color=FAM_COLOR[f], label=f)
    axes[0, -1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("Signal retention (statistics) vs retained predictive contribution, per method x family",
                 fontsize=10, x=0.02, ha="left", y=1.02)
    save(fig, out / "retention_scatter.png")


def run_plots(rd: Path, out: Path) -> None:
    apply_style()
    out.mkdir(parents=True, exist_ok=True)
    within = pd.read_csv(rd / "within_level.csv")
    null = pd.read_csv(rd / "null_summary.csv") if (rd / "null_summary.csv").is_file() else None
    for m in ("frame_auc", "video_auc"):
        fig_auc_by_level(within, null, m, out)
    tr = pd.read_csv(rd / "transfer.csv")
    for model in ("lr", "gbm"):
        for m in ("frame_auc", "video_auc"):
            fig_transfer(tr, out, model, m)
    if (rd / "contribution_by_level.csv").is_file():
        fig_contribution(pd.read_csv(rd / "contribution_by_level.csv"), out)
    if (rd / "retention_comparison.csv").is_file():
        fig_retention(pd.read_csv(rd / "retention_comparison.csv"), out)
    log.info("plots -> %s", out)
