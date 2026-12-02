"""Figures of the combination analysis (read only the saved CSVs)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..viz.style import CATEGORY_COLORS, DIVERGING, INK, INK_2, MUTED, SEQUENTIAL, apply_style, save

TASK_LABEL = {"any": "Real vs any fake"}
FS_ORDER = ["best single feature", "wavelet only (logreg)", "spatial only (logreg)", "resampling only (logreg)",
            "colour only (logreg)", "all families (logreg)", "all families (boosting)"]
HIGHLIGHT = "#2a78d6"


def _confs(head: pd.DataFrame) -> list[str]:
    """Known configurations in fixed order, then any other family's "<family> only" rows (new families)."""
    present = set(head["config"])
    known = [c for c in FS_ORDER if c in present]
    extra = sorted(c for c in present if c not in FS_ORDER)
    return ([c for c in known if c.startswith("best")] + [c for c in known if "only" in c] + extra
            + [c for c in known if c.startswith("all")])


def _tasks(df):
    order = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "DeepFakeDetection", "any"]
    return [t for t in order if t in set(df["task"])]


def _task_title(ax, t):
    ax.set_title(TASK_LABEL.get(t, t), color=CATEGORY_COLORS.get(t, INK), fontweight="bold")


def plot_featuresets(head: pd.DataFrame, null: pd.DataFrame, metric: str, out: Path) -> Path | None:
    """Rows = levels, columns = tasks; dot + bootstrap CI per configuration."""
    if head.empty:
        return None
    apply_style()
    levels, tasks = sorted(head["level"].unique()), _tasks(head)
    confs = _confs(head)
    fig, axes = plt.subplots(len(levels), len(tasks), figsize=(2.6 * len(tasks) + 1.2, 0.32 * len(confs) * len(levels) + 1.2),
                             sharex=True, sharey=True, squeeze=False)
    for i, lv in enumerate(levels):
        for j, t in enumerate(tasks):
            ax = axes[i, j]
            h = head[(head["level"] == lv) & (head["task"] == t)].set_index("config")
            for yi, c in enumerate(confs):
                if c not in h.index:
                    continue
                r = h.loc[c]
                col = HIGHLIGHT if c.startswith("all families") else (MUTED if c.startswith("best") else INK_2)
                ax.plot([r[f"{metric}_lo"], r[f"{metric}_hi"]], [yi, yi], color=col, lw=1.6, solid_capstyle="round")
                ax.plot(r[f"{metric}_avgscore"], yi, "o", color=col, ms=5)
            ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
            if len(null) and lv in set(null["level"]) and t in set(null["task"]):
                q = null[(null["task"] == t) & (null["level"] == lv)][f"{metric}_null_q95"].iloc[0]
                ax.axvline(q, color=MUTED, lw=0.8, ls="--")
            if i == 0:
                _task_title(ax, t)
            if j == 0:
                ax.set_ylabel(lv, rotation=0, ha="right", va="center", fontweight="bold")
            ax.set_yticks(range(len(confs)))
            ax.set_yticklabels(confs)
            ax.grid(axis="y", visible=False)
    axes[0, 0].invert_yaxis()  # shared y: first configuration on top
    for ax in axes[-1]:
        ax.set_xlabel({"auc_frame": "frame AUC", "auc_video": "video AUC"}.get(metric, metric))
    fig.suptitle(f"Combined vs separate feature families ({metric.replace('auc_', '')} level; bars: 95% cluster-"
                 "bootstrap CI; dotted 0.5, dashed: 95th pct. of label-permutation null)", fontsize=9, color=INK_2, y=1.0)
    fig.tight_layout()
    return save(fig, out)


def plot_transfer(metrics: pd.DataFrame, model: str, feature_set: str, metric: str, out: Path) -> Path | None:
    m = metrics[(metrics["model"] == model) & (metrics["feature_set"] == feature_set)]
    if m.empty:
        return None
    apply_style()
    tasks = _tasks(m)
    trl = [x for x in ["c0", "c23", "c40", "mixed"] if x in set(m["train_level"].astype(str))]
    tel = [x for x in ["c0", "c23", "c40"] if x in set(m["test_level"].astype(str))]
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.3 * len(tasks) + 1, 0.55 * len(trl) + 1.4), squeeze=False)
    for j, t in enumerate(tasks):
        ax = axes[0, j]
        mat = np.full((len(trl), len(tel)), np.nan)
        for _, r in m[m["task"] == t].iterrows():
            mat[trl.index(str(r["train_level"])), tel.index(str(r["test_level"]))] = r[f"{metric}_avgscore"]
        ax.imshow(mat, cmap=SEQUENTIAL, vmin=0.5, vmax=1.0, aspect="auto")
        for a in range(len(trl)):
            for b in range(len(tel)):
                if np.isfinite(mat[a, b]):
                    ax.text(b, a, f"{mat[a, b]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if mat[a, b] > 0.78 else INK, fontweight="bold" if trl[a] == tel[b] else None)
        ax.set_xticks(range(len(tel)))
        ax.set_xticklabels(tel)
        ax.set_yticks(range(len(trl)))
        ax.set_yticklabels(trl if j == 0 else [])
        ax.grid(False)
        ax.set_xlabel("test level")
        if j == 0:
            ax.set_ylabel("train level")
        _task_title(ax, t)
    fig.suptitle(f"Cross-compression transfer, {model} on {feature_set} features ({metric.replace('auc_', '')} AUC; "
                 "bold = within level)", fontsize=9, color=INK_2)
    fig.tight_layout()
    return save(fig, out)


def plot_ablation(metrics: pd.DataFrame, metric: str, out: Path) -> Path | None:
    w = metrics[metrics["within_level"] & (metrics["model"] == "logreg")]
    fams = [f[len("minus_"):] for f in sorted(set(w["feature_set"])) if f.startswith("minus_")]
    if w.empty or not fams:
        return None
    apply_style()
    levels, tasks = sorted(w["test_level"].astype(str).unique()), _tasks(w)
    fig, axes = plt.subplots(1, len(levels), figsize=(2.2 * len(levels) + 1.6, 0.45 * len(tasks) + 1.4), squeeze=False)
    full = w[w["feature_set"] == "all"].set_index(["task", "test_level"])[f"{metric}_avgscore"]
    for j, lv in enumerate(levels):
        ax = axes[0, j]
        mat = np.full((len(tasks), len(fams)), np.nan)
        for a, t in enumerate(tasks):
            for b, f in enumerate(fams):
                r = w[(w["task"] == t) & (w["test_level"] == lv) & (w["feature_set"] == f"minus_{f}")]
                if len(r) and (t, lv) in full.index:
                    mat[a, b] = full[(t, lv)] - r[f"{metric}_avgscore"].iloc[0]
        ax.imshow(mat, cmap=DIVERGING, vmin=-0.1, vmax=0.1, aspect="auto")
        for a in range(len(tasks)):
            for b in range(len(fams)):
                if np.isfinite(mat[a, b]):
                    ax.text(b, a, f"{mat[a, b]:+.3f}", ha="center", va="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels(fams, rotation=30, ha="right")
        ax.set_yticks(range(len(tasks)))
        ax.set_yticklabels([TASK_LABEL.get(t, t) for t in tasks] if j == 0 else [])
        ax.grid(False)
        ax.set_title(lv, fontweight="bold")
    fig.suptitle(f"Unique contribution of each family: AUC(all) - AUC(all but that family), {metric.replace('auc_', '')} "
                 "level, logreg", fontsize=9, color=INK_2)
    fig.tight_layout()
    return save(fig, out)


def plot_vs_compression(head: pd.DataFrame, metric: str, out: Path) -> Path | None:
    if head.empty or head["level"].nunique() < 2:
        return None
    apply_style()
    tasks = _tasks(head)
    levels = sorted(head["level"].unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.5 * len(tasks) + 0.8, 3.0), sharey=True, squeeze=False)
    style = {"best single feature": dict(color=MUTED, ls="--", lw=1.4),
             "all families (logreg)": dict(color=HIGHLIGHT, lw=2.4),
             "all families (boosting)": dict(color=INK, lw=2.0)}
    for j, t in enumerate(tasks):
        ax = axes[0, j]
        h = head[head["task"] == t]
        for c in _confs(h):
            g = h[h["config"] == c].set_index("level").reindex(levels)
            st = style.get(c, dict(color=INK_2, lw=0.9, alpha=0.7))
            ax.plot(range(len(levels)), g[f"{metric}_avgscore"], marker="o", ms=3,
                    label=c if c in style else "single family (logreg)", **st)
        ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels)
        _task_title(ax, t)
    axes[0, 0].set_ylabel({"auc_frame": "frame AUC", "auc_video": "video AUC"}.get(metric, metric))
    h, lab = axes[0, 0].get_legend_handles_labels()
    uniq = dict(zip(lab, h))  # the four single-family lines share one entry
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=len(uniq), bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return save(fig, out)


def run_plots(cfg: dict, comb: Path, vis: Path) -> list[Path]:
    def rd(name):
        p = comb / name
        return pd.read_csv(p) if p.is_file() else pd.DataFrame()

    head, metrics, null = rd("headline.csv"), rd("metrics.csv"), rd("null_summary.csv")
    paths = []
    for metric in ("auc_frame", "auc_video"):
        for p in (plot_featuresets(head, null, metric, vis / f"featuresets_{metric}.png"),
                  plot_vs_compression(head, metric, vis / f"vs_compression_{metric}.png"),
                  plot_ablation(metrics, metric, vis / f"ablation_{metric}.png") if len(metrics) else None,
                  plot_transfer(metrics, "logreg", "all", metric, vis / f"transfer_logreg_{metric}.png") if len(metrics) else None,
                  plot_transfer(metrics, "hgb", "all", metric, vis / f"transfer_hgb_{metric}.png") if len(metrics) else None):
            if p:
                paths.append(p)
    return paths
