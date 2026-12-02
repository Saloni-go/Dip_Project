"""Figures from the saved combination results only (style: viz/style.py)."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..viz.style import AXIS, CATEGORY_COLORS, DIVERGING, INK, INK_2, MUTED, SEQUENTIAL, SHORT, apply_style, save

log = logging.getLogger(__name__)
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
TASKS = METHODS + ["any"]
FAMS = ["wavelet", "spatial", "colour", "resampling"]
MODEL_COLOR = {"lr": CATEGORY_COLORS["original"], "gbm": CATEGORY_COLORS["Deepfakes"], "single": MUTED}
MODEL_LABEL = {"lr": "logistic regression", "gbm": "gradient boosting", "single": "best single feature (LR)"}
TITLE = {**{m: f"Real vs {m}" for m in METHODS}, "any": "Real vs any fake"}


def own(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["eval_set"] == np.where(df["task"] == "any", "any", "matched:" + df["task"])]


def fig_overview(summ: pd.DataFrame, null: pd.DataFrame | None, metric: str, out: Path):
    s = own(summ)
    rows = ["single_best"] + FAMS + ["all"]
    fig, axes = plt.subplots(1, len(TASKS), figsize=(14, 3.1), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, task in zip(axes, TASKS):
        t = s[s["task"] == task]
        if null is not None and len(null):
            n = null[(null["task"] == task) & (null["metric"] == metric) & (null["model"] == "lr")]
            if len(n):
                ax.axvspan(0.35, n["null_q95"].iloc[0], color="#f0efec", zorder=0)
        ax.axvline(0.5, color=AXIS, lw=1)
        for k, model in enumerate(["single", "lr", "gbm"]):
            d = t[t["model"] == model].set_index("fset").reindex(rows)
            off = {"single": 0, "lr": 0.14, "gbm": -0.14}[model]
            ax.errorbar(d[f"{metric}_mean"], y + off, xerr=d[f"{metric}_std"], fmt="o", ms=4.5,
                        color=MODEL_COLOR[model], elinewidth=1.2, capsize=0, label=MODEL_LABEL[model])
        ax.set_xlim(0.35, 1.0)
        ax.set_title(TITLE[task], fontsize=9)
    axes[0].set_yticks(y, ["best single (in-fold)"] + FAMS + ["all four"])
    axes[2].set_xlabel(f"held-out {metric.replace('_', ' ').upper().replace('AUC', 'AUC')} (mean +- SD over seeds)")
    fig.legend(*axes[-1].get_legend_handles_labels(), fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13))
    fig.suptitle(f"{'Frame' if metric.startswith('frame') else 'Video'}-level AUC by feature set and model; "
                 "shaded = below the 95th percentile of the label-permutation null (LR, all four families)",
                 fontsize=10, x=0.02, ha="left", y=1.03)
    save(fig, out / f"auc_overview_{metric}.png")


def fig_lofo(lofo: pd.DataFrame, out: Path, metric="video_auc"):
    d = lofo[lofo["metric"] == metric]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.8))
    for ax, model in zip(axes, ["lr", "gbm"]):
        ax.grid(False)
        M = d[d["model"] == model].pivot_table(index="task", columns="family", values="drop_without_mean")
        M = M.reindex(index=TASKS, columns=FAMS)
        v = np.nanmax(np.abs(M.to_numpy())) or 0.05
        ax.imshow(M.to_numpy(), cmap=DIVERGING.reversed(), vmin=-v, vmax=v, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                x = M.iloc[i, j]
                if np.isfinite(x):
                    ax.text(j, i, f"{x:+.3f}", ha="center", va="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(FAMS)), FAMS)
        ax.set_yticks(range(len(TASKS)), [TITLE[t].replace("Real vs ", "") for t in TASKS])
        ax.set_title(f"{MODEL_LABEL[model]}", fontsize=9)
    fig.suptitle(f"Leave-one-family-out: {metric.replace('_', ' ')} lost when the family is removed "
                 "(all four minus all-but-one; > 0 = the family adds information)", fontsize=10, x=0.02, ha="left", y=1.03)
    save(fig, out / f"lofo_{metric}.png")


def fig_transfer(summ: pd.DataFrame, out: Path, model="lr", metric="video_auc_mean"):
    s = summ[(summ["fset"] == "all") & (summ["model"] == model)]
    cols = [f"matched:{m}" for m in METHODS] + ["any"]
    M = s.pivot_table(index="task", columns="eval_set", values=metric).reindex(index=TASKS, columns=cols)
    if M.isna().all().all():
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.grid(False)
    im = ax.imshow(M.to_numpy(), cmap=SEQUENTIAL, vmin=0.5, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            x = M.iloc[i, j]
            if np.isfinite(x):
                diag = (TASKS[i] in METHODS and cols[j] == f"matched:{TASKS[i]}") or (TASKS[i] == "any" and cols[j] == "any")
                ax.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if x > 0.8 else INK, fontweight="bold" if diag else "normal")
    ax.set_xticks(range(len(cols)), [f"test {SHORT[c[8:]]}" if c != "any" else "test any" for c in cols])
    ax.set_yticks(range(len(TASKS)), [f"train {SHORT.get(t, t)}" for t in TASKS])
    fig.colorbar(im, ax=ax, fraction=0.04, label="video AUC (unseen split pairs)")
    ax.set_title(f"Cross-method transfer, all features, {MODEL_LABEL[model]} (bold: own task)", fontsize=9, loc="left")
    save(fig, out / f"transfer_{model}.png")


def fig_importance(ig: pd.DataFrame, out: Path, metric="drop_video_auc_mean"):
    d = ig[ig["level"] == "family"]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    for ax, model in zip(axes, ["lr", "gbm"]):
        x = np.arange(len(TASKS))
        for k, f in enumerate(FAMS):
            v = d[(d["model"] == model) & (d["group"] == f)].set_index("task").reindex(TASKS)[metric]
            ax.bar(x + (k - 1.5) * 0.2, v, width=0.18, label=f,
                   color=[CATEGORY_COLORS[c] for c in ["original", "Face2Face", "FaceSwap", "NeuralTextures"]][k])
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(x, [SHORT.get(t, t) if t != "any" else "any" for t in TASKS])
        ax.set_title(MODEL_LABEL[model], fontsize=9)
    axes[0].set_ylabel("AUC drop when permuted")
    axes[-1].legend(fontsize=7)
    fig.suptitle("Grouped permutation importance of each family (held-out crops, video AUC; all-feature models)",
                 fontsize=10, x=0.02, ha="left", y=1.03)
    save(fig, out / "importance_family.png")


def fig_null(null: pd.DataFrame, summ: pd.DataFrame, out: Path, metric="video_auc"):
    if null is None or null.empty:
        return
    s = own(summ)
    fig, axes = plt.subplots(1, len(TASKS), figsize=(14, 2.6), sharey=True)
    for ax, task in zip(axes, TASKS):
        for model in ("lr", "gbm"):
            v = null[(null["task"] == task) & (null["model"] == model)][metric]
            if len(v):
                ax.hist(v, bins=np.linspace(0.2, 1.0, 33), color=MODEL_COLOR[model], alpha=0.45, label=f"null, {model}")
            o = s[(s["task"] == task) & (s["fset"] == "all") & (s["model"] == model)][f"{metric}_mean"]
            if len(o):
                ax.axvline(o.iloc[0], color=MODEL_COLOR[model], lw=2, label=f"observed, {model}")
        ax.set_title(TITLE[task], fontsize=9)
        ax.set_xlabel(metric.replace("_", " "))
    fig.legend(*axes[-1].get_legend_handles_labels(), fontsize=7, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Label-permutation null (video labels permuted within split pairs, full procedure rerun) vs observed",
                 fontsize=10, x=0.02, ha="left", y=1.03)
    save(fig, out / f"null_{metric}.png")


def fig_metric_kinds(summ: pd.DataFrame, out: Path, model="lr"):
    s = own(summ)
    s = s[(s["fset"] == "all") & (s["model"] == model)].set_index("task").reindex(TASKS)
    kinds = [("frame_auc", "frame (one crop)"), ("video_auc", "video (mean of crops)"),
             ("paired_auc", "paired frames (vs own original)"), ("paired_video_auc", "paired videos")]
    fig, ax = plt.subplots(figsize=(9, 2.8))
    x = np.arange(len(TASKS))
    cols = [CATEGORY_COLORS[c] for c in ["original", "Face2Face", "FaceSwap", "NeuralTextures"]]
    for k, (m, lab) in enumerate(kinds):
        ax.bar(x + (k - 1.5) * 0.2, s[f"{m}_mean"] - 0.5, bottom=0.5, width=0.18, color=cols[k], label=lab,
               yerr=s[f"{m}_std"], error_kw={"elinewidth": 1, "ecolor": INK_2})
    ax.axhline(0.5, color=AXIS, lw=1)
    ax.set_xticks(x, [TITLE[t].replace("Real vs ", "") for t in TASKS])
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("held-out AUC")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    ax.set_title(f"All four families, {MODEL_LABEL[model]}: unit of evaluation", fontsize=9, loc="left")
    save(fig, out / f"auc_kinds_{model}.png")


def run_plots(rd: Path, out: Path) -> None:
    apply_style()
    out.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(rd / "metrics_summary.csv")
    null = pd.read_csv(rd / "null_summary.csv") if (rd / "null_summary.csv").is_file() else None
    nullp = pd.read_csv(rd / "null_by_perm.csv") if (rd / "null_by_perm.csv").is_file() else None
    for m in ("frame_auc", "video_auc"):
        fig_overview(summ, null, m, out)
        fig_null(nullp, summ, out, m)
    if (rd / "lofo.csv").is_file():
        lo = pd.read_csv(rd / "lofo.csv")
        fig_lofo(lo, out, "video_auc")
        fig_lofo(lo, out, "frame_auc")
    for model in ("lr", "gbm"):
        fig_transfer(summ, out, model)
        fig_metric_kinds(summ, out, model)
    if (rd / "importance_groups.csv").is_file():
        fig_importance(pd.read_csv(rd / "importance_groups.csv"), out)
    log.info("plots -> %s", out)
