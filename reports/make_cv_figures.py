#!/usr/bin/env python
"""Design diagrams and summary plots for Sections II.17 and II.18 of the final report.

Diagrams (no data): the II.17 evaluation protocol and the II.18 cross-compression design.
Plots: read from the tables of reports/part2_compression_cv.md (generated from the run's result tables by
reports/build_compression_cv_section.py), so they show exactly the numbers printed in the report:
  - key_contrasts.png        gain of combining and cost of level mismatch, with 95% cluster-bootstrap intervals
  - transfer_lr_frame_auc.png  train level x test level matrix of the four-family LR (redrawn with the fixed layout)

    python reports/make_cv_figures.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent / "src"))
from ffpp_dip.viz.style import (AXIS, CATEGORY_COLORS, GRID, INK, INK_2, MUTED, SEQUENTIAL,  # noqa: E402
                                SURFACE, apply_style)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

TASKS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "Real vs any fake"]
TCOL = {**CATEGORY_COLORS, "Real vs any fake": INK_2}
LEVELS = ["c0", "c23", "c40"]
ACCENT = "#2a78d6"
FILL = "#eef4fc"
FILL2 = "#f3f2ee"


# ----------------------------------------------------------------------------------------------- tables
def md_tables(path: Path) -> list[tuple[str, list[str], list[list[str]]]]:
    """(preceding text line, header, rows) for every pipe table; empty first cells inherit the row above."""
    lines = path.read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-| ]+\|$", lines[i + 1]):
            j = i - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            cap = lines[j] if j >= 0 else ""
            head = [c.strip() for c in lines[i].strip("|").split("|")]
            rows, k, prev = [], i + 2, None
            while k < len(lines) and lines[k].startswith("|"):
                r = [c.strip() for c in lines[k].strip("|").split("|")]
                if prev is not None:
                    r = [p if (c == "" and n == 0) else c for n, (c, p) in enumerate(zip(r, prev))]
                rows.append(r)
                prev = r
                k += 1
            out.append((cap, head, rows))
            i = k
        else:
            i += 1
    return out


def table(tabs, starts: str):
    for cap, head, rows in tabs:
        if starts in cap:
            return head, rows
    raise KeyError(starts)


def est_ci(s: str) -> tuple[float, float, float]:
    m = re.match(r"([+-]?\d*\.\d+)\s*\[([+-]?\d*\.\d+),\s*([+-]?\d*\.\d+)\]", s)
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def first_num(s: str) -> float:
    return float(re.search(r"\d*\.\d+", s).group(0))


# ----------------------------------------------------------------------------------------------- drawing helpers
def box(ax, x, y, w, h, title, body="", fc=FILL, ec=ACCENT, tsize=8.6, bsize=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012", fc=fc, ec=ec, lw=1.0))
    ax.text(x + 0.012, y + h - 0.022, title, ha="left", va="top", fontsize=tsize, fontweight="bold", color=INK)
    if body:
        ax.text(x + 0.012, y + h - 0.022 - 0.034, body, ha="left", va="top", fontsize=bsize, color=INK_2,
                linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, text=""):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, shrinkA=0, shrinkB=0))
    if text:
        ax.text((x0 + x1) / 2 + 0.008, (y0 + y1) / 2, text, fontsize=6.8, color=MUTED, va="center")


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# ----------------------------------------------------------------------------------------------- diagrams
def design_combination(out: Path):
    fig, ax = canvas(10.5, 5.6)
    ax.text(0.02, 0.975, "Section II.17: evaluation protocol of the feature-combination experiment", fontsize=10.5,
            color=INK, va="top")
    # inputs
    box(ax, 0.02, 0.70, 0.30, 0.22, "Inputs: existing crop features",
        "wavelet 243 + spatial 479 + colour 381\n+ resampling 17 = 1,120 features\njoined on sample_id: 6,848 crops\n"
        "(no new extraction)")
    box(ax, 0.02, 0.41, 0.30, 0.24, "Groups = official split pairs {a, b}",
        "fake a_b carries the face of b, so a, b,\na_b and b_a always fall in the same fold\n25 groups; never split by frame or video")
    arrow(ax, 0.17, 0.70, 0.17, 0.65)
    # outer CV
    box(ax, 0.36, 0.41, 0.30, 0.51, "Outer loop: 5-fold grouped CV x 5 seeds", "", fc=FILL2, ec=AXIS)
    box(ax, 0.375, 0.73, 0.27, 0.13, "Leakage audit per split",
        "group / video / target / face identity\noverlap train-test: all zero", fc=SURFACE)
    box(ax, 0.375, 0.445, 0.27, 0.265, "Training folds only",
        "median imputation + standardisation\nLR (L2): C by grouped inner CV\n   over {0.001, 0.01, 0.1}\n"
        "GBM: fixed, pre-specified settings\nbest single feature chosen in-fold\nbalanced class weights", fc=SURFACE)
    arrow(ax, 0.32, 0.53, 0.36, 0.53)
    # held-out scores
    box(ax, 0.70, 0.70, 0.28, 0.22, "Held-out scores (unseen pairs)",
        "frame AUC: one crop\nvideo AUC: mean crop score per video\npaired AUC: fake vs its own original\n"
        "mean +- SD over 5 seeds")
    arrow(ax, 0.66, 0.80, 0.70, 0.80)
    # feature sets
    box(ax, 0.02, 0.06, 0.30, 0.30, "Feature sets x tasks",
        "best single | each family alone |\nall four | all four minus one (LOFO)\n\ntasks: Real vs Deepfakes, Face2Face,\n"
        "FaceSwap, NeuralTextures, any fake;\ncross-method: train on one, test on all")
    arrow(ax, 0.32, 0.21, 0.36, 0.45)
    # analyses
    box(ax, 0.36, 0.06, 0.30, 0.30, "What the models rely on",
        "leave-one-family-out AUC drop\ngrouped permutation importance\n   (a family's columns permuted jointly)\n"
        "standardised LR coefficients vs the\nsingle-feature statistics (II.3)")
    box(ax, 0.70, 0.06, 0.28, 0.58, "Is it above chance?",
        "label-permutation null:\nvideo labels permuted within split\npairs, the full procedure rerun\n"
        "(imputation, inner CV, models)\n\nreported: null mean, 95th percentile\nand permutation p-value\n\n"
        "guards against leakage through\nidentity, video or selection that\nan ordinary null would miss", fc=FILL2, ec=AXIS)
    arrow(ax, 0.84, 0.70, 0.84, 0.64)
    arrow(ax, 0.51, 0.41, 0.51, 0.36)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def design_compression(out: Path):
    fig = plt.figure(figsize=(11, 4.3))
    fig.text(0.015, 0.965, "Section II.18: cross-compression design (identical crops at c0 / c23 / c40)", fontsize=10.5,
             color=INK, va="top")
    # left: split pairs x levels, one test fold held out at every level
    ax = fig.add_axes([0.03, 0.12, 0.47, 0.70])
    ax.axis("off")
    npair, test = 25, {2, 7, 12, 18, 23}
    for li, lv in enumerate(LEVELS):
        y = 2 - li
        ax.text(-0.6, y + 0.4, lv, ha="right", va="center", fontsize=9, color=INK)
        for p in range(npair):
            held = p in test
            ax.add_patch(Rectangle((p, y + 0.08), 0.84, 0.64, fc="#e34948" if held else ACCENT,
                                   alpha=0.9 if held else 0.28, ec="none"))
    ax.set_xlim(-2.2, npair + 0.2)
    ax.set_ylim(-1.3, 3.3)
    ax.text(npair / 2, 3.05, "25 official split pairs (columns); one outer fold shown", ha="center", fontsize=8.5,
            color=INK_2)
    ax.add_patch(Rectangle((0, -0.85), 0.84, 0.5, fc=ACCENT, alpha=0.28, ec="none"))
    ax.text(1.1, -0.6, "training pairs: used at the training level only", fontsize=7.6, color=INK_2, va="center")
    ax.add_patch(Rectangle((15.5, -0.85), 0.84, 0.5, fc="#e34948", alpha=0.9, ec="none"))
    ax.text(16.6, -0.6, "test pairs: held out at ALL levels", fontsize=7.6, color=INK_2, va="center")
    # right: train level x test level matrix
    ax2 = fig.add_axes([0.60, 0.12, 0.36, 0.70])
    ax2.axis("off")
    rows = LEVELS + ["mixed"]
    for i, tr in enumerate(rows):
        y = 3 - i
        ax2.text(-0.15, y + 0.42, f"train {tr}", ha="right", va="center", fontsize=8.5, color=INK)
        for j, te in enumerate(LEVELS):
            kind = "pooled" if tr == "mixed" else ("within" if tr == te else "transfer")
            fc = {"within": ACCENT, "transfer": "#cde2fb", "pooled": "#f3e6c4"}[kind]
            ax2.add_patch(Rectangle((j, y), 0.94, 0.84, fc=fc, ec="none"))
            ax2.text(j + 0.47, y + 0.42, kind, ha="center", va="center", fontsize=8,
                     color="white" if kind == "within" else INK)
    for j, te in enumerate(LEVELS):
        ax2.text(j + 0.47, 4.05, f"test {te}", ha="center", fontsize=8.5, color=INK)
    ax2.set_xlim(-1.3, 3.1)
    ax2.set_ylim(-0.9, 4.5)
    ax2.text(-1.25, -0.55, "one fit per training level and fold scores the held-out pairs at every level:\n"
             "no refitting or tuning at the test level; mixed = c0 + c23 + c40 pooled", fontsize=7.6, color=INK_2,
             va="center")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- data plots
def key_contrasts(tabs, out: Path):
    _, gain = table(tabs, "Gain of combining")
    head, loss = table(tabs, "Loss from applying a model")
    loss_cols = head[1:]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 4]})
    # (a) gain of combining by level
    ax = axes[0]
    off = np.linspace(-0.24, 0.24, len(TASKS))
    for k, r in enumerate(gain):
        t = r[0]
        for li in range(3):
            e, lo, hi = est_ci(r[1 + li])
            ax.errorbar(li + off[k], e, yerr=[[e - lo], [hi - e]], fmt="o", ms=4.5, color=TCOL[t], lw=1.3, capsize=0,
                        label=t if li == 0 else None)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(range(3), LEVELS)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("frame AUC: all four LR - best single feature")
    ax.set_title("(a) Gain of combining the four families, per level", loc="left", fontsize=9.5)
    # (b) cost of applying a model at a level it was not trained at
    ax = axes[1]
    off = np.linspace(-0.26, 0.26, len(TASKS))
    for k, r in enumerate(loss):
        t = r[0]
        for ci in range(len(loss_cols)):
            e, lo, hi = est_ci(r[1 + ci])
            ax.errorbar(ci + off[k], e, yerr=[[e - lo], [hi - e]], fmt="o", ms=4.5, color=TCOL[t], lw=1.3, capsize=0)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(range(len(loss_cols)), [c.replace(" model at ", " model\nat ").replace("mixed at ", "mixed\nat ")
                                         for c in loss_cols], fontsize=8)
    ax.set_xlim(-0.5, len(loss_cols) - 0.5)
    ax.set_ylabel("within-level AUC - AUC of the other model")
    ax.set_title("(b) Cost of a level mismatch (> 0: the level's own model is better)", loc="left", fontsize=9.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.01, 0.985, "Four-family logistic regression, held-out frame AUC; bars = 95% cluster-bootstrap intervals "
             "over split pairs (seed-averaged scores)", fontsize=8, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out, dpi=170)
    plt.close(fig)


def transfer_lr(tabs, out: Path):
    _, within = table(tabs, "Held-out frame AUC (own task)")
    thead, trans = table(tabs, "Frame AUC of the four-family LR trained at one level")
    _, mixed = table(tabs, "Training on all three levels pooled")
    W = {(r[0], r[1]): first_num(r[4]) for r in within}
    T = {}
    for r in trans:
        for h, c in zip(thead[1:], r[1:]):
            a, b = [s.strip() for s in h.split("->")]
            T[(r[0], a, b)] = first_num(c.split("(")[0])
    M = {(r[0], lv): first_num(r[1 + i].split("/")[0]) for r in mixed for i, lv in enumerate(LEVELS)}
    rows = LEVELS + ["mixed"]
    fig, axes = plt.subplots(1, len(TASKS), figsize=(14, 2.9))
    for ax, t in zip(axes, TASKS):
        ax.grid(False)
        A = np.array([[W[(t, te)] if tr == te else (M[(t, te)] if tr == "mixed" else T[(t, tr, te)])
                       for te in LEVELS] for tr in rows])
        ax.imshow(A, cmap=SEQUENTIAL, vmin=0.5, vmax=1.0, aspect="auto")
        for i, tr in enumerate(rows):
            for j, te in enumerate(LEVELS):
                v = A[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if v > 0.8 else INK, fontweight="bold" if tr == te else "normal")
        ax.set_xticks(range(3), [f"test {c}" for c in LEVELS], fontsize=7.5)
        ax.set_yticks(range(len(rows)), [f"train {r}" for r in rows] if ax is axes[0] else [], fontsize=7.5)
        ax.set_title(t if t.startswith("Real") else f"Real vs {t}", fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Cross-compression transfer, all four families, logistic regression (frame AUC, held-out split pairs; "
                 "bold = within level)", fontsize=10, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.subplots_adjust(wspace=0.06)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    apply_style()
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.color"] = GRID
    design_combination(R / "figures/combination_cv/design.png")
    cdir = R / "figures/compression50/compression_cv"
    design_compression(cdir / "design.png")
    tabs = md_tables(R / "part2_compression_cv.md")
    key_contrasts(tabs, cdir / "key_contrasts.png")
    transfer_lr(tabs, cdir / "transfer_lr_frame_auc.png")
    print("wrote design diagrams, key_contrasts.png and transfer_lr_frame_auc.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
