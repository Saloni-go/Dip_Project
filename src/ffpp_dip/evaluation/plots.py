"""Evaluation figures - generated only from the saved run outputs (re-runnable without recomputation).

  features/<family>__<feature>__<compression>.png  4 panels for one shortlisted feature: box plot of
                       video means (points = videos), violin of frame values, histograms, ECDFs - Real
                       vs every method
  forest_<family>_<compression>.png   top features: d_av_video with cluster-bootstrap 95% CI per method
  effect_by_family_<compression>.png  distribution of |d_av_video| over all features, per family x method
  heatmap_<compression>.png           shortlist x method d_av_video (* = supported)
  correlation_<family>_<compression>.png  Spearman correlation of the shortlist on real frames
  volcano_<compression>.png           d_av_video vs -log10 p (primary), line = smallest achievable p
  pvalues_<compression>.png           histograms of raw primary p-values per family (diagnostic)
  clustering_<compression>.png        clustered (video) vs naive (frame) p-values: pseudo-replication
  compression.png                     d_av at c0 vs higher compression per method (if available)
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..viz.common import category_legend, effect_heatmap
from ..viz.style import AXIS, CATEGORY_COLORS, DIVERGING, INK_2, LABELS, MUTED, SHORT, apply_style, ordered_categories, save
from .integrate import FAMILIES, eval_dir, wide_table

log = logging.getLogger(__name__)
FAMILY_ORDER = list(FAMILIES)


def _cats(present) -> list[str]:
    return ["original"] + ordered_categories(set(present) - {"original"})


def plot_feature(wide: pd.DataFrame, feature: str, comp: str, title: str, out: Path) -> Path:
    apply_style()
    w = wide[(wide["compression"] == comp) & wide[feature].notna()]
    cats = _cats(w["category"].unique())
    vm = w.groupby(["category", "video_id"], observed=True)[feature].mean().reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    ax = axes[0]
    data = [vm.loc[vm["category"] == c, feature].to_numpy() for c in cats]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": "#0b0b0b"}, boxprops={"linewidth": 0})
    for p, c in zip(bp["boxes"], cats):
        p.set_facecolor(CATEGORY_COLORS[c])
        p.set_alpha(0.55)
    for i, (c, v) in enumerate(zip(cats, data), start=1):
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, max(len(v), 1))[:len(v)], v, s=12,
                   color=CATEGORY_COLORS[c], edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_title("video means (inference unit)", fontsize=9)
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels([SHORT[c] for c in cats])
    ax = axes[1]
    vals = [w.loc[w["category"] == c, feature].to_numpy() for c in cats]
    vp = ax.violinplot([v if len(v) > 1 else np.r_[v, v] for v in vals], showmedians=True, showextrema=False)
    for body, c in zip(vp["bodies"], cats):
        body.set_facecolor(CATEGORY_COLORS[c])
        body.set_alpha(0.6)
    vp["cmedians"].set_color("#0b0b0b")
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels([SHORT[c] for c in cats])
    ax.set_title("frame values", fontsize=9)
    allv = np.concatenate([v for v in vals if len(v)])
    bins = np.linspace(np.nanpercentile(allv, 0.5), np.nanpercentile(allv, 99.5), 40)
    for c, v in zip(cats, vals):
        axes[2].hist(v, bins=bins, density=True, histtype="step", linewidth=1.6, color=CATEGORY_COLORS[c])
        s = np.sort(v)
        axes[3].step(s, np.arange(1, len(s) + 1) / len(s), where="post", color=CATEGORY_COLORS[c], linewidth=1.6)
    axes[2].set_title("histogram (frames, density)", fontsize=9)
    axes[3].set_title("ECDF (frames)", fontsize=9)
    for ax in axes[:2]:
        ax.grid(axis="x", visible=False)
    category_legend(fig, cats, y=1.08)
    fig.suptitle(title, y=1.17, fontsize=10)
    fig.tight_layout()
    return save(fig, out)


def plot_forest(eff: pd.DataFrame, features: list[str], title: str, out: Path) -> Path:
    apply_style()
    methods = ordered_categories(eff["method"].unique())
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(features) + 1.6))
    off = np.linspace(-0.28, 0.28, len(methods)) if len(methods) > 1 else [0.0]
    for k, m in enumerate(methods):
        e = eff[eff["method"] == m].set_index("feature").reindex(features)
        y = np.arange(len(features)) + off[k]
        ax.errorbar(e["d_av_video"], y, xerr=[e["d_av_video"] - e["d_av_video_ci_low"], e["d_av_video_ci_high"] - e["d_av_video"]],
                    fmt="o", markersize=5, color=CATEGORY_COLORS[m], ecolor=CATEGORY_COLORS[m], elinewidth=1.2,
                    capsize=0, label=LABELS[m])
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("d_av (video level, fake - real) with cluster-bootstrap 95% CI")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", visible=False)
    return save(fig, out)


def plot_effect_by_family(eff: pd.DataFrame, comp: str, out: Path) -> Path:
    apply_style()
    e = eff[eff["compression"] == comp]
    fams = [f for f in FAMILY_ORDER if f in set(e["family"])]
    methods = ordered_categories(e["method"].unique())
    fig, ax = plt.subplots(figsize=(2.6 * len(fams) + 2, 4))
    w = 0.8 / max(1, len(methods))
    for k, m in enumerate(methods):
        data = [e[(e["family"] == f) & (e["method"] == m)]["d_av_video"].abs().dropna().to_numpy() for f in fams]
        pos = np.arange(len(fams)) + (k - (len(methods) - 1) / 2) * w
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=False,
                        medianprops={"color": "#0b0b0b"}, boxprops={"linewidth": 0})
        for p in bp["boxes"]:
            p.set_facecolor(CATEGORY_COLORS[m])
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(fams)
    ax.set_ylabel("|d_av| over all features of the family")
    ax.set_title(f"How large are real-vs-fake differences per feature family ({comp})")
    ax.grid(axis="x", visible=False)
    category_legend(fig, methods, y=1.07)
    return save(fig, out)


def plot_heatmap(eff: pd.DataFrame, short: pd.DataFrame, comp: str, alpha: float, out: Path) -> Path | None:
    s = short[short["compression"] == comp]
    if s.empty:
        return None
    feats = s.sort_values(["family", "rank"])["feature"].tolist()
    methods = ordered_categories(eff["method"].unique())
    e = eff[eff["compression"] == comp].set_index(["method", "feature"])
    mat = np.full((len(methods), len(feats)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for i, m in enumerate(methods):
        for j, f in enumerate(feats):
            if (m, f) in e.index:
                mat[i, j] = e.loc[(m, f), "d_av_video"]
                sig[i, j] = bool(e.loc[(m, f), "supported"])
    return effect_heatmap(mat, [LABELS[m] for m in methods], [f.split("_", 1)[1][:22] for f in feats], sig,
                          f"d_av (video level) of shortlisted features, {comp}  (* = supported)", "d_av (fake - real)", out)


def plot_correlation(wide: pd.DataFrame, feats: list[str], comp: str, title: str, out: Path) -> Path | None:
    real = wide[(wide["role"] == "original") & (wide["compression"] == comp)][feats]
    if len(real) < 3 or len(feats) < 2:
        return None
    apply_style()
    c = real.rank().corr()
    fig, ax = plt.subplots(figsize=(0.42 * len(feats) + 3, 0.42 * len(feats) + 2))
    im = ax.imshow(c, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([f[:24] for f in feats], rotation=90, fontsize=6)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([f[:24] for f in feats], fontsize=6)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("Spearman rho (real frames)")
    cb.outline.set_visible(False)
    ax.set_title(title, fontsize=10)
    return save(fig, out)


def plot_volcano(eff: pd.DataFrame, comp: str, p_col: str, out: Path) -> Path:
    apply_style()
    e = eff[eff["compression"] == comp]
    methods = ordered_categories(e["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 3.8), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], methods):
        g = e[e["method"] == m]
        sup = g["supported"].astype(bool)
        ax.scatter(g.loc[~sup, "d_av_video"], -np.log10(g.loc[~sup, p_col]), s=6, color=MUTED, label="not supported")
        ax.scatter(g.loc[sup, "d_av_video"], -np.log10(g.loc[sup, p_col]), s=8, color=CATEGORY_COLORS[m], label="supported")
        if g["min_achievable_p"].notna().any():
            ax.axhline(-np.log10(g["min_achievable_p"].min()), color=AXIS, linestyle=":", linewidth=1)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_title(LABELS[m])
        ax.set_xlabel("d_av (video level)")
    axes[0, 0].set_ylabel(f"-log10 {p_col}")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Effect size vs evidence ({comp}); dotted: smallest p attainable with this many videos", fontsize=10)
    fig.tight_layout()
    return save(fig, out)


def plot_pvalues(eff: pd.DataFrame, comp: str, p_col: str, out: Path) -> Path:
    apply_style()
    e = eff[eff["compression"] == comp]
    fams = [f for f in FAMILY_ORDER if f in set(e["family"])]
    fig, axes = plt.subplots(1, len(fams), figsize=(3.6 * len(fams), 3), squeeze=False)
    for ax, f in zip(axes[0], fams):
        ax.hist(e.loc[e["family"] == f, p_col].dropna(), bins=20, range=(0, 1), color=CATEGORY_COLORS["original"])
        ax.set_title(f, fontsize=9)
        ax.set_xlabel("raw p")
    fig.suptitle(f"Raw primary p-values ({p_col}, {comp}) - uniform = no signal; discrete steps = few videos", fontsize=9)
    fig.tight_layout()
    return save(fig, out)


def plot_clustering(eff: pd.DataFrame, comp: str, p_col: str, out: Path) -> Path:
    apply_style()
    e = eff[eff["compression"] == comp].dropna(subset=[p_col, "p_wilcoxon_frame_naive"])
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for m in ordered_categories(e["method"].unique()):
        g = e[e["method"] == m]
        ax.scatter(-np.log10(g["p_wilcoxon_frame_naive"].clip(lower=1e-300)), -np.log10(g[p_col]), s=6,
                   color=CATEGORY_COLORS[m], label=LABELS[m])
    lim = ax.get_xlim()[1]
    ax.plot([0, lim], [0, lim], color=AXIS, linewidth=1)
    ax.set_xlabel("-log10 p, frames treated as independent (naive)")
    ax.set_ylabel(f"-log10 p, video pairs ({p_col})")
    ax.set_title("Why frames are not independent samples", fontsize=10)
    ax.legend(fontsize=7)
    return save(fig, out)


def plot_compression(comp_t: pd.DataFrame, out: Path) -> Path | None:
    if comp_t.empty:
        return None
    others = [c.removeprefix("d_av_") for c in comp_t.columns if c.startswith("d_av_") and c != "d_av_c0"]
    if "d_av_c0" not in comp_t.columns or not others:
        return None
    apply_style()
    fig, axes = plt.subplots(1, len(others), figsize=(4.8 * len(others), 4.4), squeeze=False)
    for ax, c in zip(axes[0], others):
        for m in ordered_categories(comp_t["method"].unique()):
            g = comp_t[comp_t["method"] == m]
            ax.scatter(g["d_av_c0"], g[f"d_av_{c}"], s=6, color=CATEGORY_COLORS[m], label=LABELS[m])
        lim = np.nanmax(np.abs(comp_t[["d_av_c0", f"d_av_{c}"]].to_numpy())) if len(comp_t) else 1
        ax.plot([-lim, lim], [-lim, lim], color=AXIS, linewidth=1)
        ax.axhline(0, color=AXIS, linewidth=0.6)
        ax.axvline(0, color=AXIS, linewidth=0.6)
        ax.set_xlabel("d_av at c0")
        ax.set_ylabel(f"d_av at {c}")
        ax.set_title(f"Effect retained at {c}? (diagonal = unchanged)", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    return save(fig, out)


def run_plots(cfg: dict, run_path: Path, vis_dir: Path) -> list[Path]:
    ev = cfg["evaluation"]
    pc = ev["plots"]
    p_col = ev["multiple_testing"]["p_column"]
    eff = pd.read_parquet(run_path / "effects.parquet")
    short = pd.read_csv(run_path / "shortlist.csv", dtype={"compression": str})
    try:
        comp_t = pd.read_csv(run_path / "compression_sensitivity.csv")
    except (pd.errors.EmptyDataError, FileNotFoundError):
        comp_t = pd.DataFrame()
    paths: list[Path] = []
    wides = {}
    for comp in sorted(eff["compression"].unique()):
        for fam in [f for f in FAMILY_ORDER if f in set(eff["family"])]:
            if fam not in wides:
                wides[fam] = wide_table(cfg, fam)[0]
            s = short[(short["family"] == fam) & (short["compression"] == comp)].sort_values("rank")
            feats = s["feature"].tolist()
            for f in feats[:int(pc["n_feature_plots"])]:
                paths.append(plot_feature(wides[fam], f, comp, f"{fam}: {f} ({comp})",
                                          vis_dir / "features" / f"{fam}__{f}__{comp}.png"))
            if feats:
                paths.append(plot_forest(eff[(eff["family"] == fam) & (eff["compression"] == comp)], feats,
                                         f"{fam} ({comp}): largest effects", vis_dir / f"forest_{fam}_{comp}.png"))
                p = plot_correlation(wides[fam], feats, comp, f"{fam} shortlist ({comp})", vis_dir / f"correlation_{fam}_{comp}.png")
                if p:
                    paths.append(p)
        paths.append(plot_effect_by_family(eff, comp, vis_dir / f"effect_by_family_{comp}.png"))
        for p in (plot_heatmap(eff, short, comp, float(ev["interpretation"]["alpha"]), vis_dir / f"heatmap_{comp}.png"),
                  plot_volcano(eff, comp, p_col, vis_dir / f"volcano_{comp}.png"),
                  plot_pvalues(eff, comp, p_col, vis_dir / f"pvalues_{comp}.png"),
                  plot_clustering(eff, comp, p_col, vis_dir / f"clustering_{comp}.png")):
            if p:
                paths.append(p)
    p = plot_compression(comp_t, vis_dir / "compression.png")
    if p:
        paths.append(p)
    log.info("evaluation: wrote %d figures to %s", len(paths), vis_dir)
    return paths
