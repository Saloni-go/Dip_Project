"""Figures for the comparative experiments (read only from saved experiment tables).

  cross_method/pattern_counts.png          commonality classes per family (stacked bars)
  cross_method/similarity_<family>.png     method x method Spearman similarity of d_av profiles
  cross_method/profiles_<family>_<c>.png   d_av of the most variable features, one row per method
  cross_method/pairwise_counts.png         number of features with q < alpha per method pair and family
  compression/retention_<family>.png       d_av at c0 vs other level per method (diagonal = unchanged)
  compression/stability_<family>.png       stability-class counts per method and level
  compression/ccc_vs_retention.png         real-frame concordance (feature stability) vs signal retention
  compression/trajectories_<family>.png    video-mean feature values c0 -> c23 -> c40 for the most stable
                                           and the most sensitive features, Real vs each method
  decoding/frame_types.png                 share of I/P/B among sampled frames per level and category
  decoding/time_error.png                  t_index - t_pts of sampled frames
  decoding/alignment.png                   best frame offset between copies and PSNR at offset 0
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..evaluation.integrate import FAMILIES, wide_table
from ..viz.common import category_legend, effect_heatmap
from ..viz.style import AXIS, CATEGORY_COLORS, INK_2, LABELS, MUTED, SEQUENTIAL, SHORT, apply_style, ordered_categories, save

log = logging.getLogger(__name__)
PATTERN_COLORS = {"common_all": "#2a78d6", "shared": "#86b6ef", "specific": "#eb6834", "mixed_sign": "#e87ba4", "none": "#e1e0d9"}
STABILITY_COLORS = {"stable_retained": "#2a78d6", "retained_unstable": "#86b6ef", "signal_lost": "#eb6834",
                    "sign_flipped": "#e87ba4", "emerges": "#eda100", "no_signal": "#e1e0d9"}


def _read(p: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _stacked(ax, table: pd.DataFrame, colors: dict, xlabels):
    bottom = np.zeros(len(table))
    for cls, col in colors.items():
        if cls in table.columns:
            v = table[cls].to_numpy(float)
            ax.bar(range(len(table)), v, bottom=bottom, color=col, label=cls, width=0.7, edgecolor="#fcfcfb", linewidth=1)
            bottom += v
    ax.set_xticks(range(len(table)))
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.grid(axis="x", visible=False)


def plot_pattern_counts(counts: pd.DataFrame, out: Path) -> Path | None:
    if counts.empty:
        return None
    apply_style()
    t = counts.pivot_table(index=["compression", "family"], columns="pattern", values="n", fill_value=0)
    fig, ax = plt.subplots(figsize=(1.2 * len(t) + 3, 4))
    _stacked(ax, t, PATTERN_COLORS, [f"{f}\n{c}" for c, f in t.index])
    ax.set_ylabel("number of features")
    ax.set_title("Is a feature's real-vs-fake difference common to all methods or method-specific?")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    return save(fig, out)


def plot_similarity(sim: pd.DataFrame, family: str, out: Path) -> Path | None:
    s = sim[sim["family"] == family]
    if s.empty:
        return None
    comp = sorted(s["compression"].unique())[0]
    s = s[s["compression"] == comp]
    methods = ordered_categories(set(s["method_a"]) | set(s["method_b"]))
    mat = np.eye(len(methods))
    for r in s.itertuples():
        i, j = methods.index(r.method_a), methods.index(r.method_b)
        mat[i, j] = mat[j, i] = r.spearman_d_av
    return effect_heatmap(mat, [LABELS[m] for m in methods], [SHORT[m] for m in methods], None,
                          f"{family} ({comp}): similarity of effect-size profiles (Spearman of d_av over features)",
                          "Spearman rho", out)


def plot_profiles(com: pd.DataFrame, family: str, comp: str, k: int, out: Path) -> Path | None:
    c = com[(com["family"] == family) & (com["compression"] == comp)]
    cols = [x for x in c.columns if x.startswith("d_av_")]
    if c.empty or not cols:
        return None
    var = c[cols].std(axis=1)
    top = c.loc[var.sort_values(ascending=False).index[:k]]
    methods = ordered_categories(x.removeprefix("d_av_") for x in cols)
    mat = top[[f"d_av_{m}" for m in methods]].to_numpy().T
    return effect_heatmap(mat, [LABELS[m] for m in methods], [f.split("_", 1)[1][:20] for f in top["feature"]], None,
                          f"{family} ({comp}): features whose effect differs most between methods", "d_av (fake - real)", out)


def plot_pairwise_counts(pw: pd.DataFrame, alpha: float, out: Path) -> Path | None:
    if pw.empty:
        return None
    apply_style()
    pw = pw.assign(pair=pw["method_a"].map(SHORT) + " vs " + pw["method_b"].map(SHORT))
    t = pw[pw["q_bh"] < alpha].groupby(["pair", "family"]).size().unstack(fill_value=0)
    if t.empty:
        t = pw.groupby(["pair", "family"]).size().unstack(fill_value=0) * 0
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / max(1, t.shape[1])
    fam_colors = dict(zip(FAMILIES, ["#2a78d6", "#1baf7a", "#eda100", "#e87ba4"]))
    for k, fam in enumerate(t.columns):
        ax.bar(np.arange(len(t)) + (k - (t.shape[1] - 1) / 2) * w, t[fam], w * 0.9, color=fam_colors.get(fam, MUTED), label=fam)
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels(t.index, fontsize=8)
    ax.set_ylabel(f"features with q < {alpha}")
    ax.set_title("Direct method-vs-method differences of the artefacts (same target videos)")
    ax.legend(fontsize=7)
    ax.grid(axis="x", visible=False)
    return save(fig, out)


def plot_retention(ret: pd.DataFrame, family: str, out: Path) -> Path | None:
    r = ret[ret["family"] == family]
    if r.empty:
        return None
    apply_style()
    levels = sorted(r["level"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(4.8 * len(levels), 4.4), squeeze=False)
    for ax, lvl in zip(axes[0], levels):
        g = r[r["level"] == lvl]
        for m in ordered_categories(g["method"].unique()):
            gm = g[g["method"] == m]
            ax.scatter(gm["d_av_ref"], gm["d_av_level"], s=7, color=CATEGORY_COLORS[m], label=LABELS[m])
        lim = float(np.nanmax(np.abs(g[["d_av_ref", "d_av_level"]].to_numpy()))) or 1.0
        ax.plot([-lim, lim], [-lim, lim], color=AXIS, linewidth=1)
        ax.axhline(0, color=AXIS, linewidth=0.6)
        ax.axvline(0, color=AXIS, linewidth=0.6)
        ax.set_xlabel(f"d_av at {g['reference'].iloc[0]}")
        ax.set_ylabel(f"d_av at {lvl}")
        ax.set_title(f"{family}: real-vs-fake effect at {lvl}", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    return save(fig, out)


def plot_stability(cls: pd.DataFrame, family: str, out: Path) -> Path | None:
    c = cls[cls["family"] == family]
    if c.empty:
        return None
    apply_style()
    t = c.groupby(["level", "method", "stability_class"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(1.0 * len(t) + 3, 4))
    _stacked(ax, t, STABILITY_COLORS, [f"{SHORT.get(m, m)}\n{l}" for l, m in t.index])
    ax.set_ylabel("number of features")
    ax.set_title(f"{family}: what happens to real-vs-fake differences under compression")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    return save(fig, out)


def plot_ccc_vs_retention(cls: pd.DataFrame, cfg: dict, out: Path) -> Path | None:
    c = cls.dropna(subset=["ccc_real", "retention"])
    if c.empty:
        return None
    apply_style()
    fams = [f for f in FAMILIES if f in set(c["family"])]
    fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 4), squeeze=False, sharey=True)
    for ax, fam in zip(axes[0], fams):
        g = c[c["family"] == fam]
        for cl, col in STABILITY_COLORS.items():
            s = g[g["stability_class"] == cl]
            ax.scatter(s["ccc_real"], s["retention"].clip(-2, 2), s=7, color=col, label=cl)
        ax.axvline(float(cfg["ccc_stable"]), color=AXIS, linestyle=":")
        ax.axhline(float(cfg["retained_min"]), color=AXIS, linestyle=":")
        ax.set_title(fam)
        ax.set_xlabel("CCC of real-frame values, ref vs level")
    axes[0, 0].set_ylabel("retention d_av(level) / d_av(ref), clipped to [-2, 2]")
    axes[0, -1].legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    return save(fig, out)


def plot_trajectories(cfg: dict, cls: pd.DataFrame, family: str, k: int, out: Path) -> Path | None:
    c = cls[cls["family"] == family].dropna(subset=["ccc_real"])
    if c.empty:
        return None
    per = c.groupby("feature")["ccc_real"].mean().sort_values()
    feats = list(per.index[-k:][::-1]) + list(per.index[:k])          # most stable, then most sensitive
    wide, _ = wide_table(cfg, family)
    levels = [x for x in ("c0", "c23", "c40") if x in set(wide["compression"])]
    apply_style()
    cats = ["original"] + ordered_categories(set(wide["category"]) - {"original"})
    fig, axes = plt.subplots(2, k, figsize=(3.6 * k, 6.4), squeeze=False)
    for ax, f in zip(axes.ravel(), feats):
        vm = wide.groupby(["category", "compression", "video_id"], observed=True)[f].mean().reset_index()
        for cat in cats:
            g = vm[vm["category"] == cat].groupby("compression")[f]
            mean, se = g.mean().reindex(levels), g.sem().reindex(levels)
            ax.errorbar(range(len(levels)), mean, yerr=1.96 * se, color=CATEGORY_COLORS[cat], marker="o", markersize=4,
                        linewidth=1.5, capsize=0)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels)
        ax.set_title(f"{f.split('_', 1)[1][:26]}\nCCC {per[f]:.2f}", fontsize=8)
    axes[0, 0].set_ylabel("most stable (video means, 95% CI)", color=INK_2)
    axes[1, 0].set_ylabel("most compression-sensitive", color=INK_2)
    category_legend(fig, cats, y=1.03)
    fig.tight_layout()
    return save(fig, out)


def plot_decoding(dec: pd.DataFrame, al: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths = []
    if len(dec):
        apply_style()
        dec = dec.assign(cat=np.where(dec["role"] == "original", "original", dec["method"]))
        t = dec.groupby(["compression", "cat"])["pict_type"].value_counts(normalize=True).unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(1.0 * len(t) + 3, 4))
        _stacked(ax, t, {"I": "#2a78d6", "P": "#86b6ef", "B": "#eda100"}, [f"{SHORT.get(c, c)}\n{l}" for l, c in t.index])
        ax.set_ylabel("share of sampled frames")
        ax.set_title("Frame types of the uniformly sampled frames")
        ax.legend(fontsize=7)
        paths.append(save(fig, out_dir / "frame_types.png"))
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.hist(dec["time_error"].dropna() * 1000, bins=60, color=CATEGORY_COLORS["original"])
        ax.set_xlabel("frame_index / fps - decoded timestamp (ms)")
        ax.set_title("Index-to-time rounding of sampled frames")
        paths.append(save(fig, out_dir / "time_error.png"))
    if len(al):
        apply_style()
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        cnt = al.groupby(["compression", "best_offset"]).size().unstack(fill_value=0)
        cnt.T.plot.bar(ax=axes[0], color=[SEQUENTIAL(0.5 + 0.4 * i) for i in range(len(cnt))], width=0.7)
        axes[0].set_xlabel("best matching frame offset (0 = aligned)")
        axes[0].set_ylabel("sampled frames")
        axes[0].set_title("Frame alignment of compression copies to c0")
        for lvl, g in al.groupby("compression"):
            axes[1].hist(g["psnr_aligned"].replace(np.inf, np.nan).dropna(), bins=40, histtype="step", linewidth=1.6, label=lvl)
        axes[1].set_xlabel("PSNR(frame_c0[i], frame_level[i]) dB")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        paths.append(save(fig, out_dir / "alignment.png"))
    return paths


def run_plots(cfg: dict, exp: Path, vis: Path) -> list[Path]:
    x = cfg["experiments"]
    paths: list[Path] = []
    cm = exp / "cross_method"
    com, sim, pw = _read(cm / "commonality.csv"), _read(cm / "method_similarity.csv"), _read(cm / "pairwise_methods.csv")
    for p in (plot_pattern_counts(_read(cm / "commonality_counts.csv"), vis / "cross_method" / "pattern_counts.png"),
              plot_pairwise_counts(pw, float(cfg["evaluation"]["interpretation"]["alpha"]), vis / "cross_method" / "pairwise_counts.png")):
        if p:
            paths.append(p)
    for fam in FAMILIES:
        p = plot_similarity(sim, fam, vis / "cross_method" / f"similarity_{fam}.png") if len(sim) else None
        if p:
            paths.append(p)
        for comp in (sorted(com["compression"].unique()) if len(com) else []):
            p = plot_profiles(com, fam, comp, int(x["profile_k"]), vis / "cross_method" / f"profiles_{fam}_{comp}.png")
            if p:
                paths.append(p)
    cp = exp / "compression"
    ret, cls = _read(cp / "signal_retention.csv"), _read(cp / "stability_classes.csv")
    for fam in FAMILIES:
        for p in ((plot_retention(ret, fam, vis / "compression" / f"retention_{fam}.png") if len(ret) else None),
                  (plot_stability(cls, fam, vis / "compression" / f"stability_{fam}.png") if len(cls) else None),
                  (plot_trajectories(cfg, cls, fam, int(x["trajectory_k"]), vis / "compression" / f"trajectories_{fam}.png")
                   if len(cls) else None)):
            if p:
                paths.append(p)
    if len(cls):
        p = plot_ccc_vs_retention(cls, x, vis / "compression" / "ccc_vs_retention.png")
        if p:
            paths.append(p)
    dd = exp / "decoding"
    dec = pd.read_parquet(dd / "frame_decoding.parquet") if (dd / "frame_decoding.parquet").is_file() else pd.DataFrame()
    paths += plot_decoding(dec, _read(dd / "frame_alignment.csv"), vis / "decoding")
    log.info("experiments: wrote %d figures to %s", len(paths), vis)
    return paths
