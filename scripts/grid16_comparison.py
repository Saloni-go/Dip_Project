#!/usr/bin/env python
"""Before / after comparison for the resampling fix (k N/8 -> k N/16 grid suppression; report Section II.14).

Reads the original results and the *_grid16 re-run of one study and writes, to --out:
  detection.csv     per level x category: detection rates (epsilon = 1 and reference threshold, Wilson 95% CI),
                    where the detections fall (odd / even multiples of N/16 within +-1 px, folded d*/N),
                    agreement of the two axes, median min log10 NFA - before and after
  control.csv       224 positive control (known resize): share with the expected distance as d* - before / after
  effects.csv       statistics of the resampling features (video-level, from evaluation runs): supported counts
                    per method and level, and the key features' d_av - before / after
  combination.csv   (if both combination runs exist) AUC of resampling-only and all-family models - before / after
  d_ratio.png, rates.png

    python scripts/grid16_comparison.py --study main50 --new-root ~/dip_ffpp_results/outputs/main50 --out <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.viz.style import CATEGORY_COLORS, INK_2, MUTED, SHORT, apply_style, ordered_categories, save  # noqa: E402

KEY_FEATURES = ["rs_native_lognfa_min", "rs_native_detected_eps", "rs_native_detected_ref"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def decision_peak(df: pd.DataFrame, src: str = "native") -> pd.DataFrame:
    """d* and N of the more significant cross-validated axis (the curve that decides detection)."""
    v = df[f"rs_{src}_lognfa_min_cv_v"].to_numpy()
    h = df[f"rs_{src}_lognfa_min_cv_h"].to_numpy()
    use_v = np.nan_to_num(v, nan=np.inf) <= np.nan_to_num(h, nan=np.inf)
    d = np.where(use_v, df[f"rs_{src}_d_star_cv_v"], df[f"rs_{src}_d_star_cv_h"]).astype(float)
    n = np.where(use_v, df[f"rs_{src}_N_v"], df[f"rs_{src}_N_h"]).astype(float)
    k = np.rint(d * 16 / n)
    near = np.abs(d - k * n / 16) <= 1.0
    out = pd.DataFrame({"d_star": d, "N": n, "d_ratio": d / n,
                        "odd16": near & (k % 2 == 1), "even16": near & (k % 2 == 0) & (k > 0) & (k < 16),
                        "chance_odd16": 8 * 3 / n,
                        "same_ratio": np.abs(df[f"rs_{src}_d_ratio_cv_v"] - df[f"rs_{src}_d_ratio_cv_h"]) <= 0.01})
    out["folded"] = np.minimum(out["d_ratio"], 1 - out["d_ratio"])
    return out


def detection_table(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df[df["rs_native_status"] == "ok"].copy() if "rs_native_status" in df else df.copy()
    df["category"] = np.where(df["role"] == "original", "original", df["method"])
    pk = decision_peak(df)
    df = pd.concat([df.reset_index(drop=True), pk.reset_index(drop=True)], axis=1)
    rows = []
    for (lv, cat), g in df.groupby(["compression", "category"]):
        det = g[g["rs_native_detected_eps"] == 1]
        k, n = int(len(det)), int(len(g))
        lo, hi = wilson(k, n)
        kr = int((g["rs_native_detected_ref"] == 1).sum())
        rows.append({"setting": label, "level": lv, "category": cat, "n_crops": n, "n_detected": k,
                     "rate_eps": k / n if n else np.nan, "rate_eps_lo": lo, "rate_eps_hi": hi,
                     "rate_ref": kr / n if n else np.nan,
                     "detected_at_odd16": det["odd16"].mean() if k else np.nan,
                     "detected_at_even16": det["even16"].mean() if k else np.nan,
                     "chance_odd16": det["chance_odd16"].mean() if k else np.nan,
                     "detected_same_ratio_both_axes": det["same_ratio"].mean() if k else np.nan,
                     "detected_folded_median": det["folded"].median() if k else np.nan,
                     "lognfa_min_median": g["rs_native_lognfa_min"].median()})
    return pd.DataFrame(rows)


def control_table(df: pd.DataFrame, label: str) -> pd.DataFrame:
    if "rs_control_d_star_is_expected" not in df:
        return pd.DataFrame()
    df = df.assign(category=np.where(df["role"] == "original", "original", df["method"]))
    g = df.groupby(["compression", "category"])
    return pd.DataFrame({"setting": label, "expected_is_d_star": g["rs_control_d_star_is_expected"].mean(),
                         "detected_eps": g["rs_control_detected_eps"].mean(),
                         "lognfa_at_expected_median": g["rs_control_lognfa_at_expected"].median()}).reset_index()


def effects_table(eval_dir: Path, label: str) -> pd.DataFrame:
    runs = sorted((eval_dir / "runs").glob("*/effects.parquet"))
    if not runs:
        return pd.DataFrame()
    e = pd.read_parquet(runs[0])
    e = e[e["family"] == "resampling"]
    rows = []
    for (lv, m), g in e.groupby(["compression", "method"], observed=True):
        r = {"setting": label, "level": lv, "method": m, "n_features": len(g), "supported": int(g["supported"].sum())}
        for f in KEY_FEATURES:
            x = g[g["feature"] == f]
            if len(x):
                r[f"{f}_d_av"] = float(x["d_av_video"].iloc[0])
                r[f"{f}_supported"] = bool(x["supported"].iloc[0])
        rows.append(r)
    return pd.DataFrame(rows)


def combination_table(comb: Path, label: str) -> pd.DataFrame:
    p = comb / "metrics.csv"
    if not p.is_file():
        return pd.DataFrame()
    m = pd.read_csv(p)
    m = m[m["within_level"] & (m["model"] == "logreg") & m["feature_set"].isin(["resampling", "all", "minus_resampling"])]
    return m[["task", "test_level", "feature_set", "auc_frame_avgscore", "auc_frame_lo", "auc_frame_hi",
              "auc_video_avgscore"]].assign(setting=label)


def plot_d_ratio(old: pd.DataFrame, new: pd.DataFrame, level: str, out: Path) -> Path:
    import matplotlib.pyplot as plt
    apply_style()
    cats = ordered_categories(old["category"].unique())
    fig, axes = plt.subplots(2, len(cats), figsize=(2.3 * len(cats), 4.4), sharex=True, squeeze=False)
    bins = np.linspace(0, 1, 65)
    for i, (lab, df) in enumerate((("k N/8 (original)", old), ("k N/16 (fix)", new))):
        d = df[(df["compression"] == level) & (df["rs_native_detected_eps"] == 1)]
        for j, c in enumerate(cats):
            ax = axes[i, j]
            x = d[d["category"] == c]["d_ratio"]
            for k in range(1, 16):
                ax.axvline(k / 16, color=MUTED if k % 2 else INK_2, lw=0.4, ls=":" if k % 2 else "-", alpha=0.6)
            ax.hist(x, bins=bins, color=CATEGORY_COLORS[c])
            ax.set_title(f"{SHORT[c]} - {lab}\n{len(x)} detected crops", fontsize=8)
            ax.grid(False)
            if i == 1:
                ax.set_xlabel("d*/N")
    fig.suptitle(f"Where detections fall, {level} native crops (dotted: odd k/16, solid: k/8)", fontsize=9, color=INK_2)
    fig.tight_layout()
    return save(fig, out)


def plot_rates(det: pd.DataFrame, out: Path) -> Path:
    import matplotlib.pyplot as plt
    apply_style()
    levels = sorted(det["level"].unique())
    cats = ordered_categories(det["category"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(3.2 * len(levels), 2.8), sharey=True, squeeze=False)
    for j, lv in enumerate(levels):
        ax = axes[0, j]
        for i, c in enumerate(cats):
            for k, (setting, hatch, dx) in enumerate((("before", None, -0.18), ("after", "//", 0.18))):
                r = det[(det["level"] == lv) & (det["category"] == c) & (det["setting"] == setting)]
                if not len(r):
                    continue
                r = r.iloc[0]
                ax.bar(i + dx, r["rate_eps"], width=0.36, color=CATEGORY_COLORS[c], hatch=hatch,
                       alpha=1.0 if k else 0.55, edgecolor="white")
                ax.plot([i + dx] * 2, [r["rate_eps_lo"], r["rate_eps_hi"]], color=INK_2, lw=0.8)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([SHORT[c] for c in cats])
        ax.set_title(lv, fontweight="bold")
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("share of crops detected (epsilon = 1)")
    fig.suptitle("Detection rate before (light, k N/8) and after (hatched, k N/16) the fix; Wilson 95% CI",
                 fontsize=9, color=INK_2)
    fig.tight_layout()
    return save(fig, out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", required=True, help="main50 | compression50")
    ap.add_argument("--old-root", default="/share1/saloni.goyal/dip_ffpp/outputs", help="parent of <study>/")
    ap.add_argument("--new-root", required=True, help="directory holding resampling_grid16/, evaluation_grid16/, ...")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    old_dir, new_dir, out = Path(a.old_root) / a.study, Path(a.new_root).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(old_dir / "resampling" / "features.parquet")
    new = pd.read_parquet(new_dir / "resampling_grid16" / "features.parquet")
    det = pd.concat([detection_table(old, "before"), detection_table(new, "after")], ignore_index=True)
    det.to_csv(out / "detection.csv", index=False)
    ctl = pd.concat([control_table(old, "before"), control_table(new, "after")], ignore_index=True)
    if len(ctl):
        ctl.to_csv(out / "control.csv", index=False)
    eff = pd.concat([effects_table(old_dir / "evaluation", "before"),
                     effects_table(new_dir / "evaluation_grid16", "after")], ignore_index=True)
    if len(eff):
        eff.to_csv(out / "effects.csv", index=False)
    comb = pd.concat([combination_table(old_dir / "combination", "before"),
                      combination_table(new_dir / "combination_grid16", "after")], ignore_index=True)
    if len(comb):
        comb.to_csv(out / "combination.csv", index=False)
    pk_old = pd.concat([old.reset_index(drop=True), decision_peak(old).reset_index(drop=True)], axis=1)
    pk_new = pd.concat([new.reset_index(drop=True), decision_peak(new).reset_index(drop=True)], axis=1)
    for df in (pk_old, pk_new):
        df["category"] = np.where(df["role"] == "original", "original", df["method"])
    plot_d_ratio(pk_old, pk_new, "c0", out / "d_ratio.png")
    plot_rates(det, out / "rates.png")
    pd.set_option("display.width", 250)
    print(det.round(3).to_string(index=False))
    for name, t in (("control", ctl), ("effects", eff), ("combination", comb)):
        if len(t):
            print(f"\n{name}\n{t.round(3).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
