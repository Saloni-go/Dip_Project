#!/usr/bin/env python
"""Write reports/part2_compression_cv.md (Section II.18, extends II.6 and II.13) from a saved compression_cv run.
Every number in the section is read from the run's result tables; figures are copied to
reports/figures/compression50/compression_cv/.

    python reports/build_compression_cv_section.py --run outputs/compression50/compression_cv/runs/v1 \
        --figures visualizations/compression50/compression_cv/v1 \
        [--grid16-run outputs/compression50/compression_cv/runs/v1_grid16]
The interpretive paragraph goes in reports/part2_compression_cv_discussion.md (appended if present).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
TASKS = METHODS + ["any"]
FAMS = ["wavelet", "spatial", "colour", "resampling"]
LEVELS = ["c0", "c23", "c40"]
TNAME = {**{m: m for m in METHODS}, "any": "Real vs any fake"}
FIG_REL = "figures/compression50/compression_cv"
FIGS = ["auc_by_level_frame_auc.png", "auc_by_level_video_auc.png", "transfer_lr_frame_auc.png",
        "transfer_gbm_frame_auc.png", "transfer_lr_video_auc.png", "contribution_by_level.png", "retention_scatter.png"]


def f2(x, d=2):
    return "-" if x is None or pd.isna(x) else f"{x:.{d}f}"


def sg(x, d=3):
    return "-" if x is None or pd.isna(x) else f"{x:+.{d}f}"


def pct(x):
    return "-" if x is None or pd.isna(x) else f"{x:.0%}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _read(rd: Path, name: str) -> pd.DataFrame:
    p = rd / name
    return pd.read_csv(p) if p.is_file() and p.stat().st_size > 1 else pd.DataFrame()


class Run:
    def __init__(self, rd: Path):
        self.rd = rd
        self.cfg = json.loads((rd / "config.json").read_text())
        self.asm = json.loads((rd / "assembly.json").read_text())
        self.w = _read(rd, "within_level.csv")
        self.tr = _read(rd, "transfer.csv")
        self.bs = _read(rd, "bootstrap.csv")
        self.null = _read(rd, "null_summary.csv")
        self.lofo = _read(rd, "lofo_by_level.csv")
        self.ig = _read(rd, "importance_groups.csv")
        self.contrib = _read(rd, "contribution_by_level.csv")
        self.cmp = _read(rd, "retention_comparison.csv")
        self.corr = _read(rd, "retention_correlation.csv")
        self.stat = _read(rd, "statistical_cells.csv")
        self.sb = _read(rd, "single_best.csv")

    def within(self, task, fset, model, level, metric="frame_auc"):
        d = self.w[(self.w["task"] == task) & (self.w["fset"] == fset) & (self.w["model"] == model) & (self.w["level"] == level)]
        return (d[f"{metric}_mean"].iloc[0], d[f"{metric}_std"].iloc[0]) if len(d) else (np.nan, np.nan)

    def transfer(self, task, tl, L, fset="all", model="lr", metric="frame_auc"):
        d = self.tr[(self.tr["task"] == task) & (self.tr["train_level"] == tl) & (self.tr["test_level"] == L)
                    & (self.tr["fset"] == fset) & (self.tr["model"] == model)]
        return d[f"{metric}_mean"].iloc[0] if len(d) else np.nan

    def boot(self, task, L, name, unit="frame"):
        if self.bs.empty:
            return None
        d = self.bs[(self.bs["task"] == task) & (self.bs["test_level"] == L) & (self.bs["name"] == name) & (self.bs["unit"] == unit)]
        return d.iloc[0] if len(d) else None

    def nul(self, task, tl, L, metric="frame_auc", model="lr"):
        if self.null.empty:
            return None
        d = self.null[(self.null["task"] == task) & (self.null["train_level"] == tl) & (self.null["test_level"] == L)
                      & (self.null["metric"] == metric) & (self.null["model"] == model)]
        return d.iloc[0] if len(d) else None


def ci(b):
    return "" if b is None else f" [{b['ci_low']:.2f}, {b['ci_high']:.2f}]"


def diff_ci(b):
    return "-" if b is None else f"{b['estimate']:+.2f} [{b['ci_low']:+.2f}, {b['ci_high']:+.2f}]"


def build(r: Run, figdir: Path | None, g16: Run | None) -> str:
    cfg, asm = r.cfg, r.asm
    nseeds, levels = len(cfg["seeds"]), [lv for lv in LEVELS if lv in cfg["levels"]]
    has = lambda f: figdir is not None and (figdir / f).is_file()
    L = []
    L.append("### II.18 Compression analysis with the repeated-CV combination framework (extends II.6 and II.13)\n")
    L.append("Section II.6 measured, feature by feature, how much of each real-vs-fake difference survives H.264 "
             "compression; Section II.13 combined the families within and across levels with a first evaluation "
             "framework. Here the stricter framework of Section II.17 (same models, folds and settings) is rerun on the "
             "compression study, to ask (1) how well the combined models do at each level separately, (2) whether a "
             "model trained at one level works at another, and (3) which families keep their predictive contribution "
             "as compression gets heavier, and whether that matches the statistical signal retention of II.6. "
             "Like II.13 and II.17, this goes beyond the project's original no-classifier scope; the models measure "
             "joint information, they are not proposed detectors.\n")
    n_lv = asm["n_crops_per_level"]
    lv_txt = ", ".join(f"{lv} {n_lv.get(lv, 0):,}" for lv in levels)
    fam_txt = ", ".join(f"{f} {asm['features_per_family'].get(f, 0)}" for f in FAMS)
    rs_dir = Path(asm["tables"]["resampling"]["path"]).parent.name if "resampling" in asm["tables"] else ""
    L.append(f"Data. The existing compression-study features (no new extraction): {asm['n_crops']:,} crops "
             f"({lv_txt}; identical crops at every level, "
             f"{asm['crops_not_at_all_levels']} crops missing at some level and dropped), {asm['n_features']:,} features "
             f"({fam_txt}) after the II.17 exclusions and "
             f"{len(asm['constant_dropped'])} features constant over all levels. One feature set for all levels, so a "
             f"model fitted at one level can score another."
             + (f" Resampling features: {rs_dir}." if rs_dir else "") + "\n")
    tl_all = cfg.get("train_levels", [])
    L.append(f"Evaluation. {cfg['n_splits']}-fold CV grouped by official split pair ({asm['grouping']['n_groups']} "
             f"groups), repeated with {nseeds} seeds (the same fold assignment as II.17 for the same seed). A held-out "
             f"split pair is held out at every level at once, so a model never sees any copy (c0, c23 or c40) of a test "
             f"identity; the leakage audit between the training crops and the test crops of all levels was zero for "
             f"every split. For each training level ({', '.join(tl_all)}; mixed = all levels pooled) every model is "
             f"fitted once per fold and scores the held-out crops at every level: test level = training level gives "
             f"the within-level result, any other test level the cross-compression transfer. Models: L2 logistic "
             f"regression (LR, penalty by grouped inner CV over {cfg['lr']['c_grid']}) and gradient boosting (GBM, fixed "
             f"settings), on each family alone, all four, and all four minus one family; best single feature chosen "
             f"inside the training folds. Values: mean over seeds (+- SD); 95% intervals [in brackets] from "
             f"{cfg.get('bootstrap', {}).get('n_boot', 0)} cluster-bootstrap resamples of split pairs on the "
             f"seed-averaged scores; label-permutation null ({cfg['null']['n_permutations']} permutations per training "
             f"level and task, video labels permuted within split pairs at the training level, full procedure rerun; "
             f"the null models also score the other levels, which gives a null for transfer).\n")

    if (R / FIG_REL / "design.png").is_file():  # reports/make_cv_figures.py
        L.append('![Cross-compression design. Left: the test split pairs of a fold are held out at every level at once, so no copy of a test identity is seen in training. Right: each fit (training level c0, c23, c40 or all three pooled) scores the held-out pairs at every level; diagonal = within level, off-diagonal = transfer.](figures/compression50/compression_cv/design.png)' + "\n")
    # ---- 1. within level
    rows = []
    for t in TASKS:
        for lv in levels:
            sb = r.within(t, "single_best", "single", lv)
            a = r.within(t, "all", "lr", lv)
            g = r.within(t, "all", "gbm", lv)
            fam = [(f, r.within(t, f, "lr", lv)[0]) for f in FAMS]
            fam = [x for x in fam if pd.notna(x[1])]
            bf = max(fam, key=lambda x: x[1]) if fam else ("-", np.nan)
            n = r.nul(t, lv, lv)
            rows.append([TNAME[t] if lv == levels[0] else "", lv, f2(sb[0]),
                         f"{bf[0]} {f2(bf[1])}", f"{f2(a[0])}{'' if pd.isna(a[1]) else ' +- ' + f2(a[1])}{ci(r.boot(t, lv, 'within:all:lr'))}",
                         f"{f2(g[0])}", f2(r.within(t, 'all', 'lr', lv, 'video_auc')[0]),
                         "-" if n is None else f"{n['null_q95']:.2f} (p = {n['p_empirical']:.3f})"])
    L.append("**1. Within each level.** Held-out frame AUC (own task), training and test crops at the same level:\n")
    L.append(table(["Task", "Level", "Best single", "Best family alone (LR)", "All four LR [95% CI]", "All four GBM",
                    "All four LR, video AUC", "Null 95th pct. (p)"], rows))
    L.append("")
    rows = []
    for t in TASKS:
        r_ = [TNAME[t]]
        for lv in levels:
            b = r.boot(t, lv, "within:all:lr - within:single_best:single")
            r_.append(diff_ci(b))
        rows.append(r_)
    if not r.bs.empty:
        L.append("Gain of combining (all four LR minus best single feature, frame AUC, 95% cluster-bootstrap interval):\n")
        L.append(table(["Task"] + levels, rows))
        L.append("")
    if has("auc_by_level_frame_auc.png"):
        L.append(f"![Within-level held-out frame AUC against compression level: each family alone (thin), best single "
                 f"feature (dashed), all four families (LR blue, GBM black); bars = SD over seeds; shaded = below the 95th "
                 f"percentile of the permutation null.]({FIG_REL}/auc_by_level_frame_auc.png)\n")
    if has("auc_by_level_video_auc.png"):
        L.append('![The same at video level (mean crop score per video).](figures/compression50/compression_cv/auc_by_level_video_auc.png)' + "\n")

    # ---- 2. transfer
    pairs = [("c0", "c23"), ("c0", "c40"), ("c23", "c0"), ("c40", "c0"), ("c23", "c40"), ("c40", "c23")]
    pairs = [p for p in pairs if p[0] in levels and p[1] in levels]
    rows = []
    for t in TASKS:
        rr = [TNAME[t]]
        for a, b in pairs:
            n = r.nul(t, a, b)
            star = "" if n is None or n["p_empirical"] > 0.05 else "*"
            rr.append(f"{f2(r.transfer(t, a, b))}{star} (within {f2(r.within(t, 'all', 'lr', b)[0])})")
        rows.append(rr)
    L.append("**2. Across levels.** Frame AUC of the four-family LR trained at one level and tested on the held-out "
             "split pairs at another (in brackets: the model trained at the test level itself; * = above all transfer-null "
             "values, p <= 0.05):\n")
    L.append(table(["Task"] + [f"{a} -> {b}" for a, b in pairs], rows))
    L.append("")
    rows = []
    for t in TASKS:
        rr = [TNAME[t]]
        for lv in levels:
            rr.append(f"{f2(r.transfer(t, 'mixed', lv))} / {f2(r.within(t, 'all', 'lr', lv)[0])}")
        rr.append(f"{f2(r.transfer(t, 'mixed', 'c0', 'all', 'gbm'))} / {f2(r.transfer(t, 'mixed', 'c40', 'all', 'gbm'))}")
        rows.append(rr)
    if "mixed" in tl_all:
        L.append("Training on all three levels pooled (mixed) versus training at the test level (LR frame AUC, mixed / "
                 "within; last column GBM mixed at c0 / c40):\n")
        L.append(table(["Task"] + [f"test {lv}" for lv in levels] + ["GBM mixed c0 / c40"], rows))
        L.append("")
    if not r.bs.empty:
        rows = []
        for t in TASKS:
            rr = [TNAME[t]]
            for a, b in [("c0", "c40"), ("c0", "c23"), ("c40", "c0"), ("mixed", "c0"), ("mixed", "c40")]:
                rr.append(diff_ci(r.boot(t, b, f"within:all:lr - from_{a}:all:lr")))
            rows.append(rr)
        L.append("Loss from applying a model at a level it was not trained on: within-level AUC minus transfer AUC at "
                 "the test level (LR, frame AUC, 95% cluster-bootstrap interval; > 0 = the level's own model is better):\n")
        L.append(table(["Task", "c0 model at c40", "c0 model at c23", "c40 model at c0", "mixed at c0", "mixed at c40"], rows))
        L.append("")
    if (R / FIG_REL / "key_contrasts.png").is_file():  # reports/make_cv_figures.py
        L.append("![The two contrasts in one view: (a) the gain of combining all four families over the best single feature shrinks towards zero at c23 / c40 except for Deepfakes; (b) a model trained at c40 loses most when applied at c0, a c0 model loses little at c40, and the pooled (mixed) model matches the level's own model at c40 but not at c0. Bars = 95% cluster-bootstrap intervals.](figures/compression50/compression_cv/key_contrasts.png)" + "\n")
    if has("transfer_lr_frame_auc.png"):
        L.append(f"![Cross-compression transfer of the four-family LR: rows = training level (mixed = all levels), "
                 f"columns = test level (held-out split pairs); bold = within level.]({FIG_REL}/transfer_lr_frame_auc.png)\n")
    if has("transfer_gbm_frame_auc.png"):
        L.append(f"![The same for gradient boosting.]({FIG_REL}/transfer_gbm_frame_auc.png)\n")

    # ---- 3. contribution by family and level
    c = r.contrib
    if len(c):
        rows = []
        for m in TASKS:
            for f in FAMS:
                d = c[(c["method"] == m) & (c["family"] == f)].set_index("level").reindex(levels)
                rows.append([TNAME[m] if f == FAMS[0] else "", f,
                             " / ".join(f2(x) for x in d["alone_lr"]),
                             " / ".join(sg(x) for x in d.get("lofo_lr", pd.Series(np.nan, index=d.index))),
                             " / ".join(sg(x) for x in d.get("perm_lr", pd.Series(np.nan, index=d.index))),
                             " / ".join(sg(x) for x in d.get("perm_gbm", pd.Series(np.nan, index=d.index)))])
        L.append(f"**3. Which families keep their contribution.** Per family and level ({' / '.join(levels)}): frame AUC "
                 "of the family alone (LR), leave-one-family-out drop (all four minus all but the family, LR; > 0 = "
                 "information no other family carries) and grouped permutation importance (frame AUC lost when the "
                 "family's columns are permuted jointly in held-out crops, LR and GBM):\n")
        L.append(table(["Task", "Family", "Alone (LR)", "LOFO drop (LR)", "Perm. importance (LR)", "Perm. importance (GBM)"], rows))
        L.append("")
        if has("contribution_by_level.png"):
            L.append(f"![Predictive contribution of each family within each level: family alone (AUC - 0.5), "
                     f"leave-one-family-out drop and permutation importance (LR).]({FIG_REL}/contribution_by_level.png)\n")

    # ---- statistical vs predictive retention
    if len(r.cmp) and "stat_retention" in r.cmp:
        rows = []
        for lv in [x for x in levels if x != "c0"]:
            for m in METHODS:
                for f in FAMS:
                    d = r.cmp[(r.cmp["method"] == m) & (r.cmp["family"] == f) & (r.cmp["level"] == lv)]
                    if d.empty:
                        continue
                    d = d.iloc[0]
                    n_ref = d.get("n_supported_ref")
                    rows.append([lv if (m, f) == (METHODS[0], FAMS[0]) else "", m if f == FAMS[0] else "", f,
                                 "-" if pd.isna(n_ref) else f"{int(d['n_retained'])} / {int(n_ref)} ({pct(d['stat_retention'])})",
                                 f2(d.get("dav_ratio_vs_ref")), pct(d.get("pred_retention_alone")),
                                 pct(d.get("pred_retention_lofo_lr")), pct(d.get("pred_retention_perm_lr")), d["agreement"]])
        L.append("Statistical versus predictive retention, relative to c0. Statistical (II.6): c0-supported differences "
                 "that are retained at the level (stable or changed values, same sign, effect >= half) and the ratio of "
                 "median |d_av| of supported features; predictive (this section): (AUC_level - 0.5) / (AUC_c0 - 0.5) of "
                 "the family alone, and the same ratio for its LOFO drop and permutation importance (only where the c0 "
                 f"value is above a small floor). Agreement uses {r.cfg.get('statistics', {}).get('keep_min', 0.5)} for both:\n")
        L.append(table(["Level", "Method", "Family", "Retained / supported at c0 (II.6)", "abs. d_av ratio",
                        "Predictive retention (alone)", "(LOFO)", "(perm.)", "Agreement"], rows))
        L.append("")
        a = r.cmp[r.cmp["family"].isin(FAMS)].groupby(["level", "agreement"]).size().unstack(fill_value=0)
        L.append("Agreement counts (method x family cells): " + "; ".join(
            f"{lv}: " + ", ".join(f"{k} {int(v)}" for k, v in a.loc[lv].items() if v) for lv in a.index) + ".\n")
        if len(r.corr):
            rows = [[x["kind"].replace("_", " "), x["level"], x["x"], x["y"], int(x["n_cells"]), f"{x['spearman']:+.2f}",
                     f"{x['p']:.3f}"] for x in r.corr.to_dict("records")]
            L.append("Spearman correlations over method x family cells (retention: across the two notions of retention at "
                     "a level; cross-section: statistics at a level against the family's predictive value at the same "
                     "level; 16 cells, descriptive):\n")
            L.append(table(["Kind", "Level", "Statistic", "Predictive", "Cells", "rho", "p"], rows))
            L.append("")
        if has("retention_scatter.png"):
            L.append(f"![Statistical retention (share of c0-supported differences retained, II.6) against predictive "
                     f"retention of the family alone, per method (marker) and family (colour).]({FIG_REL}/retention_scatter.png)\n")

    # ---- 4. grid16
    if g16 is not None:
        rows = []
        for t in TASKS:
            rr = [TNAME[t]]
            for lv in levels:
                rr.append(f"{f2(r.within(t, 'resampling', 'lr', lv)[0])} -> {f2(g16.within(t, 'resampling', 'lr', lv)[0])}")
            for lv in levels:
                rr.append(f"{f2(r.within(t, 'all', 'lr', lv)[0])} -> {f2(g16.within(t, 'all', 'lr', lv)[0])}")
            rows.append(rr)
        L.append("**4. With the H.264 grid fix (Section II.14).** The same analysis with the k N/16-suppressed resampling "
                 "features (run " + g16.cfg["run_name"] + "), frame AUC before -> after the fix:\n")
        L.append(table(["Task"] + [f"Resampling alone {lv}" for lv in levels] + [f"All four LR {lv}" for lv in levels], rows))
        L.append("")
        if len(r.lofo) and len(g16.lofo):
            rows = []
            for t in TASKS:
                rr = [TNAME[t]]
                for lv in levels:
                    def lofo_rs(run):
                        d = run.lofo[(run.lofo["task"] == t) & (run.lofo["level"] == lv) & (run.lofo["family"] == "resampling")
                                     & (run.lofo["model"] == "lr") & (run.lofo["metric"] == "frame_auc")]["drop_without_mean"]
                        return d.iloc[0] if len(d) else np.nan
                    rr.append(f"{sg(lofo_rs(r))} -> {sg(lofo_rs(g16))}")
                rows.append(rr)
            L.append("Leave-one-family-out drop of the resampling family (LR, frame AUC), before -> after the fix:\n")
            L.append(table(["Task"] + levels, rows))
            L.append("")

    # ---- summary of the numbers
    L.append("Summary of the numbers:\n")
    for t in TASKS:
        w = [r.within(t, "all", "lr", lv)[0] for lv in levels]
        s = [r.within(t, "single_best", "single", lv)[0] for lv in levels]
        L.append(f"- {TNAME[t]}: four families LR {' / '.join(f2(x) for x in w)} vs best single "
                 f"{' / '.join(f2(x) for x in s)} ({' / '.join(levels)}); c0 model at c40 {f2(r.transfer(t, 'c0', 'c40'))}, "
                 f"c40 model at c0 {f2(r.transfer(t, 'c40', 'c0'))}"
                 + (f", mixed at c0 / c40 {f2(r.transfer(t, 'mixed', 'c0'))} / {f2(r.transfer(t, 'mixed', 'c40'))}" if "mixed" in tl_all else "")
                 + ".")
    L.append("\n<!-- DISCUSSION: written after inspecting the run (see reports/part2_compression_cv_discussion.md) -->\n")
    disc = R / "part2_compression_cv_discussion.md"
    if disc.is_file():
        L.append(disc.read_text())
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--figures")
    ap.add_argument("--grid16-run", help="run of configs/compression_cv_grid16.yaml (item 4), optional")
    ap.add_argument("--out", default=str(R / "part2_compression_cv.md"), help="markdown to write (figures go next to it)")
    a = ap.parse_args()
    out = Path(a.out)
    figdir = Path(a.figures) if a.figures else None
    if figdir and figdir.is_dir():
        dst = out.parent / FIG_REL
        dst.mkdir(parents=True, exist_ok=True)
        for f in FIGS:
            if (figdir / f).is_file():
                shutil.copy2(figdir / f, dst / f)
    g16 = Run(Path(a.grid16_run)) if a.grid16_run else None
    md = build(Run(Path(a.run)), figdir, g16)
    out.write_text(md)
    print(f"wrote {out} ({len(md.split())} words)")


if __name__ == "__main__":
    main()
