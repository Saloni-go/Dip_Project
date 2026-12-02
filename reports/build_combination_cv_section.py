#!/usr/bin/env python
"""Write reports/part2_combination_cv.md (Section II.17) from a saved combination run - every number in the
section is read from the run's result tables; figures are copied to reports/figures/combination_cv/.

    python reports/build_combination_cv_section.py --run outputs/main50/combination_cv/runs/v1 \
        --figures visualizations/main50/combination_cv/v1
Then `python reports/assemble_final.py` inserts the section after II.12.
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
TNAME = {**{m: m for m in METHODS}, "any": "Any fake (all four)"}


def own(df):
    return df[df["eval_set"] == np.where(df["task"] == "any", "any", "matched:" + df["task"])]


def ms(m, s, d=2):
    return "-" if pd.isna(m) else (f"{m:.{d}f} +- {s:.{d}f}" if pd.notna(s) else f"{m:.{d}f}")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build(rd: Path, figdir: Path | None) -> str:
    s = pd.read_csv(rd / "metrics_summary.csv")
    o = own(s)
    cfg = json.loads((rd / "config.json").read_text())
    asm = json.loads((rd / "assembly.json").read_text())
    null = pd.read_csv(rd / "null_summary.csv") if (rd / "null_summary.csv").is_file() else pd.DataFrame()
    lofo = pd.read_csv(rd / "lofo.csv")
    sb = pd.read_csv(rd / "single_best.csv")
    agr = pd.read_csv(rd / "stats_agreement.csv") if (rd / "stats_agreement.csv").is_file() else pd.DataFrame()
    agf = pd.read_csv(rd / "stats_agreement_features.csv") if (rd / "stats_agreement_features.csv").is_file() else pd.DataFrame()
    cf = pd.read_csv(rd / "coef_features.csv") if (rd / "coef_features.csv").is_file() else pd.DataFrame()
    nseeds = len(cfg["seeds"])

    def g(task, fset, model, col):
        r = o[(o["task"] == task) & (o["fset"] == fset) & (o["model"] == model)]
        return (r[f"{col}_mean"].iloc[0], r[f"{col}_std"].iloc[0]) if len(r) else (np.nan, np.nan)

    def nul(task, model, metric):
        r = null[(null["task"] == task) & (null["model"] == model) & (null["metric"] == metric)] if len(null) else []
        return r.iloc[0] if len(r) else None

    L = []
    L.append("### II.17 Combining features: a classifier experiment (beyond the original scope)\n")
    L.append("Scope note. The proposal and Sections II.1-II.12 deliberately measured properties without training a "
             "classifier. This section goes beyond that scope to answer the question left open in II.11 - do "
             "individually weak features become useful when combined? It is an addition, not part of the original "
             "plan, and should be read (and, if necessary, cleared with the instructor) as such.\n")
    L.append(f"Data and models. The existing main-study crop features are used unchanged (no new extraction): the four "
             f"branch tables joined on sample_id give {asm['n_crops']:,} crops and {asm['n_features']:,} features "
             f"after removing identifier/bookkeeping columns, the 224-crop positive control and "
             f"{len(asm['constant_dropped'])} constant features. Two models: L2 logistic regression (median imputation "
             f"and standardisation fitted in each training fold; penalty chosen by grouped inner CV over "
             f"{cfg['lr']['c_grid']}) and gradient boosting (histogram GBM with fixed, pre-specified settings, to allow "
             f"interactions). Both use balanced class weights. Models are trained on crops.\n")
    L.append(f"Leak-free evaluation. A fake a_b carries the face of b, so folds are grouped by the official split pair "
             f"{{a, b}} ({asm['grouping']['n_groups']} groups), never by frame or by video; every split was audited for "
             f"group, video, target and face-identity overlap (all zero). {cfg['n_splits']}-fold grouped CV was repeated "
             f"with {nseeds} seeds (values below: mean +- SD over seeds). The best single feature is chosen inside each "
             f"training fold - unlike the 0.71 of II.11, which was selected on all data. A label-permutation null "
             f"(video labels permuted within split pairs, the full procedure rerun) shows chance level empirically. "
             f"Per-method tasks compare a method's fakes with the originals of the same targets; 'any fake' uses all "
             f"originals against all fakes. Video AUC = AUC of the mean crop score per video; paired AUC = share of "
             f"matched pairs in which the fake scores higher than its own original (needs the original, so an upper "
             f"bound on a reference-free detector).\n")
    if (R / "figures/combination_cv/design.png").is_file():  # reports/make_cv_figures.py
        L.append('![Evaluation protocol of the combination experiment: features of the four branches, folds grouped by official split pair, every fitted step (imputation, scaling, penalty, best single feature) inside the training folds, held-out scores at three units, model reliance, and a label-permutation null that reruns the whole procedure.](figures/combination_cv/design.png)' + "\n")

    rows = []
    for t in TASKS:
        fa = [(f, g(t, f, "lr", "video_auc")[0]) for f in FAMS]
        bf = max(fa, key=lambda x: -1 if pd.isna(x[1]) else x[1])
        n = nul(t, "lr", "video_auc")
        rows.append([TNAME[t], ms(*g(t, "single_best", "single", "frame_auc")), ms(*g(t, "single_best", "single", "video_auc")),
                     f"{bf[0]} {bf[1]:.2f}", ms(*g(t, "all", "lr", "frame_auc")), ms(*g(t, "all", "lr", "video_auc")),
                     ms(*g(t, "all", "gbm", "video_auc")),
                     "-" if n is None else f"{n['null_mean']:.2f} / {n['null_q95']:.2f} (p = {n['p_empirical']:.3f})"])
    L.append("Held-out discrimination (own task):\n")
    L.append(table(["Task", "Best single, frame", "Best single, video", "Best family alone (LR, video)",
                    "All four LR, frame", "All four LR, video", "All four GBM, video", "Null LR video: mean / 95% (p)"], rows))
    L.append("")
    if figdir and (figdir / "auc_overview_video_auc.png").is_file():
        L.append("![Video-level held-out AUC per feature set and model (mean +- SD over seeds); the shaded region is below the "
                 "95th percentile of the label-permutation null.](figures/combination_cv/auc_overview_video_auc.png)\n")
    if figdir and (figdir / "null_video_auc.png").is_file():
        L.append('![Label-permutation null (video labels permuted within split pairs, full procedure rerun) against the observed video AUC of the four-family models, per task.](figures/combination_cv/null_video_auc.png)' + "\n")

    rows = []
    for t in TASKS:
        rows.append([TNAME[t], ms(*g(t, "single_best", "single", "paired_auc")), ms(*g(t, "all", "lr", "paired_auc")),
                     ms(*g(t, "all", "lr", "paired_video_auc")), ms(*g(t, "all", "gbm", "paired_auc"))])
    L.append("Paired AUC (fake vs its own original):\n")
    L.append(table(["Task", "Best single, frames", "All four LR, frames", "All four LR, videos", "All four GBM, frames"], rows))
    L.append("")
    if figdir and (figdir / "auc_kinds_lr.png").is_file():
        L.append("![Four-family LR at three units of evaluation: one crop (frame), the mean of a video's crops (video), and against the fake's own original (paired frames / videos); bars = SD over seeds.](figures/combination_cv/auc_kinds_lr.png)" + "\n")

    # leave-one-family-out
    rows = []
    for t in TASKS:
        r = [TNAME[t]]
        for f in FAMS:
            d = lofo[(lofo["task"] == t) & (lofo["family"] == f) & (lofo["metric"] == "video_auc")]
            a = d[d["model"] == "lr"]["drop_without_mean"]
            b = d[d["model"] == "gbm"]["drop_without_mean"]
            r.append(f"{a.iloc[0]:+.3f} / {b.iloc[0]:+.3f}" if len(a) and len(b) else "-")
        rows.append(r)
    L.append("Leave-one-family-out: video AUC lost when a family is removed from the four-family model (LR / GBM; "
             "> 0 = the family adds information the others do not carry):\n")
    L.append(table(["Task"] + FAMS, rows))
    L.append("")
    if figdir and (figdir / "lofo_video_auc.png").is_file():
        L.append("![Leave-one-family-out contribution per task and model.](figures/combination_cv/lofo_video_auc.png)\n")

    # transfer
    tr = s[(s["fset"] == "all") & (s["model"] == "lr")]
    rows = []
    for t in TASKS:
        r = [f"trained on {TNAME[t]}"]
        for m in METHODS:
            d = tr[(tr["task"] == t) & (tr["eval_set"] == f"matched:{m}")]["video_auc_mean"]
            r.append(f"{d.iloc[0]:.2f}" if len(d) else "-")
        rows.append(r)
    L.append("Cross-method transfer (all four families, LR, video AUC on unseen split pairs; diagonal = own method):\n")
    L.append(table(["Model"] + [f"test {m}" for m in METHODS], rows))
    L.append("")
    if figdir and (figdir / "transfer_lr.png").is_file():
        L.append("![Cross-method transfer matrix (LR).](figures/combination_cv/transfer_lr.png)\n")

    # single best
    rows = []
    for t in TASKS:
        d = sb[sb["task"] == t].sort_values("times_chosen", ascending=False)
        if d.empty:
            continue
        top = d.iloc[0]
        rows.append([TNAME[t], f"{top['feature_name']} ({top['family']})", f"{top['share_of_folds']:.0%}",
                     f"{d['feature_name'].nunique()}", f"{(d['train_auc_mean'] - 0.5).abs().max() + 0.5:.2f}",
                     f"{top['heldout_frame_auc']:.2f}"])
    L.append("Best single feature chosen inside the training folds (training-fold AUC is optimistic, held-out is not):\n")
    L.append(table(["Task", "Most often chosen", "Share of folds", "Distinct features chosen", "Training-fold AUC (max)",
                    "Held-out frame AUC"], rows))
    L.append("")

    # interpretation / agreement
    if len(agr):
        rows = []
        for t in METHODS:
            for f in FAMS:
                d = agr[(agr["task"] == t) & (agr["family"] == f)]
                if d.empty:
                    continue
                d = d.iloc[0]
                rows.append([t, f, int(d.get("n_supported", np.nan)) if pd.notna(d.get("n_supported")) else "-",
                             f"{d.get('drop_without_mean_lr', np.nan):+.3f}",
                             f"{d.get('perm_importance_video_lr', np.nan):+.3f}",
                             f"{d.get('perm_importance_video_gbm', np.nan):+.3f}",
                             f"{d.get('lr_share_abs_coef', np.nan):.0%}" if pd.notna(d.get("lr_share_abs_coef")) else "-"])
        L.append("What the models rely on, next to the statistics of II.3 (supported features per family and method):\n")
        L.append(table(["Method", "Family", "Supported features (II.3)", "LOFO drop (LR)", "Permutation importance (LR)",
                        "Permutation importance (GBM)", "Share of abs. LR coefficients"], rows))
        L.append("")
    if len(agf):
        rows = [[r["task"], f"{r['spearman_abscoef_vs_abs_dav']:.2f}", f"{r['spearman_abscoef_vs_abs_auc_dev']:.2f}",
                 f"{r['top20_coef_share_supported']:.0%}", f"{r['all_share_supported']:.0%}"] for r in agf.to_dict("records")]
        L.append("Feature level: Spearman correlation of the mean |standardised LR coefficient| with the report's |d_av| "
                 "and |unpaired AUC - 0.5|, and how many of the 20 largest coefficients are 'supported' features:\n")
        L.append(table(["Method", "rho(abs. coef., abs. d_av)", "rho(abs. coef., abs. AUC deviation)", "Top-20 supported", "All supported"], rows))
        L.append("")
    if len(cf):
        rows = []
        for t in TASKS:
            d = cf[cf["task"] == t].head(5)
            rows.append([TNAME[t], "; ".join(f"{r.feature} ({r.coef_mean:+.2f})" for r in d.itertuples())])
        L.append("Largest standardised LR coefficients (mean over folds and seeds; sign = direction for 'fake'):\n")
        L.append(table(["Task", "Top 5 features"], rows))
        L.append("")
    if figdir and (figdir / "importance_family.png").is_file():
        L.append("![Grouped permutation importance of each family (held-out crops).](figures/combination_cv/importance_family.png)\n")

    # automatic summary sentences (numbers only; interpretation is written in the discussion paragraph)
    L.append("Summary of the numbers:\n")
    for t in TASKS:
        a, _ = g(t, "all", "lr", "video_auc")
        b, _ = g(t, "all", "gbm", "video_auc")
        c, _ = g(t, "single_best", "single", "video_auc")
        n = nul(t, "lr", "video_auc")
        nn = "" if n is None else f"; null 95th percentile {n['null_q95']:.2f}"
        L.append(f"- {TNAME[t]}: best single feature {c:.2f}, four families LR {a:.2f} / GBM {b:.2f} (video AUC){nn}.")
    L.append("\n<!-- DISCUSSION: written after inspecting the run (see reports/part2_combination_cv_discussion.md) -->\n")
    disc = R / "part2_combination_cv_discussion.md"
    if disc.is_file():
        L.append(disc.read_text())
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--figures")
    ap.add_argument("--out", default=str(R / "part2_combination_cv.md"), help="markdown to write (figures go next to it)")
    a = ap.parse_args()
    out = Path(a.out)
    figdir = Path(a.figures) if a.figures else None
    if figdir and figdir.is_dir():
        dst = out.parent / "figures" / "combination_cv"
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("auc_overview_video_auc.png", "auc_overview_frame_auc.png", "lofo_video_auc.png", "transfer_lr.png",
                  "importance_family.png", "null_video_auc.png", "auc_kinds_lr.png"):
            if (figdir / f).is_file():
                shutil.copy2(figdir / f, dst / f)
    md = build(Path(a.run), figdir)
    out.write_text(md)
    print(f"wrote {out} ({len(md.split())} words)")


if __name__ == "__main__":
    main()
