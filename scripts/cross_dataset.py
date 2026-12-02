#!/usr/bin/env python
"""Cross-dataset validation (report Section II.19): FaceForensics++ (compression study, H.264-fixed resampling)
vs Google/Jigsaw DeepFakeDetection (DFD, configs/dfd50.yaml), same features, same compression levels.

    python scripts/cross_dataset.py --ffpp-config configs/compression50_grid16.yaml --dfd-config configs/dfd50.yaml \
        --out outputs/dfd50/cross_dataset

1. Replication of the single-feature effects. For every FF++ method and level, the FF++ effects (d_av, video
   level) are compared with the DFD effects of the same feature at the same level: Spearman correlation over all
   features, and for the features SUPPORTED on FF++ the share with the same sign on DFD and the share also
   supported on DFD with the same sign.                                                   -> replication.csv
2. Transfer of the combined models. Models are fitted on ALL FF++ rows of a task and level (no folds needed: the
   test set is another dataset) and score every DFD crop of the same level; and the reverse (fitted on all DFD
   rows, scoring each FF++ task). Logistic regression on all features and on each family; best single feature
   (chosen on the training data). AUC (frame, video, paired) with a cluster bootstrap over the test set's split
   pairs (DFD: the two videos of one actor).                                              -> transfer.csv
   Reference: the within-dataset cross-fitted AUC of each side (combination/metrics.csv).  -> transfer_vs_within.csv
Features: those present (and not constant) in both datasets. No re-standardisation per dataset: the models see
DFD exactly as a deployed FF++ model would.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.combination.data import load_wide, task_masks  # noqa: E402
from ffpp_dip.combination.models import fit_model, score  # noqa: E402
from ffpp_dip.combination.pipeline import _boot, _metrics, comb_dir  # noqa: E402
from ffpp_dip.config import load_config, resolve_path  # noqa: E402
from ffpp_dip.evaluation.pipeline import run_dir  # noqa: E402
from ffpp_dip.utils.io import atomic_write_df, atomic_write_json, git_state  # noqa: E402

log = logging.getLogger("cross_dataset")
FF_TASKS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "any"]
DFD = "DeepFakeDetection"


def replication(ff: pd.DataFrame, dfd: pd.DataFrame) -> pd.DataFrame:
    cols = ["feature", "family", "compression", "d_av_video", "supported"]
    d = dfd[dfd["method"] == DFD][cols].rename(columns={"d_av_video": "d_dfd", "supported": "sup_dfd"})
    rows = []
    for (meth, lv), g in ff[cols + ["method"]].groupby(["method", "compression"], observed=True):
        m = g.rename(columns={"d_av_video": "d_ff", "supported": "sup_ff"}).merge(
            d.drop(columns="family"), on=["feature", "compression"], how="inner").dropna(subset=["d_ff", "d_dfd"])
        if not len(m):
            continue
        s = m[m["sup_ff"].astype(bool)]
        same = np.sign(s["d_ff"]) == np.sign(s["d_dfd"])
        both = same & s["sup_dfd"].astype(bool)
        sd = m[m["sup_dfd"].astype(bool)]
        rows.append({"ffpp_method": meth, "compression": lv, "n_features": len(m),
                     "spearman_d": m["d_ff"].corr(m["d_dfd"], method="spearman"),
                     "spearman_d_ffpp_supported": s["d_ff"].corr(s["d_dfd"], method="spearman") if len(s) > 2 else np.nan,
                     "n_supported_ffpp": len(s), "n_supported_dfd": len(sd),
                     "same_sign_share": float(same.mean()) if len(s) else np.nan,
                     "replicated_n": int(both.sum()), "replicated_share": float(both.mean()) if len(s) else np.nan,
                     "dfd_supported_same_sign_share": float((np.sign(sd["d_ff"]) == np.sign(sd["d_dfd"])).mean())
                     if len(sd) else np.nan})
    return pd.DataFrame(rows)


def replication_by_family(ff, dfd) -> pd.DataFrame:
    out = []
    for fam in sorted(set(ff["family"])):
        r = replication(ff[ff["family"] == fam], dfd[dfd["family"] == fam])
        out.append(r.assign(family=fam))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _fit_score(Xtr, ytr, gtr, Xte, model, cc, seed):
    m, info = fit_model(model, Xtr, ytr, gtr, cc, seed)
    return score(m, Xte), info


def transfer(train, test, fam_cols, cc, train_tasks, test_tasks, direction, jobs, n_boot, seed):
    all_cols = [c for cols in fam_cols.values() for c in cols]
    fsets = {"all": all_cols, **fam_cols}
    ytr_all = (train["role"] != "original").to_numpy()
    yte_all = (test["role"] != "original").to_numpy()
    mtr = task_masks(train, train_tasks)
    mte = task_masks(test, test_tasks)
    units = []
    for lv in sorted(set(train["compression"]) & set(test["compression"])):
        for t, mask in mtr.items():
            tr = np.where(mask & (train["compression"] == lv).to_numpy())[0]
            for fs, cols in fsets.items():
                for model in (["logreg", "best_single"] if fs == "all" else ["logreg"]):
                    units.append((lv, t, fs, model, tr, cols))
    log.info("%s: %d fits", direction, len(units))
    te_lv = {lv: np.where((test["compression"] == lv).to_numpy())[0] for lv in set(test["compression"])}
    res = Parallel(n_jobs=jobs, backend="loky", max_nbytes="1M")(
        delayed(_fit_score)(train[cols].to_numpy(np.float64)[tr], ytr_all[tr], train["group"].to_numpy()[tr],
                            test[cols].to_numpy(np.float64)[te_lv[lv]], model, cc, seed)
        for lv, t, fs, model, tr, cols in units)
    rows, preds = [], []
    ident = test[["sample_id", "video_id", "match_key", "group", "category"]].assign(y=yte_all)
    for (lv, t, fs, model, tr, cols), (s, info) in zip(units, res):
        idx = te_lv[lv]
        full = pd.Series(np.nan, index=np.arange(len(test)))
        full.iloc[idx] = s
        for tt, tmask in mte.items():
            sel = idx[tmask[idx]]
            sub = ident.iloc[sel].assign(score=full.iloc[sel].to_numpy())
            if sub["y"].nunique() < 2:
                continue
            r = {"direction": direction, "level": lv, "train_task": t, "test_task": tt, "feature_set": fs,
                 "model": model, **_metrics(sub), **_boot(sub, n_boot, seed), "n_train": len(tr),
                 "C": info.get("C"), "best_feature": cols[info["feature_index"]] if "feature_index" in info else None}
            rows.append(r)
            if fs == "all":
                preds.append(sub.assign(direction=direction, level=lv, train_task=t, test_task=tt, model=model))
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def within(cfg, side, tasks) -> pd.DataFrame:
    p = comb_dir(cfg) / "metrics.csv"
    if not p.is_file():
        log.warning("%s: %s missing", side, p)
        return pd.DataFrame()
    m = pd.read_csv(p)
    m = m[m["within_level"] & m["task"].isin(tasks)]
    return m[["train_level", "task", "feature_set", "model", "auc_frame_avgscore", "auc_frame_lo", "auc_frame_hi",
              "auc_video_avgscore"]].rename(columns={"train_level": "level"}).assign(dataset=side)


def plots(rep, rep_pairs, tr, wi, out):
    import matplotlib.pyplot as plt
    from ffpp_dip.viz.style import CATEGORY_COLORS, INK_2, MUTED, SHORT, apply_style, save
    apply_style()
    levels = sorted(tr["level"].unique())
    a = tr[(tr["direction"] == "ffpp_to_dfd") & (tr["model"] == "logreg")]
    order = ["all", "wavelet", "spatial", "resampling", "colour", "tstatic", "temporal"]
    present = set(a["feature_set"])
    fsl = [f for f in order if f in present] + sorted(present - set(order))
    fig, axes = plt.subplots(1, len(levels), figsize=(max(4.6, 0.9 * len(fsl) + 1.5) * len(levels), 3.4), sharey=True,
                             squeeze=False)
    for j, lv in enumerate(levels):
        ax = axes[0, j]
        for q, t in enumerate(FF_TASKS):
            for i, fs in enumerate(fsl):
                r = a[(a["level"] == lv) & (a["train_task"] == t) & (a["feature_set"] == fs)]
                if not len(r):
                    continue
                r = r.iloc[0]
                x = i + (q - 2) * 0.15
                ax.plot([x, x], [r["auc_frame_lo"], r["auc_frame_hi"]], color=CATEGORY_COLORS.get(t, INK_2), lw=1.2)
                ax.plot(x, r["auc_frame"], "o", ms=4, color=CATEGORY_COLORS.get(t, INK_2),
                        label=("trained on " + ("all four" if t == "any" else t)) if (i == 0 and j == 0) else None)
        w = wi[(wi["dataset"] == "DFD") & (wi["level"] == lv) & (wi["model"] == "logreg")].set_index("feature_set")
        for i, fs in enumerate(fsl):
            if fs in w.index:
                ax.plot([i - 0.4, i + 0.4], [w.loc[fs, "auc_frame_avgscore"]] * 2, color=CATEGORY_COLORS[DFD], lw=2,
                        label="within DFD (cross-fitted)" if (i == 0 and j == 0) else None)
        ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
        ax.set_xticks(range(len(fsl)))
        ax.set_xticklabels(fsl, rotation=20)
        ax.set_title(lv, fontweight="bold")
        unit = "clip" if {"temporal", "tstatic"} & set(fsl) else "frame"   # temporal studies: one row = clip
        ax.set_ylabel(f"{unit} AUC on DFD") if j == 0 else None
    fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    fig.suptitle("FF++-trained models tested on DFD (95% cluster-bootstrap CI) vs DFD's own cross-fitted AUC",
                 fontsize=9, color=INK_2)
    fig.tight_layout()
    save(fig, out / "transfer.png")

    fig, axes = plt.subplots(1, len(levels), figsize=(4.4 * len(levels), 3.6), squeeze=False)
    for j, lv in enumerate(levels):
        ax = axes[0, j]
        sub = rep_pairs[(rep_pairs["compression"] == lv)] if len(rep_pairs) else rep_pairs
        for meth in ["Deepfakes", "FaceSwap"]:
            g = sub[sub["method"] == meth]
            ax.scatter(g["d_ff"], g["d_dfd"], s=4, alpha=0.35, color=CATEGORY_COLORS[meth], label=meth if j == 0 else None)
        lim = np.nanpercentile(np.abs(sub[["d_ff", "d_dfd"]].to_numpy()), 99.5) if len(sub) else 1
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.8, ls=":")
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.axvline(0, color=MUTED, lw=0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("d_av on FF++ (fake - real)")
        ax.set_ylabel("d_av on DFD") if j == 0 else None
        r = rep[(rep["compression"] == lv)].set_index("ffpp_method")
        txt = "  ".join(f"{SHORT[m]}: rho = {r.loc[m, 'spearman_d']:.2f}" for m in ["Deepfakes", "FaceSwap"] if m in r.index)
        ax.set_title(f"{lv}   {txt}", fontsize=8.5)
    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Single-feature effects: FF++ face-swap methods vs DFD (one point per feature; rho = Spearman)",
                 fontsize=9, color=INK_2)
    fig.tight_layout()
    save(fig, out / "replication_scatter.png")



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ffpp-config", default="configs/compression50_grid16.yaml")
    ap.add_argument("--dfd-config", default="configs/dfd50.yaml")
    ap.add_argument("--out", default="outputs/dfd50/cross_dataset")
    ap.add_argument("--n-bootstrap", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--skip-transfer", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import os
    jobs = a.jobs or max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    out = resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cf, cd = load_config(a.ffpp_config), load_config(a.dfd_config)
    cc = cf["combination"]

    # 1. replication of single-feature effects
    ef = pd.read_parquet(run_dir(cf) / "effects.parquet")
    ed = pd.read_parquet(run_dir(cd) / "effects.parquet")
    rep = replication(ef, ed)
    atomic_write_df(rep, out / "replication.csv")
    repf = replication_by_family(ef, ed)
    atomic_write_df(repf, out / "replication_by_family.csv")
    d = ed[ed["method"] == DFD][["feature", "compression", "d_av_video", "supported"]]
    rep_pairs = ef[["feature", "family", "method", "compression", "d_av_video", "supported"]].rename(
        columns={"d_av_video": "d_ff", "supported": "sup_ff"}).merge(
        d.rename(columns={"d_av_video": "d_dfd", "supported": "sup_dfd"}), on=["feature", "compression"])
    atomic_write_df(rep_pairs, out / "effects_pairs.parquet")
    pd.set_option("display.width", 250)
    print(rep.round(3).to_string(index=False))

    # 2. transfer
    wf, famf = load_wide(cf)
    wd, famd = load_wide(cd)
    fam = {f: [c for c in famf[f] if c in set(famd.get(f, []))] for f in famf}
    log.info("common features: %s (FF++ %s, DFD %s)", {f: len(c) for f, c in fam.items()},
             {f: len(c) for f, c in famf.items()}, {f: len(c) for f, c in famd.items()})
    tr = pd.DataFrame()
    if not a.skip_transfer:
        t1, p1 = transfer(wf, wd, fam, cc, FF_TASKS, [DFD], "ffpp_to_dfd", jobs, a.n_bootstrap, int(cc["seed"]))
        t2, p2 = transfer(wd, wf, fam, cc, [DFD], FF_TASKS, "dfd_to_ffpp", jobs, a.n_bootstrap, int(cc["seed"]))
        tr = pd.concat([t1, t2], ignore_index=True)
        atomic_write_df(tr, out / "transfer.csv")
        atomic_write_df(pd.concat([p1, p2], ignore_index=True), out / "transfer_predictions.parquet")
    wi = pd.concat([within(cf, "FF++", FF_TASKS), within(cd, "DFD", [DFD])], ignore_index=True)
    atomic_write_df(wi, out / "within.csv")
    if len(tr):
        k = tr[(tr["model"] == "logreg") & (tr["feature_set"] == "all")]
        print(k.pivot_table(index=["direction", "train_task", "test_task"], columns="level",
                            values="auc_frame").round(3).to_string())
        plots(rep, rep_pairs, tr, wi, out)
    atomic_write_json({"ffpp_config": a.ffpp_config, "dfd_config": a.dfd_config,
                       "common_features": {f: len(c) for f, c in fam.items()},
                       "n_crops": {"ffpp": int(len(wf)), "dfd": int(len(wd))}, "n_bootstrap": a.n_bootstrap,
                       "git": git_state(REPO), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                       "seconds": round(time.time() - t0, 1)}, out / "summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
