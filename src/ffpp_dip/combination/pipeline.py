"""Orchestration: assemble -> grouped CV (several seeds) -> permutation null -> summaries -> agreement.

Outputs (<out_dir>/runs/<run_name>/; a new directory, refuses to overwrite unless force=True):
  config.json, provenance.json       settings, git commit, package versions, SHA-256 of the inputs
  assembly.json, catalog.csv         join / exclusion / constant-feature audit; feature -> family
  leakage_audit.csv                  every (seed, fold, task) split: overlaps (all 0, else the run aborts)
  predictions.parquet, rows.parquet  held-out scores (seed, fold, task, fset, model, row) and row identities
  fits.csv                           per fit: C chosen, inner AUC, number of features, single-best feature
  metrics_by_seed.csv                frame / video / paired AUCs per seed, task, fset, model, eval_set
  metrics_summary.csv                mean and SD over seeds
  delta_vs_single.csv                combined - single best per seed (mean, SD, share of seeds > 0)
  lofo.csv                           leave-one-family-out: all - all_minus_<family>
  null_by_perm.csv, null_summary.csv label-permutation null and empirical p-values
  single_best.csv                    which feature the training folds chose, how often, train vs held-out AUC
  importance_groups.csv              grouped permutation importance (families and sub-families)
  coef_features.csv, coef_families.csv  LR standardised coefficients (mean over folds and seeds)
  stats_agreement.csv, stats_agreement_features.csv  comparison with the report's statistics (effects.csv)
"""
from __future__ import annotations

import hashlib
import logging
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import spearmanr

from ..config import resolve_path
from ..utils.io import atomic_write_df, atomic_write_json, git_state
from .data import FAMILY_ORDER, assemble, attach_groups, load_split_pairs, task_mask
from .evaluate import fold_assignment, metrics_table, permute_labels, run_fold

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[3]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_dir(cc: dict) -> Path:
    return resolve_path(cc["out_dir"]) / "runs" / cc["run_name"]


def feature_sets(catalog: pd.DataFrame, families: list[str]) -> tuple[dict, list, dict]:
    idx = {f: np.flatnonzero(catalog["family"].to_numpy() == f) for f in families}
    allc = np.arange(len(catalog))
    fsets = {"single_best": allc, "all": allc, **idx}
    specs = [("single_best", "single")]
    for f in families:
        fsets[f"minus_{f}"] = np.flatnonzero(catalog["family"].to_numpy() != f)
    for name in families + ["all"] + [f"minus_{f}" for f in families]:
        specs += [(name, "lr"), (name, "gbm")]
    groups = dict(idx)
    for sf, g in catalog.groupby("subfamily"):
        if sf != "resampling":
            groups[sf] = g.index.to_numpy()
    return fsets, specs, groups


def _parallel(jobs, n_jobs):
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=n_jobs)(jobs)


def summarise(by_seed: pd.DataFrame) -> pd.DataFrame:
    keys = ["task", "fset", "model", "eval_set"]
    metrics = [m for m in ("frame_auc", "video_auc", "paired_auc", "paired_video_auc") if m in by_seed]
    g = by_seed.groupby(keys)
    out = g[metrics].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_seeds"] = g.size()
    out = out.join(g[["n_crops", "n_videos"]].first())
    return out.reset_index()


def deltas(by_seed: pd.DataFrame, ref_fset: str, ref_model: str, name: str) -> pd.DataFrame:
    own = by_seed[by_seed["eval_set"] == np.where(by_seed["task"] == "any", "any", "matched:" + by_seed["task"])]
    ref = own[(own["fset"] == ref_fset) & (own["model"] == ref_model)].set_index(["seed", "task"])
    rows = []
    for (fset, model), g in own.groupby(["fset", "model"]):
        if (fset, model) == (ref_fset, ref_model):
            continue
        g = g.set_index(["seed", "task"])
        for m in ("frame_auc", "video_auc"):
            d = (g[m] - ref[m].reindex(g.index)).dropna()
            for task, dt in d.groupby(level="task"):
                rows.append({"comparison": name, "task": task, "fset": fset, "model": model, "metric": m,
                             "delta_mean": dt.mean(), "delta_sd": dt.std(ddof=1), "share_seeds_gt0": (dt > 0).mean(),
                             "n_seeds": len(dt)})
    return pd.DataFrame(rows)


def lofo(by_seed: pd.DataFrame, families: list[str]) -> pd.DataFrame:
    own = by_seed[by_seed["eval_set"] == np.where(by_seed["task"] == "any", "any", "matched:" + by_seed["task"])]
    rows = []
    for model in ("lr", "gbm"):
        a = own[(own["fset"] == "all") & (own["model"] == model)].set_index(["seed", "task"])
        for f in families:
            b = own[(own["fset"] == f"minus_{f}") & (own["model"] == model)].set_index(["seed", "task"])
            alone = own[(own["fset"] == f) & (own["model"] == model)].set_index(["seed", "task"])
            for m in ("frame_auc", "video_auc"):
                d = (a[m] - b[m].reindex(a.index)).dropna()
                for task, dt in d.groupby(level="task"):
                    rows.append({"task": task, "model": model, "family": f, "metric": m,
                                 "drop_without_mean": dt.mean(), "drop_without_sd": dt.std(ddof=1),
                                 "alone_mean": alone[m].xs(task, level="task").mean(),
                                 "all_mean": a[m].xs(task, level="task").mean()})
    return pd.DataFrame(rows)


def run(cc: dict, force: bool = False, do_null: bool = True) -> Path:
    rd = run_dir(cc)
    if rd.exists() and any(rd.iterdir()) and not force:
        raise FileExistsError(f"{rd} exists - use another run_name or --force (replaces this run only)")
    rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    in_dir = resolve_path(cc["inputs_dir"])
    fams = cc.get("families", FAMILY_ORDER)
    df, catalog, asm = assemble(in_dir, fams, cc.get("exclude_patterns"), cc.get("compression"))
    df, grp = attach_groups(df, load_split_pairs(resolve_path(cc["splits_dir"])))
    asm["grouping"] = grp
    import scipy
    import sklearn
    atomic_write_json(cc, rd / "config.json")
    atomic_write_json({"git": git_state(REPO), "python": platform.python_version(), "numpy": np.__version__,
                       "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                       "host": platform.node(),
                       "inputs": {f: _sha(in_dir / f / "features.parquet") for f in fams}}, rd / "provenance.json")
    atomic_write_json(asm, rd / "assembly.json")
    atomic_write_df(catalog, rd / "catalog.csv")
    log.info("assembled %d crops x %d features, %d groups", len(df), len(catalog), grp["n_groups"])

    feats = catalog["feature"].tolist()
    X = df[feats].to_numpy(np.float64)
    meta = df.drop(columns=feats)
    atomic_write_df(meta.assign(row=np.arange(len(meta))), rd / "rows.parquet")
    fsets, specs, fam_groups = feature_sets(catalog, fams)
    tasks, methods, n_splits = cc["tasks"], cc["methods"], cc["n_splits"]

    # ---- main grouped CV, several seeds
    jobs = []
    for seed in cc["seeds"]:
        fo = fold_assignment(meta["group_id"], n_splits, seed)
        for fold in range(n_splits):
            jobs.append(delayed(run_fold)(X, meta, fsets, fam_groups, cc, seed, fold, fo, tasks, specs,
                                          None, True, True))
    out = _parallel(jobs, cc["n_jobs"])
    preds = pd.concat([p for o in out for p in o["preds"]], ignore_index=True)
    for c in ("task", "fset", "model"):
        preds[c] = preds[c].astype("category")
    fits = pd.DataFrame([f for o in out for f in o["fits"]])
    imps = pd.DataFrame([i for o in out for i in o["imps"]])
    audits = pd.DataFrame([a for o in out for a in o["audits"]])
    atomic_write_df(preds, rd / "predictions.parquet")
    atomic_write_df(audits, rd / "leakage_audit.csv")
    by_seed = metrics_table(preds, meta, methods)
    atomic_write_df(by_seed, rd / "metrics_by_seed.csv")
    atomic_write_df(summarise(by_seed), rd / "metrics_summary.csv")
    atomic_write_df(pd.concat([deltas(by_seed, "single_best", "single", "vs_single_best")]), rd / "delta_vs_single.csv")
    atomic_write_df(lofo(by_seed, fams), rd / "lofo.csv")
    atomic_write_df(imps, rd / "importance_by_fold.csv")
    if len(imps):
        ig = imps.groupby(["task", "model", "group"]).agg(
            n_cols=("n_cols", "first"), drop_frame_auc_mean=("drop_frame_auc", "mean"),
            drop_frame_auc_sd=("drop_frame_auc", "std"), drop_video_auc_mean=("drop_video_auc", "mean"),
            drop_video_auc_sd=("drop_video_auc", "std")).reset_index()
        ig["level"] = np.where(ig["group"].isin(fams), "family", "subfamily")
        atomic_write_df(ig, rd / "importance_groups.csv")
    _single_best(fits, by_seed, catalog, rd)
    coef_f = _coefficients(fits, catalog, rd)
    fits.drop(columns=[c for c in ("coef",) if c in fits]).to_csv(rd / "fits.csv", index=False)
    _stats_agreement(cc, in_dir, catalog, coef_f, rd)
    log.info("main CV done in %.0fs", time.time() - t0)

    # ---- permutation null (complete procedure on permuted labels, own-task evaluation)
    if do_null and cc["null"]["n_permutations"] > 0:
        _null(X, meta, fsets, fam_groups, cc, by_seed, rd)
    log.info("combination run done in %.0fs -> %s", time.time() - t0, rd)
    return rd


def _null(X, meta, fsets, fam_groups, cc, by_seed, rd):
    nc = cc["null"]
    methods, n_splits = cc["methods"], cc["n_splits"]
    jobs, keys = [], []
    for model in nc["models"]:
        n_perm = nc["n_permutations"] if model != "gbm" else nc.get("gbm_permutations", nc["n_permutations"])
        for task in cc["tasks"]:
            rows = np.flatnonzero(task_mask(meta, task, methods))
            for p in range(n_perm):
                seed = 10_000 + p
                y = permute_labels(meta, rows, seed)
                fo = fold_assignment(meta["group_id"], n_splits, seed)
                for fold in range(n_splits):
                    jobs.append(delayed(run_fold)(X, meta, fsets, fam_groups, cc, seed, fold, fo, [task],
                                                  [(nc["fset"], model)], y, False, False))
                    keys.append((model, task, p, y))
    out = _parallel(jobs, cc["n_jobs"])
    rows = []
    # group results per (model, task, permutation): pool the folds, evaluate with the permuted labels
    by = {}
    for (model, task, p, y), o in zip(keys, out):
        by.setdefault((model, task, p), (y, []))[1].extend(o["preds"])
    for (model, task, p), (y, parts) in by.items():
        if not parts:
            continue
        m = metrics_table(pd.concat(parts, ignore_index=True), meta, methods, y=y, own_only=True)
        for r in m.to_dict("records"):
            rows.append({**r, "permutation": p})
    null = pd.DataFrame(rows)
    atomic_write_df(null, rd / "null_by_perm.csv")
    own = by_seed[(by_seed["fset"] == nc["fset"]) &
                  (by_seed["eval_set"] == np.where(by_seed["task"] == "any", "any", "matched:" + by_seed["task"]))]
    summ = []
    for (task, model), g in null.groupby(["task", "model"]):
        obs = own[(own["task"] == task) & (own["model"] == model)]
        for m in ("frame_auc", "video_auc"):
            o = obs[m].mean()
            v = g[m].to_numpy()
            summ.append({"task": task, "model": model, "fset": nc["fset"], "metric": m, "observed_mean": o,
                         "null_mean": v.mean(), "null_sd": v.std(ddof=1), "null_q95": np.quantile(v, 0.95),
                         "null_max": v.max(), "n_permutations": len(v),
                         "p_empirical": (1 + (v >= o).sum()) / (len(v) + 1)})
    atomic_write_df(pd.DataFrame(summ), rd / "null_summary.csv")


def _single_best(fits, by_seed, catalog, rd):
    s = fits[fits["model"] == "single"].copy()
    if s.empty:
        return
    s["feature_name"] = catalog["feature"].to_numpy()[s["feature"].astype(int)]
    s["family"] = catalog["family"].to_numpy()[s["feature"].astype(int)]
    freq = s.groupby(["task", "feature_name", "family"]).agg(times_chosen=("fold", "size"),
                                                             train_auc_mean=("train_auc", "mean")).reset_index()
    freq["share_of_folds"] = freq["times_chosen"] / s.groupby("task")["fold"].size().reindex(freq["task"]).to_numpy()
    own = by_seed[(by_seed["fset"] == "single_best") &
                  (by_seed["eval_set"] == np.where(by_seed["task"] == "any", "any", "matched:" + by_seed["task"]))]
    held = own.groupby("task")[["frame_auc", "video_auc"]].mean().add_prefix("heldout_").reset_index()
    atomic_write_df(freq.merge(held, on="task").sort_values(["task", "times_chosen"], ascending=[True, False]),
                    rd / "single_best.csv")


def _coefficients(fits, catalog, rd) -> pd.DataFrame:
    if "coef" not in fits:
        return pd.DataFrame()
    rows = []
    for r in fits.dropna(subset=["coef"]).to_dict("records"):
        if not isinstance(r["coef"], dict):
            continue
        for j, c in r["coef"].items():
            rows.append({"task": r["task"], "seed": r["seed"], "fold": r["fold"], "j": int(j), "coef": c})
    if not rows:
        return pd.DataFrame()
    c = pd.DataFrame(rows)
    n_fits = c.groupby("task")[["seed", "fold"]].apply(lambda d: len(d.drop_duplicates()))
    f = c.groupby(["task", "j"])["coef"].agg(coef_mean="mean", coef_sd="std").reset_index()
    f["abs_coef_mean"] = c.assign(a=c["coef"].abs()).groupby(["task", "j"])["a"].mean().to_numpy()
    f["sign_consistency"] = c.assign(p=c["coef"] > 0).groupby(["task", "j"])["p"].mean().to_numpy()
    f["feature"] = catalog["feature"].to_numpy()[f["j"]]
    f["family"] = catalog["family"].to_numpy()[f["j"]]
    f["subfamily"] = catalog["subfamily"].to_numpy()[f["j"]]
    f["n_fits"] = f["task"].map(n_fits)
    f = f.drop(columns="j").sort_values(["task", "abs_coef_mean"], ascending=[True, False])
    atomic_write_df(f, rd / "coef_features.csv")
    fam = f.groupby(["task", "family"])["abs_coef_mean"].agg(["sum", "count"]).reset_index()
    fam["share_abs_coef"] = fam["sum"] / fam.groupby("task")["sum"].transform("sum")
    fam["mean_abs_coef_per_feature"] = fam["sum"] / fam["count"]
    atomic_write_df(fam.rename(columns={"sum": "sum_abs_coef", "count": "n_features"}), rd / "coef_families.csv")
    return f


def _stats_agreement(cc, in_dir, catalog, coef_f, rd):
    p = in_dir / "evaluation" / "runs" / str(cc.get("evaluation_run")) / "effects.csv"
    if not p.is_file():
        log.warning("no %s - statistics agreement skipped", p)
        return
    eff = pd.read_csv(p, usecols=lambda c: c in {"family", "feature", "method", "compression", "supported",
                                                 "q_by_primary", "d_av_video", "auc_frame", "paired_auc_frame"})
    if "compression" in eff and cc.get("compression"):
        eff = eff[eff["compression"] == cc["compression"]]
    eff = eff[eff["feature"].isin(set(catalog["feature"]))]
    eff["family"] = eff["feature"].map(dict(zip(catalog["feature"], catalog["family"])))
    fam = eff.groupby(["method", "family"]).agg(
        n_features=("feature", "size"), n_supported=("supported", "sum"),
        max_abs_auc_dev=("auc_frame", lambda a: np.max(np.abs(a - 0.5))))
    sup = eff[eff["supported"].astype(bool)]
    fam["median_abs_dav_supported"] = sup.groupby(["method", "family"])["d_av_video"].apply(lambda v: np.median(np.abs(v)))
    fam = fam.reset_index()
    for name in ("lofo.csv", "importance_groups.csv"):
        if not (rd / name).is_file():
            return
    lo = pd.read_csv(rd / "lofo.csv")
    lo = lo[lo["metric"] == "video_auc"].pivot_table(index=["task", "family"], columns="model",
                                                     values=["drop_without_mean", "alone_mean"])
    lo.columns = [f"{a}_{b}" for a, b in lo.columns]
    ig = pd.read_csv(rd / "importance_groups.csv")
    ig = ig[ig["level"] == "family"].pivot_table(index=["task", "group"], columns="model", values="drop_video_auc_mean")
    ig.columns = [f"perm_importance_video_{c}" for c in ig.columns]
    ig.index.names = ["task", "family"]
    out = fam.rename(columns={"method": "task"}).set_index(["task", "family"]).join(lo).join(ig).reset_index()
    if len(coef_f):
        cf = coef_f.groupby(["task", "family"])["abs_coef_mean"].sum()
        out = out.set_index(["task", "family"]).join((cf / cf.groupby(level="task").transform("sum")).rename(
            "lr_share_abs_coef")).reset_index()
    atomic_write_df(out, rd / "stats_agreement.csv")
    rows = []
    if len(coef_f):
        for m, e in eff.groupby("method"):
            c = coef_f[coef_f["task"] == m].set_index("feature")["abs_coef_mean"]
            e = e.set_index("feature").join(c, how="inner")
            if len(e) > 3:
                r1 = spearmanr(e["abs_coef_mean"], e["d_av_video"].abs()).statistic
                r2 = spearmanr(e["abs_coef_mean"], (e["auc_frame"] - 0.5).abs()).statistic
                top = e.sort_values("abs_coef_mean", ascending=False).head(20)
                rows.append({"task": m, "n_features": len(e), "spearman_abscoef_vs_abs_dav": r1,
                             "spearman_abscoef_vs_abs_auc_dev": r2,
                             "top20_coef_share_supported": float(top["supported"].astype(bool).mean()),
                             "all_share_supported": float(e["supported"].astype(bool).mean())})
    atomic_write_df(pd.DataFrame(rows), rd / "stats_agreement_features.csv")
