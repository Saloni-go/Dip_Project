"""Combination analysis: do individually weak features become informative together, and how does that
change with compression (within a level and across levels)?

Design (all leak-free with respect to identities):
  * folds are whole split pairs, assigned once per repeat and shared by every task and level;
  * for every repeat, fold k, training level L (c0 | c23 | c40 | mixed) and task, each model is fitted on
    the task's rows of level L outside fold k and scores the task's rows of fold k at EVERY level, which gives
    within-level estimates (test level = L) and cross-compression transfer (test level != L) from one fit;
  * metrics per repeat (mean +- SD over repeats) and on repeat-averaged scores with cluster-bootstrap
    intervals over split pairs; frame AUC, video AUC (mean score per video) and paired AUC (share of matched
    frames in which the fake scores above its own original);
  * permutation null: video labels shuffled within split pairs (logreg, all features, null_level);
  * importance: standardised logreg coefficients fitted on all rows of a (task, level), summed per family.

Outputs (<outputs.dir>/combination/):
  metrics_repeats.csv   one row per repeat x train level x task x feature set x model x test level
  metrics.csv           repeat mean / SD + bootstrap CI on the repeat-averaged scores
  headline.csv          within-level comparison: best single feature vs families vs combined
  predictions.parquet   repeat-averaged out-of-fold score per crop and configuration
  null.csv, null_summary.csv, importance.csv, family_share.csv, best_single_choices.csv, models_info.csv
  summary.json          configuration, input hashes, git state, counts, timings
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..analysis.runner import branch_dir
from ..config import REPO_ROOT, resolve_path
from ..utils.io import atomic_write_df, atomic_write_json, git_state
from .data import assign_folds, load_wide, task_masks
from .models import auc, fit_model, logreg_coefficients, score

log = logging.getLogger(__name__)

KEYS = ["train_level", "task", "feature_set", "model", "test_level"]


def comb_dir(cfg: dict) -> Path:
    return resolve_path(cfg["outputs"]["dir"]) / cfg["combination"].get("dir_name", "combination")


def n_jobs(cc: dict) -> int:
    if cc.get("n_jobs", "auto") != "auto":
        return int(cc["n_jobs"])
    return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))


def feature_sets(fam_cols: dict[str, list[str]], cc: dict) -> dict[str, list[str]]:
    fs = {"all": [c for cols in fam_cols.values() for c in cols]}
    if cc.get("family_ablation", True):
        for f, cols in fam_cols.items():
            fs[f] = cols
        if len(fam_cols) > 1:
            for f in fam_cols:
                fs[f"minus_{f}"] = [c for g, cols in fam_cols.items() if g != f for c in cols]
    return fs


def model_specs(fs_names: list[str], families: list[str], cc: dict, mixed: bool) -> list[tuple[str, str]]:
    if mixed:
        allowed = ["all"]
    else:
        allowed = fs_names
    specs = [("logreg", s) for s in allowed]
    specs += [("hgb", s) for s in cc.get("hgb_feature_sets", []) if s in allowed]
    specs += [("best_single", s) for s in ["all"] + families if s in allowed]
    return specs


def _fit_unit(X, y, groups, level, fold, mask, fs_idx, specs, train_level, k, cc, seed):
    tr = mask & (fold != k)
    if train_level != "mixed":
        tr &= level == train_level
    te = np.where(mask & (fold == k))[0]
    out = []
    if not tr.any() or len(te) == 0 or len(set(y[tr])) < 2:
        return out
    tri = np.where(tr)[0]
    for mdl, fs in specs:
        cols = fs_idx[fs]
        t0 = time.time()
        m, info = fit_model(mdl, X[np.ix_(tri, cols)], y[tri], groups[tri], cc, seed)
        s = score(m, X[np.ix_(te, cols)])
        if mdl == "best_single":
            info["feature_index"] = int(cols[info["feature_index"]])
        out.append({"model": mdl, "feature_set": fs, "test_rows": te, "score": s,
                    "info": {**info, "n_train": int(len(tri)), "seconds": round(time.time() - t0, 2)}})
    return out


def _metrics(sub: pd.DataFrame) -> dict:
    y = sub["y"].to_numpy()
    v = sub.groupby("video_id", observed=True).agg(score=("score", "mean"), y=("y", "first"))
    fk, rl = sub[sub["y"]], sub[~sub["y"]]
    pr = fk[["match_key", "score"]].merge(rl[["match_key", "score"]], on="match_key", suffixes=("_f", "_r"))
    win = (pr["score_f"] > pr["score_r"]) + 0.5 * (pr["score_f"] == pr["score_r"])
    return {"auc_frame": auc(y, sub["score"]), "auc_video": auc(v["y"], v["score"]),
            "auc_paired": float(win.mean()) if len(win) else float("nan"),
            "n_crops": int(len(sub)), "n_fake": int(y.sum()), "n_videos": int(len(v)), "n_pairs": int(len(win)),
            "n_groups": int(sub["group"].nunique())}


def _boot(sub: pd.DataFrame, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    gcode, guniq = pd.factorize(sub["group"])
    G = len(guniq)
    y, s = sub["y"].to_numpy(), sub["score"].to_numpy()
    rows = [np.where(gcode == i)[0] for i in range(G)]
    v = sub.groupby("video_id", observed=True).agg(score=("score", "mean"), y=("y", "first"), group=("group", "first"))
    vg = pd.Categorical(v["group"], categories=guniq).codes
    vrows = [np.where(vg == i)[0] for i in range(G)]
    fk, rl = sub[sub["y"]], sub[~sub["y"]]
    pr = fk[["match_key", "score", "group"]].merge(rl[["match_key", "score"]], on="match_key", suffixes=("_f", "_r"))
    win = ((pr["score_f"] > pr["score_r"]) + 0.5 * (pr["score_f"] == pr["score_r"])).to_numpy()
    pg = pd.Categorical(pr["group"], categories=guniq).codes
    prows = [np.where(pg == i)[0] for i in range(G)]
    res = {"auc_frame": [], "auc_video": [], "auc_paired": []}
    vy, vs = v["y"].to_numpy(), v["score"].to_numpy()
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        i = np.concatenate([rows[p] for p in pick])
        j = np.concatenate([vrows[p] for p in pick])
        q = np.concatenate([prows[p] for p in pick])
        res["auc_frame"].append(auc(y[i], s[i]))
        res["auc_video"].append(auc(vy[j], vs[j]))
        res["auc_paired"].append(win[q].mean() if len(q) else np.nan)
    out = {}
    for k, vals in res.items():
        a = np.asarray(vals, float)
        out[f"{k}_lo"], out[f"{k}_hi"] = (np.nanpercentile(a, [2.5, 97.5]) if np.isfinite(a).any() else (np.nan, np.nan))
    return out


def _null_unit(X, y_perm, groups, rows, fold, k, cols, cc, seed):
    tr = rows[fold[rows] != k]
    te = rows[fold[rows] == k]
    if len(set(y_perm[tr])) < 2 or len(te) == 0:
        return te, np.full(len(te), np.nan)
    m, _ = fit_model("logreg", X[np.ix_(tr, cols)], y_perm[tr], groups[tr], cc, seed)
    return te, score(m, X[np.ix_(te, cols)])


def _permute_videos(df: pd.DataFrame, rows: np.ndarray, y: np.ndarray, rng) -> np.ndarray:
    """Shuffle real/fake labels between whole videos within each split pair."""
    yp = y.copy()
    sub = df.iloc[rows][["video_id", "group"]].assign(y=y[rows], row=rows)
    vids = sub.drop_duplicates("video_id")
    lab = {}
    for _, g in vids.groupby("group"):
        lab.update(dict(zip(g["video_id"], rng.permutation(g["y"].to_numpy()))))
    yp[rows] = sub["video_id"].map(lab).to_numpy().astype(bool)
    return yp


def _importance_unit(X, y, groups, rows, cols, cc, seed):
    m, info = fit_model("logreg", X[np.ix_(rows, cols)], y[rows], groups[rows], cc, seed)
    return logreg_coefficients(m), info


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cfg: dict) -> dict:
    cc = cfg["combination"]
    out = comb_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    df, fam_cols = load_wide(cfg)
    families = list(fam_cols)
    fsets = feature_sets(fam_cols, cc)
    all_cols = fsets["all"]
    col_index = {c: i for i, c in enumerate(all_cols)}
    fs_idx = {k: np.array([col_index[c] for c in v]) for k, v in fsets.items()}
    X = df[all_cols].to_numpy(np.float64)
    y = (df["role"] != "original").to_numpy()
    groups = df["group"].to_numpy()
    level = df["compression"].astype(str).to_numpy()
    levels = sorted(set(level))
    masks = task_masks(df, list(cc["tasks"]))
    train_levels = levels + (["mixed"] if cc.get("mixed_training", True) and len(levels) > 1 else [])
    K, R, seed = int(cc["n_folds"]), int(cc["n_repeats"]), int(cc["seed"])
    folds = [assign_folds(groups, K, seed + r) for r in range(R)]
    jobs = n_jobs(cc)
    log.info("combination: %d crops, %d features (%s), %d split pairs, levels %s, tasks %s, %d folds x %d repeats, "
             "%d workers", len(df), len(all_cols), {f: len(c) for f, c in fam_cols.items()}, len(set(groups)),
             levels, list(masks), K, R, jobs)

    # ---- cross-fitted predictions -------------------------------------------------------------------
    units = [(r, k, tl, t) for tl in train_levels for t in masks for r in range(R) for k in range(K)]
    units.sort(key=lambda u: (u[2] != "mixed", u[3] != "any"))  # heaviest first
    log.info("fitting %d units", len(units))
    par = Parallel(n_jobs=jobs, backend="loky", return_as="generator_unordered", max_nbytes="1M")
    calls = (delayed(lambda u, *a: (u, _fit_unit(*a)))(
        u, X, y, groups, level, folds[u[0]], masks[u[3]], fs_idx,
        model_specs(list(fsets), families, cc, u[2] == "mixed"), u[2], u[1], cc, seed + u[0]) for u in units)
    pred_parts, infos = [], []
    t0 = time.time()
    for n, (u, res) in enumerate(par(calls), 1):
        r, k, tl, t = u
        for item in res:
            rows = item["test_rows"]
            pred_parts.append(pd.DataFrame({"repeat": r, "train_level": tl, "task": t, "feature_set": item["feature_set"],
                                            "model": item["model"], "row": rows, "score": item["score"]}))
            info = {"repeat": r, "fold": k, "train_level": tl, "task": t, "feature_set": item["feature_set"],
                    "model": item["model"], **item["info"]}
            if "feature_index" in info:
                info["feature"] = all_cols[info["feature_index"]]
            infos.append(info)
        if n % max(1, len(units) // 20) == 0 or n == len(units):
            log.info("units %d/%d done (%.0fs)", n, len(units), time.time() - t0)
    pred = pd.concat(pred_parts, ignore_index=True)
    for c in ("train_level", "task", "feature_set", "model"):
        pred[c] = pred[c].astype("category")
    ident = df[["sample_id", "video_id", "match_key", "group", "category", "compression"]].assign(y=y)
    ident = ident.rename(columns={"compression": "test_level"})
    pred = pred.join(ident, on="row")
    info_df = pd.DataFrame(infos)
    atomic_write_df(info_df, out / "models_info.csv")
    if (info_df["model"] == "best_single").any():
        bs = info_df[info_df["model"] == "best_single"]
        choice = (bs.groupby(["train_level", "task", "feature_set", "feature"], observed=True)
                  .agg(n_folds=("fold", "size"), train_auc_mean=("train_auc", "mean")).reset_index()
                  .sort_values(["train_level", "task", "feature_set", "n_folds"], ascending=[True, True, True, False]))
        atomic_write_df(choice, out / "best_single_choices.csv")

    # ---- metrics per repeat ---------------------------------------------------------------------------
    t0 = time.time()
    rep_rows = []
    for key, sub in pred.groupby(["repeat"] + KEYS, observed=True):
        rep_rows.append({**dict(zip(["repeat"] + KEYS, key)), **_metrics(sub)})
    mrep = pd.DataFrame(rep_rows)
    atomic_write_df(mrep, out / "metrics_repeats.csv")
    log.info("per-repeat metrics: %d rows (%.0fs)", len(mrep), time.time() - t0)

    # ---- repeat-averaged scores + bootstrap CIs ---------------------------------------------------------
    avg = (pred.groupby(["train_level", "task", "feature_set", "model", "row"], observed=True)["score"].mean()
           .reset_index().join(ident, on="row"))
    atomic_write_df(avg.drop(columns=["row"]), out / "predictions.parquet")
    groups_avg = list(avg.groupby(KEYS, observed=True))
    t0 = time.time()
    boots = Parallel(n_jobs=jobs, backend="loky")(
        delayed(lambda key, sub, i: (key, _metrics(sub), _boot(sub, int(cc["n_bootstrap"]), seed + i)))(key, sub, i)
        for i, (key, sub) in enumerate(groups_avg))
    agg = mrep.groupby(KEYS, observed=True)[["auc_frame", "auc_video", "auc_paired"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}_rep" for a, b in agg.columns]
    rows = []
    for key, mt, bt in boots:
        rows.append({**dict(zip(KEYS, key)), **{f"{k}_avgscore": v for k, v in mt.items() if k.startswith("auc")},
                     **{k: v for k, v in mt.items() if k.startswith("n_")}, **bt})
    metrics = pd.DataFrame(rows).merge(agg.reset_index(), on=KEYS, how="left")
    metrics["within_level"] = metrics["train_level"].astype(str) == metrics["test_level"].astype(str)
    atomic_write_df(metrics.sort_values(KEYS), out / "metrics.csv")
    log.info("bootstrap metrics: %d configurations (%.0fs)", len(metrics), time.time() - t0)

    # ---- permutation null --------------------------------------------------------------------------------
    null_summary = pd.DataFrame()
    nl = cc.get("null_level")
    if int(cc.get("n_null", 0)) > 0 and nl in levels:
        t0 = time.time()
        rng = np.random.default_rng(seed + 999)
        cols = fs_idx["all"]
        perms = []
        for t, mask in masks.items():
            rows_t = np.where(mask & (level == nl))[0]
            for p in range(int(cc["n_null"])):
                perms.append((t, p, rows_t, _permute_videos(df, rows_t, y, rng)))
        res = Parallel(n_jobs=jobs, backend="loky", max_nbytes="1M")(
            delayed(lambda t, p, k, *a: (t, p, *_null_unit(*a)))(t, p, k, X, yp, groups, rows_t, folds[0], k, cols, cc, seed)
            for t, p, rows_t, yp in perms for k in range(K))
        ypd = {(t, p): yp for t, p, _, yp in perms}
        nrows = []
        for (t, p), parts in pd.DataFrame(res, columns=["task", "perm", "rows", "score"]).groupby(["task", "perm"]):
            rr = np.concatenate(parts["rows"].to_list())
            ss = np.concatenate(parts["score"].to_list())
            yp = ypd[(t, p)][rr]
            sub = pd.DataFrame({"y": yp, "score": ss, "video_id": df["video_id"].to_numpy()[rr]})
            v = sub.groupby("video_id").agg(score=("score", "mean"), y=("y", "first"))
            nrows.append({"task": t, "perm": p, "auc_frame": auc(yp, ss), "auc_video": auc(v["y"], v["score"])})
        null = pd.DataFrame(nrows)
        atomic_write_df(null, out / "null.csv")
        obs = metrics[(metrics["model"] == "logreg") & (metrics["feature_set"] == "all")
                      & (metrics["train_level"] == nl) & (metrics["test_level"] == nl)].set_index("task")
        srows = []
        for t, g in null.groupby("task"):
            r = {"task": t, "level": nl, "n_null": len(g)}
            for mcol in ("auc_frame", "auc_video"):
                o = obs.loc[t, f"{mcol}_avgscore"] if t in obs.index else np.nan
                r.update({f"{mcol}_observed": o, f"{mcol}_null_mean": g[mcol].mean(),
                          f"{mcol}_null_q95": g[mcol].quantile(0.95),
                          f"{mcol}_p": (1 + (g[mcol] >= o).sum()) / (1 + len(g))})
            srows.append(r)
        null_summary = pd.DataFrame(srows)
        atomic_write_df(null_summary, out / "null_summary.csv")
        log.info("permutation null: %d permutations x %d tasks (%.0fs)", int(cc["n_null"]), len(masks), time.time() - t0)

    # ---- importance (standardised coefficients, all rows of a task x level) ------------------------
    t0 = time.time()
    fam_of = {c: f for f, cols in fam_cols.items() for c in cols}
    imp_units = [(t, lv, np.where(mask & (level == lv))[0]) for t, mask in masks.items() for lv in levels]
    res = Parallel(n_jobs=jobs, backend="loky", max_nbytes="1M")(
        delayed(lambda t, lv, *a: (t, lv, *_importance_unit(*a)))(t, lv, X, y, groups, rows, fs_idx["all"], cc, seed)
        for t, lv, rows in imp_units)
    imp_rows = []
    for t, lv, coef, info in res:
        for c, w in zip(all_cols, coef):
            imp_rows.append({"task": t, "level": lv, "feature": c, "family": fam_of[c], "coef": w, "C": info["C"]})
    imp = pd.DataFrame(imp_rows)
    imp["abs_coef"] = imp["coef"].abs()
    imp["rank"] = imp.groupby(["task", "level"])["abs_coef"].rank(ascending=False, method="first").astype(int)
    atomic_write_df(imp.sort_values(["task", "level", "rank"]), out / "importance.csv")
    share = imp.groupby(["task", "level", "family"])["abs_coef"].sum().reset_index()
    share["share"] = share["abs_coef"] / share.groupby(["task", "level"])["abs_coef"].transform("sum")
    share = share.merge(pd.Series({f: len(c) for f, c in fam_cols.items()}, name="n_features"),
                        left_on="family", right_index=True)
    share["share_of_features"] = share["n_features"] / len(all_cols)
    atomic_write_df(share, out / "family_share.csv")
    log.info("importance (%.0fs)", time.time() - t0)

    # ---- headline (within level) ----------------------------------------------------------------------
    w = metrics[metrics["within_level"]]
    lab = {("best_single", "all"): "best single feature", ("logreg", "all"): "all families (logreg)",
           ("hgb", "all"): "all families (boosting)"}
    lab.update({("logreg", f): f"{f} only (logreg)" for f in families})
    head = w[[(m, f) in lab for m, f in zip(w["model"], w["feature_set"])]].copy()
    head["config"] = [lab[(m, f)] for m, f in zip(head["model"], head["feature_set"])]
    head = head[["task", "test_level", "config", "auc_frame_mean_rep", "auc_frame_std_rep", "auc_frame_avgscore",
                 "auc_frame_lo", "auc_frame_hi", "auc_video_avgscore", "auc_video_lo", "auc_video_hi",
                 "auc_paired_avgscore", "n_videos"]].rename(columns={"test_level": "level"})
    atomic_write_df(head.sort_values(["task", "level", "auc_frame_avgscore"]), out / "headline.csv")

    branch_files = {f: branch_dir(cfg, f) / "features.parquet" for f in families}
    summary = {"n_crops": len(df), "n_features": {f: len(c) for f, c in fam_cols.items()},
               "n_split_pairs": int(len(set(groups))), "levels": levels, "train_levels": train_levels,
               "tasks": {t: int(m.sum()) for t, m in masks.items()}, "n_units": len(units), "n_jobs": jobs,
               "convergence_warnings": int(info_df.get("convergence_warnings", pd.Series(dtype=float)).fillna(0).sum()),
               "inputs_sha256": {f: _sha(p) for f, p in branch_files.items()},
               "git": git_state(REPO_ROOT), "config": cc, "seconds": round(time.time() - t_start, 1)}
    atomic_write_json(summary, out / "summary.json")
    log.info("combination done in %.0fs", time.time() - t_start)
    return summary
