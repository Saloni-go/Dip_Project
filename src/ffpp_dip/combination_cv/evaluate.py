"""Grouped cross-validation, permutation null, metrics and importance.

Splits. For seed s the sorted split-pair groups are permuted with default_rng(s) and dealt into
`n_splits` folds; inner folds (LR tuning) deal the training groups with default_rng(s * 1000 + fold + 1).
The same assignment is used for every task, feature set and model of a seed (paired comparisons).
Never a random frame split. Every (seed, fold, task) split is audited for group / video / target /
face-identity (target or source id) overlap; any overlap aborts the run.

Scores. Every model scores ALL held-out crops (all categories), so one fit yields its own-task result
and its transfer to the other methods. For each seed the held-out scores of the folds are pooled
(each crop is held out exactly once) and the metrics computed:
  frame_auc   crop scores, real crops vs fake crops of the evaluation set (unpaired, one image)
  video_auc   mean crop score per video, real videos vs fake videos
  paired_auc  share of matched crop pairs (same match_key) with score(fake) > score(real) (+1/2 ties);
              requires the original - an upper bound on what a detector without reference could do
  paired_video_auc  the same with video-mean scores (fake video vs the original of its target)
Evaluation sets: matched:<M> = fakes of M + originals of the same targets; any = all crops.

Permutation null. Labels are permuted at the video level within each group (all crops of a video
keep one label; the class balance of every group is preserved), then the complete procedure
(fold-internal imputation, scaling, selection, tuning) is rerun on the permuted labels.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from .data import task_mask
from .models import auc, fit_gbm, fit_lr, fit_single

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------------- splits
def fold_assignment(groups, n_splits: int, seed: int) -> dict[str, int]:
    g = np.array(sorted(set(groups)))
    perm = np.random.default_rng(seed).permutation(len(g))
    return {str(g[p]): i % n_splits for i, p in enumerate(perm)}


def inner_folds(row_groups: np.ndarray, n: int, seed: int):
    g = np.array(sorted(set(row_groups)))
    n = min(n, len(g))
    perm = np.random.default_rng(seed).permutation(len(g))
    f_of = {str(g[p]): i % n for i, p in enumerate(perm)}
    f = np.array([f_of[str(x)] for x in row_groups])
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(n)]


def audit(meta: pd.DataFrame, tr: np.ndarray, te: np.ndarray) -> dict:
    a, b = meta.iloc[tr], meta.iloc[te]
    ids = lambda d: set(d["target_id"].astype(str)) | {s for s in d["source_id"].astype(str) if s}
    return {"n_train": int(len(tr)), "n_test": int(len(te)),
            "group_overlap": len(set(a["group_id"]) & set(b["group_id"])),
            "video_overlap": len(set(a["video_id"]) & set(b["video_id"])),
            "target_overlap": len(set(a["target_id"]) & set(b["target_id"])),
            "identity_overlap": len(ids(a) & ids(b))}


def permute_labels(meta: pd.DataFrame, rows: np.ndarray, seed: int) -> np.ndarray:
    """Video-level label permutation within groups, restricted to `rows`. Returns a full label vector."""
    rng = np.random.default_rng(seed)
    y = meta["label"].to_numpy().copy()
    sub = meta.iloc[rows]
    vids = sub.drop_duplicates("video_id")[["video_id", "group_id", "label"]]
    new = {}
    for _, g in vids.groupby("group_id"):
        new.update(dict(zip(g["video_id"], rng.permutation(g["label"].to_numpy()))))
    y[rows] = sub["video_id"].map(new).to_numpy()
    return y


# --------------------------------------------------------------------------------------------- fold job
def run_fold(X: np.ndarray, meta: pd.DataFrame, fsets: dict[str, np.ndarray], fam_groups: dict[str, np.ndarray],
             cfg: dict, seed: int, fold: int, fold_of: dict, tasks: list[str], specs: list[tuple[str, str]],
             y: np.ndarray | None = None, importance: bool = False, eval_all: bool = True) -> dict:
    t0 = time.time()
    y = meta["label"].to_numpy() if y is None else y
    grp = meta["group_id"].to_numpy()
    test = np.array([fold_of[g] == fold for g in grp])
    vids = meta["video_id"].to_numpy()
    preds, fits, imps, audits = [], [], [], []
    for task in tasks:
        tmask = task_mask(meta, task, cfg["methods"])
        tr = np.flatnonzero(tmask & ~test)
        ev = np.flatnonzero(test if eval_all else (tmask & test))
        ev_task = np.flatnonzero(tmask[ev])                       # positions within ev that belong to the task
        a = audit(meta, tr, ev)
        audits.append({"seed": seed, "fold": fold, "task": task, **a})
        if any(a[k] for k in ("group_overlap", "video_overlap", "target_overlap", "identity_overlap")):
            raise AssertionError(f"leakage seed {seed} fold {fold} task {task}: {a}")
        ytr = y[tr]
        if len(np.unique(ytr)) < 2:
            continue
        inner = [(i, j) for i, j in inner_folds(grp[tr], cfg["inner_splits"], seed * 1000 + fold + 1)
                 if len(np.unique(ytr[i])) == 2 and len(np.unique(ytr[j])) == 2]
        for fset, model in specs:
            cols = fsets[fset]
            if model == "single":
                f = fit_single(X[tr], ytr, cols, seed)
            elif model == "lr":
                f = fit_lr(X[tr], ytr, cols, inner, cfg["lr"]["c_grid"], seed)
            else:
                f = fit_gbm(X[tr], ytr, cols, cfg["gbm"], seed)
            s = f.score(X[ev])
            preds.append(pd.DataFrame({"seed": seed, "fold": fold, "task": task, "fset": fset, "model": model,
                                       "row": ev.astype(np.int32), "score": s.astype(np.float32)}))
            rec = {"seed": seed, "fold": fold, "task": task, "fset": fset, "model": model, "C": f.C,
                   "inner_auc": f.inner_auc, "n_features": len(f.cols)}
            if model == "single":
                rec["feature"] = int(f.cols[0])
                rec["train_auc"] = f.train_auc
            fits.append(rec)
            if importance and model in ("lr", "gbm") and fset == "all":
                if model == "lr":
                    coef = f.coef()
                    fits[-1]["coef"] = dict(zip(f.cols.tolist(), coef.tolist()))
                imps += permutation_importance(f, X[ev][ev_task], y[ev][ev_task], vids[ev][ev_task], fam_groups,
                                               cfg["importance_repeats"], seed * 100 + fold,
                                               {"seed": seed, "fold": fold, "task": task, "model": model})
    log.info("seed %d fold %d: %d fits in %.0fs", seed, fold, len(fits), time.time() - t0)
    return {"preds": preds, "fits": fits, "imps": imps, "audits": audits}


def _video_auc(y, s, vids):
    d = pd.DataFrame({"v": vids, "y": y, "s": s}).groupby("v").agg(y=("y", "first"), s=("s", "mean"))
    return auc(d["y"].to_numpy(), d["s"].to_numpy())


def permutation_importance(f, X, y, vids, groups: dict[str, np.ndarray], n_rep: int, seed: int, key: dict) -> list:
    """Drop in held-out frame / video AUC when the columns of a feature group are permuted JOINTLY
    (same row permutation for all its columns: within-group correlation kept, link to the label broken)."""
    rng = np.random.default_rng(seed)
    s0 = f.score(X)
    base_f, base_v = auc(y, s0), _video_auc(y, s0, vids)
    out = []
    for name, cols in groups.items():
        cols = np.intersect1d(cols, f.cols)
        if len(cols) == 0:
            continue
        df_, dv_ = [], []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            s = f.score(Xp)
            df_.append(base_f - auc(y, s))
            dv_.append(base_v - _video_auc(y, s, vids))
        out.append({**key, "group": name, "n_cols": int(len(cols)), "base_frame_auc": base_f,
                    "base_video_auc": base_v, "drop_frame_auc": float(np.mean(df_)),
                    "drop_video_auc": float(np.mean(dv_))})
    return out


# --------------------------------------------------------------------------------------------- metrics
def eval_sets(meta: pd.DataFrame, methods: list[str]) -> dict[str, np.ndarray]:
    out = {f"matched:{m}": task_mask(meta, m, methods) for m in methods}
    out["any"] = task_mask(meta, "any", methods)
    return out


def paired_auc(meta: pd.DataFrame, rows: np.ndarray, s: np.ndarray, level: str) -> float:
    """Fake vs its own original: crops matched by match_key (frame) or videos by target (video)."""
    d = meta.iloc[rows][["match_key", "target_id", "video_id", "role"]].assign(s=s)
    if level == "video":
        d = d.groupby(["video_id", "target_id", "role"], observed=True)["s"].mean().reset_index()
        key = "target_id"
    else:
        key = "match_key"
    real = d[d["role"] == "original"].drop_duplicates(key).set_index(key)["s"]
    fake = d[d["role"] == "manipulated"]
    r = real.reindex(fake[key]).to_numpy()
    ok = np.isfinite(r)
    if not ok.any():
        return float("nan")
    diff = fake["s"].to_numpy()[ok] - r[ok]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / ok.sum())


def metrics_table(preds: pd.DataFrame, meta: pd.DataFrame, methods: list[str], y: np.ndarray | None = None,
                  own_only: bool = False) -> pd.DataFrame:
    """One row per (seed, task, fset, model, eval_set) with the four AUCs from pooled held-out scores."""
    y = meta["label"].to_numpy() if y is None else y
    sets = eval_sets(meta, methods)
    vids = meta["video_id"].to_numpy()
    rows = []
    for (seed, task, fset, model), p in preds.groupby(["seed", "task", "fset", "model"], observed=True, sort=False):
        p = p.drop_duplicates("row")
        r_all, s_all = p["row"].to_numpy(), p["score"].to_numpy(np.float64)
        for es, m in sets.items():
            if own_only and es != ("any" if task == "any" else f"matched:{task}"):
                continue
            k = m[r_all]
            r, s = r_all[k], s_all[k]
            if len(np.unique(y[r])) < 2:
                continue
            rec = {"seed": seed, "task": task, "fset": fset, "model": model, "eval_set": es,
                   "frame_auc": auc(y[r], s), "video_auc": _video_auc(y[r], s, vids[r]),
                   "n_crops": int(len(r)), "n_videos": int(len(np.unique(vids[r])))}
            if not own_only:
                rec["paired_auc"] = paired_auc(meta, r, s, "frame")
                rec["paired_video_auc"] = paired_auc(meta, r, s, "video")
            rows.append(rec)
    return pd.DataFrame(rows)
