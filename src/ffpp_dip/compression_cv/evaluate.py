"""Grouped CV across compression levels, metrics per (train level, test level), cluster bootstrap.

Folds. Split pairs are dealt into folds exactly as in `combination_cv.evaluate.fold_assignment` (same seed ->
same assignment as II.17). A split pair is held out at EVERY level at once: the crops of a held-out pair at
c0, c23 and c40 are all test crops, and no crop of that pair at any level is used for training. The leakage
audit (group / video / target / face identity) is therefore run between the training crops and the test
crops of all levels - a c23 copy of a training identity can never be scored as "unseen".

Fits. For seed s, fold k, training level L (c0 | c23 | c40 | mixed = all levels pooled) and task t, each
model is fitted on the task's crops at level L outside fold k (`combination_cv.models`: fold-internal
imputation, scaling, single-feature selection and LR penalty tuning) and scores the task's crops of fold k
at every level. Test level == L gives the within-level estimate, test level != L the cross-compression
transfer; both come from the same fit.

Importance. Grouped permutation importance (`combination_cv.evaluate.permutation_importance`) of the
four-family LR / GBM on the held-out crops of the training level (within level only).
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from ..combination_cv.data import task_mask
from ..combination_cv.evaluate import audit, inner_folds, metrics_table, permutation_importance
from ..combination_cv.models import auc, fit_gbm, fit_lr, fit_single

log = logging.getLogger(__name__)

LEAK_KEYS = ("group_overlap", "video_overlap", "target_overlap", "identity_overlap")


def own_set(task: str) -> str:
    return "any" if task == "any" else f"matched:{task}"


def run_fold_xc(X: np.ndarray, meta: pd.DataFrame, fsets: dict[str, np.ndarray], fam_groups: dict[str, np.ndarray],
                cfg: dict, seed: int, fold: int, fold_of: dict, train_level: str, tasks: list[str],
                specs: list[tuple[str, str]], y: np.ndarray | None = None, importance: bool = False) -> dict:
    t0 = time.time()
    y = meta["label"].to_numpy() if y is None else y
    grp = meta["group_id"].to_numpy()
    lvl = meta["compression"].to_numpy()
    vids = meta["video_id"].to_numpy()
    test = np.array([fold_of[g] == fold for g in grp])
    at_level = np.ones(len(meta), bool) if train_level == "mixed" else (lvl == train_level)
    preds, fits, imps, audits = [], [], [], []
    for task in tasks:
        tmask = task_mask(meta, task, cfg["methods"])
        tr = np.flatnonzero(tmask & ~test & at_level)
        ev = np.flatnonzero(tmask & test)                       # task crops of the held-out pairs, ALL levels
        a = audit(meta, tr, ev)
        audits.append({"seed": seed, "fold": fold, "train_level": train_level, "task": task, **a})
        if any(a[k] for k in LEAK_KEYS):
            raise AssertionError(f"leakage seed {seed} fold {fold} level {train_level} task {task}: {a}")
        ytr = y[tr]
        if len(np.unique(ytr)) < 2:
            continue
        inner = [(i, j) for i, j in inner_folds(grp[tr], cfg["inner_splits"], seed * 1000 + fold + 1)
                 if len(np.unique(ytr[i])) == 2 and len(np.unique(ytr[j])) == 2]
        ev_imp = ev[lvl[ev] == train_level] if train_level != "mixed" else ev[:0]
        for fset, model in specs:
            cols = fsets[fset]
            if model == "single":
                f = fit_single(X[tr], ytr, cols, seed)
            elif model == "lr":
                f = fit_lr(X[tr], ytr, cols, inner, cfg["lr"]["c_grid"], seed)
            else:
                f = fit_gbm(X[tr], ytr, cols, cfg["gbm"], seed)
            preds.append(pd.DataFrame({"seed": np.int32(seed), "fold": np.int8(fold), "train_level": train_level,
                                       "task": task, "fset": fset, "model": model, "row": ev.astype(np.int32),
                                       "score": f.score(X[ev]).astype(np.float32)}))
            rec = {"seed": seed, "fold": fold, "train_level": train_level, "task": task, "fset": fset, "model": model,
                   "C": f.C, "inner_auc": f.inner_auc, "n_features": len(f.cols), "n_train": len(tr)}
            if model == "single":
                rec["feature"] = int(f.cols[0])
                rec["train_auc"] = f.train_auc
            if model == "lr" and fset == "all" and importance:
                rec["coef"] = dict(zip(f.cols.tolist(), f.coef().tolist()))
            fits.append(rec)
            if importance and model in ("lr", "gbm") and fset == "all" and len(ev_imp):
                imps += permutation_importance(f, X[ev_imp], y[ev_imp], vids[ev_imp], fam_groups,
                                               cfg["importance_repeats"], seed * 100 + fold,
                                               {"seed": seed, "fold": fold, "train_level": train_level, "task": task,
                                                "model": model})
    log.info("seed %d fold %d train %s: %d fits in %.0fs", seed, fold, train_level, len(fits), time.time() - t0)
    return {"preds": preds, "fits": fits, "imps": imps, "audits": audits}


def metrics_xc(preds: pd.DataFrame, meta: pd.DataFrame, methods: list[str], levels: list[str],
               y_by_train_level: dict[str, np.ndarray] | None = None, own_only: bool = False) -> pd.DataFrame:
    """Metrics per (seed, train_level, task, fset, model, test_level, eval_set) from pooled held-out scores.
    Method tasks are evaluated on their own set; the 'any' model also on each method's matched set.
    `y_by_train_level` replaces the labels AT THE TRAINING LEVEL (permutation null); other levels keep the
    true labels, so a null model's transfer AUC is computed against the truth."""
    lvl = meta["compression"].to_numpy()
    y_true = meta["label"].to_numpy()
    out = []
    for tl, p_tl in preds.groupby("train_level", observed=True, sort=False):
        for L in levels:
            p = p_tl[lvl[p_tl["row"].to_numpy()] == L]
            if p.empty:
                continue
            y = y_true
            if y_by_train_level is not None and L == tl and tl in y_by_train_level:
                y = y_by_train_level[tl]
            m = metrics_table(p.drop(columns="train_level"), meta, methods, y=y, own_only=own_only)
            if m.empty:
                continue
            keep = (m["eval_set"] == np.where(m["task"] == "any", "any", "matched:" + m["task"])) | (m["task"] == "any")
            out.append(m[keep].assign(train_level=str(tl), test_level=L))
    if not out:
        return pd.DataFrame()
    m = pd.concat(out, ignore_index=True)
    m["within_level"] = m["train_level"] == m["test_level"]
    return m


# --------------------------------------------------------------------------------------------- bootstrap
def _video_means(meta: pd.DataFrame, rows: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"v": meta["video_id"].to_numpy()[rows], "g": meta["group_id"].to_numpy()[rows],
                      "y": meta["label"].to_numpy()[rows]})
    for k in range(scores.shape[1]):
        d[k] = scores[:, k]
    return d.groupby("v", sort=False).agg({"g": "first", "y": "first", **{k: "mean" for k in range(scores.shape[1])}})


def cluster_bootstrap(meta: pd.DataFrame, rows: np.ndarray, scores: dict[str, np.ndarray],
                      contrasts: list[tuple[str, str]], n_boot: int, seed: int) -> list[dict]:
    """Frame and video AUC of several score vectors on the SAME rows, with 95% percentile intervals from one
    shared resampling of split pairs (so contrasts a - b get intervals too)."""
    names = list(scores)
    S = np.column_stack([scores[n] for n in names]).astype(np.float64)
    y = meta["label"].to_numpy()[rows]
    g = meta["group_id"].to_numpy()[rows]
    vm = _video_means(meta, rows, S)
    levels = {"frame": (g, y, S), "video": (vm["g"].to_numpy(), vm["y"].to_numpy(), vm[list(range(len(names)))].to_numpy())}
    rng = np.random.default_rng(seed)
    groups = np.unique(g)
    draws = [rng.integers(0, len(groups), len(groups)) for _ in range(n_boot)]
    out = []
    for unit, (gu, yu, Su) in levels.items():
        idx_of = {gr: np.flatnonzero(gu == gr) for gr in groups}
        est = np.array([auc(yu, Su[:, k]) for k in range(len(names))])
        B = np.full((n_boot, len(names)), np.nan)
        for b, dr in enumerate(draws):
            ix = np.concatenate([idx_of[groups[i]] for i in dr])
            if len(np.unique(yu[ix])) < 2:
                continue
            B[b] = [auc(yu[ix], Su[ix, k]) for k in range(len(names))]
        for k, n in enumerate(names):
            lo, hi = np.nanquantile(B[:, k], [0.025, 0.975])
            out.append({"unit": unit, "kind": "auc", "name": n, "estimate": est[k], "ci_low": lo, "ci_high": hi})
        for a, b in contrasts:
            if a not in names or b not in names:
                continue
            ia, ib = names.index(a), names.index(b)
            d = B[:, ia] - B[:, ib]
            lo, hi = np.nanquantile(d, [0.025, 0.975])
            out.append({"unit": unit, "kind": "difference", "name": f"{a} - {b}", "estimate": est[ia] - est[ib],
                        "ci_low": lo, "ci_high": hi, "share_boot_gt0": float(np.nanmean(d > 0))})
    return out
