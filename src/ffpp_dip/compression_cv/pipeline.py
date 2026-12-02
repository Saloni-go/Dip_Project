"""Orchestration: assemble all levels -> grouped CV per training level (several seeds) -> metrics per
(train level, test level) -> cluster bootstrap -> contribution by level -> permutation null -> retention comparison.

Outputs (<out_dir>/runs/<run_name>/; a new directory, refuses to overwrite unless force=True):
  config.json, provenance.json, assembly.json, catalog.csv, rows.parquet
  leakage_audit.csv              every (seed, fold, train level, task): overlaps with the test crops of ALL levels
  predictions.parquet, fits.csv  held-out scores; per fit: C, inner AUC, features, training crops
  metrics_by_seed.csv            frame / video / paired AUCs per seed, train level, test level, task, fset, model
  metrics_summary.csv            mean and SD over seeds
  within_level.csv               own task, train level = test level (item 1)
  transfer.csv                   own task, every train level x test level, all four families and best single (item 2)
  bootstrap.csv                  seed-averaged scores: AUC and contrasts with 95% cluster-bootstrap intervals
  lofo_by_level.csv              leave-one-family-out within each level (item 3)
  importance_groups.csv          grouped permutation importance within each level (families, sub-families)
  coef_families.csv              share of |standardised LR coefficients| per family, task and level
  single_best.csv                feature chosen by the training folds per level
  null_by_perm.csv, null_summary.csv   label-permutation null per training level (within level and transfer)
  statistical_cells.csv          II.6 statistics per method x family x level (if the evaluation run is available)
  contribution_by_level.csv      predictive contribution per method x family x level
  retention_comparison.csv       statistical vs predictive retention, agreement labels (c23, c40)
  retention_correlation.csv      Spearman correlations over method x family cells
"""
from __future__ import annotations

import hashlib
import logging
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import delayed

from ..combination_cv.data import attach_groups, load_split_pairs, task_mask
from ..combination_cv.evaluate import fold_assignment, permute_labels
from ..combination_cv.pipeline import _parallel, feature_sets, lofo
from ..config import resolve_path
from ..utils.io import atomic_write_df, atomic_write_json, git_state
from . import retention as ret
from .data import FAMILY_ORDER, LEVEL_ORDER, assemble_levels, branch_paths
from .evaluate import cluster_bootstrap, metrics_xc, own_set, run_fold_xc

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[3]
SUMMARY_KEYS = ["train_level", "test_level", "task", "fset", "model", "eval_set"]


def run_dir(cc: dict) -> Path:
    return resolve_path(cc["out_dir"]) / "runs" / cc["run_name"]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def summarise(by_seed: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in ("frame_auc", "video_auc", "paired_auc", "paired_video_auc") if m in by_seed]
    g = by_seed.groupby(SUMMARY_KEYS, observed=True)
    out = g[metrics].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_seeds"] = g.size()
    out = out.join(g[["n_crops", "n_videos"]].first())
    return out.reset_index()


def own_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["eval_set"] == np.where(df["task"] == "any", "any", "matched:" + df["task"])]


def specs_for(train_level: str, specs: list[tuple[str, str]], cc: dict) -> list[tuple[str, str]]:
    if train_level != "mixed":
        return specs
    keep = set(cc.get("mixed_fsets", ["single_best", "all"]))
    return [s for s in specs if s[0] in keep]


def run(cc: dict, force: bool = False, do_null: bool = True) -> Path:
    rd = run_dir(cc)
    if rd.exists() and any(rd.iterdir()) and not force:
        raise FileExistsError(f"{rd} exists - use another run_name or --force (replaces this run only)")
    rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    in_dir = resolve_path(cc["inputs_dir"])
    fams = cc.get("families", FAMILY_ORDER)
    levels = [lv for lv in LEVEL_ORDER if lv in cc.get("levels", LEVEL_ORDER)]
    paths = branch_paths(in_dir, fams, cc.get("branch_dirs"))
    df, catalog, asm = assemble_levels(paths, levels, cc.get("exclude_patterns"))
    df, grp = attach_groups(df, load_split_pairs(resolve_path(cc["splits_dir"])))
    asm["grouping"] = grp
    import scipy
    import sklearn
    atomic_write_json(cc, rd / "config.json")
    atomic_write_json({"git": git_state(REPO), "python": platform.python_version(), "numpy": np.__version__,
                       "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                       "host": platform.node(), "inputs": {f: {"path": str(p), "sha256": _sha(p)} for f, p in paths.items()}},
                      rd / "provenance.json")
    atomic_write_json(asm, rd / "assembly.json")
    atomic_write_df(catalog, rd / "catalog.csv")
    log.info("assembled %d crops (%s) x %d features, %d groups", len(df), asm["n_crops_per_level"], len(catalog),
             grp["n_groups"])

    feats = catalog["feature"].tolist()
    X = df[feats].to_numpy(np.float64)
    meta = df.drop(columns=feats)
    atomic_write_df(meta.assign(row=np.arange(len(meta))), rd / "rows.parquet")
    fsets, specs, fam_groups = feature_sets(catalog, fams)
    tasks, methods, n_splits = cc["tasks"], cc["methods"], cc["n_splits"]
    train_levels = [tl for tl in cc.get("train_levels", levels + ["mixed"]) if tl in levels or tl == "mixed"]

    # ---- main grouped CV: seeds x folds x training levels
    jobs = []
    for seed in cc["seeds"]:
        fo = fold_assignment(meta["group_id"], n_splits, seed)
        for tl in train_levels:
            for fold in range(n_splits):
                jobs.append(delayed_fold(X, meta, fsets, fam_groups, cc, seed, fold, fo, tl, tasks,
                                         specs_for(tl, specs, cc), None, tl != "mixed"))
    out = _parallel(jobs, cc["n_jobs"])
    preds = pd.concat([p for o in out for p in o["preds"]], ignore_index=True)
    for c in ("train_level", "task", "fset", "model"):
        preds[c] = preds[c].astype("category")
    fits = pd.DataFrame([f for o in out for f in o["fits"]])
    imps = pd.DataFrame([i for o in out for i in o["imps"]])
    audits = pd.DataFrame([a for o in out for a in o["audits"]])
    del out
    atomic_write_df(preds, rd / "predictions.parquet")
    atomic_write_df(audits, rd / "leakage_audit.csv")
    by_seed = metrics_xc(preds, meta, methods, levels)
    atomic_write_df(by_seed, rd / "metrics_by_seed.csv")
    summ = summarise(by_seed)
    atomic_write_df(summ, rd / "metrics_summary.csv")
    o = own_rows(summ)
    within = o[o["train_level"] == o["test_level"]].rename(columns={"test_level": "level"}).drop(columns="train_level")
    atomic_write_df(within, rd / "within_level.csv")
    atomic_write_df(o[o["fset"].isin(["all", "single_best"])], rd / "transfer.csv")
    log.info("main CV done in %.0fs", time.time() - t0)

    # ---- contribution within each level
    parts = []
    for L in levels:
        b = by_seed[(by_seed["train_level"] == L) & (by_seed["test_level"] == L)].drop(
            columns=["train_level", "test_level", "within_level"])
        if len(b):
            parts.append(lofo(b, fams).assign(level=L))
    lo = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    atomic_write_df(lo, rd / "lofo_by_level.csv")
    ig = pd.DataFrame()
    if len(imps):
        ig = imps.groupby(["train_level", "task", "model", "group"]).agg(
            n_cols=("n_cols", "first"), base_frame_auc=("base_frame_auc", "mean"),
            drop_frame_auc_mean=("drop_frame_auc", "mean"), drop_frame_auc_sd=("drop_frame_auc", "std"),
            drop_video_auc_mean=("drop_video_auc", "mean"), drop_video_auc_sd=("drop_video_auc", "std")).reset_index()
        ig = ig.rename(columns={"train_level": "level"})
        ig["kind"] = np.where(ig["group"].isin(fams), "family", "subfamily")
        atomic_write_df(ig, rd / "importance_groups.csv")
    _coef_families(fits, catalog, rd)
    _single_best(fits, catalog, rd)
    fits.drop(columns=[c for c in ("coef",) if c in fits]).to_csv(rd / "fits.csv", index=False)

    # ---- cluster bootstrap on seed-averaged scores
    _bootstrap(preds, meta, cc, levels, train_levels, fams, rd)
    del preds

    # ---- permutation null
    if do_null and cc.get("null", {}).get("n_permutations", 0) > 0:
        _null(X, meta, fsets, fam_groups, cc, by_seed, levels, rd)

    # ---- statistical retention vs predictive contribution
    _retention(cc, catalog, within, lo, ig, fams, levels, rd)
    log.info("compression_cv run done in %.0fs -> %s", time.time() - t0, rd)
    return rd


def delayed_fold(*args):
    return delayed(run_fold_xc)(*args)


def _bootstrap(preds, meta, cc, levels, train_levels, fams, rd):
    bc = cc.get("bootstrap", {})
    n_boot = int(bc.get("n_boot", 1000))
    if n_boot <= 0:
        return
    avg = preds.groupby(["train_level", "task", "fset", "model", "row"], observed=True)["score"].mean().reset_index()
    lvl = meta["compression"].to_numpy()
    rows_out = []
    for task in cc["tasks"]:
        tm = task_mask(meta, task, cc["methods"])
        a = avg[avg["task"] == task]
        for L in levels:
            rows = np.flatnonzero(tm & (lvl == L))
            scores = {}
            for (tl, fset, model), g in a.groupby(["train_level", "fset", "model"], observed=True):
                if fset not in ["all", "single_best"] + fams:
                    continue
                if tl != L and fset not in ("all", "single_best"):
                    continue
                s = g.set_index("row")["score"].reindex(rows).to_numpy()
                if np.isnan(s).any():
                    continue
                name = f"{'within' if tl == L else 'from_' + str(tl)}:{fset}:{model}"
                scores[name] = s
            if not scores:
                continue
            contrasts = [("within:all:lr", "within:single_best:single"), ("within:all:gbm", "within:single_best:single"),
                         ("within:all:gbm", "within:all:lr")]
            contrasts += [("within:all:lr", f"from_{tl}:all:lr") for tl in train_levels if tl != L]
            contrasts += [("within:all:gbm", f"from_{tl}:all:gbm") for tl in train_levels if tl != L]
            for r in cluster_bootstrap(meta, rows, scores, contrasts, n_boot, int(bc.get("seed", 2026))):
                rows_out.append({"task": task, "test_level": L, **r})
    atomic_write_df(pd.DataFrame(rows_out), rd / "bootstrap.csv")


def _null(X, meta, fsets, fam_groups, cc, by_seed, levels, rd):
    nc = cc["null"]
    methods, n_splits = cc["methods"], cc["n_splits"]
    lvl = meta["compression"].to_numpy()
    jobs, keys = [], []
    for tl in [t for t in nc.get("train_levels", levels) if t in levels]:
        for model in nc["models"]:
            n_perm = nc["n_permutations"] if model != "gbm" else nc.get("gbm_permutations", nc["n_permutations"])
            for task in cc["tasks"]:
                rows = np.flatnonzero(task_mask(meta, task, methods) & (lvl == tl))
                for p in range(n_perm):
                    seed = 10_000 + p
                    y = permute_labels(meta, rows, seed)
                    fo = fold_assignment(meta["group_id"], n_splits, seed)
                    for fold in range(n_splits):
                        jobs.append(delayed_fold(X, meta, fsets, fam_groups, cc, seed, fold, fo, tl, [task],
                                                 [(nc["fset"], model)], y, False))
                        keys.append((tl, model, task, p, y))
    out = _parallel(jobs, cc["n_jobs"])
    by = {}
    for (tl, model, task, p, y), o in zip(keys, out):
        by.setdefault((tl, model, task, p), (y, []))[1].extend(o["preds"])
    rows = []
    for (tl, model, task, p), (y, parts) in by.items():
        if not parts:
            continue
        m = metrics_xc(pd.concat(parts, ignore_index=True), meta, methods, levels, y_by_train_level={tl: y},
                       own_only=True)
        if len(m):
            m = m[m["eval_set"] == own_set(task)]
            rows += [{**r, "permutation": p} for r in m.to_dict("records")]
    null = pd.DataFrame(rows)
    atomic_write_df(null, rd / "null_by_perm.csv")
    if null.empty:
        return
    obs = own_rows(by_seed[by_seed["fset"] == nc["fset"]])
    summ = []
    for (tl, tst, task, model), g in null.groupby(["train_level", "test_level", "task", "model"]):
        o = obs[(obs["train_level"] == tl) & (obs["test_level"] == tst) & (obs["task"] == task) & (obs["model"] == model)]
        for m in ("frame_auc", "video_auc"):
            ov, v = o[m].mean(), g[m].dropna().to_numpy()
            if not len(v):
                continue
            summ.append({"train_level": tl, "test_level": tst, "task": task, "model": model, "fset": nc["fset"],
                         "metric": m, "observed_mean": ov, "null_mean": v.mean(), "null_sd": v.std(ddof=1),
                         "null_q95": np.quantile(v, 0.95), "null_max": v.max(), "n_permutations": len(v),
                         "p_empirical": (1 + (v >= ov).sum()) / (len(v) + 1)})
    atomic_write_df(pd.DataFrame(summ), rd / "null_summary.csv")


def _coef_families(fits, catalog, rd):
    if "coef" not in fits:
        return
    rows = []
    for r in fits.dropna(subset=["coef"]).to_dict("records"):
        if isinstance(r["coef"], dict):
            rows += [{"level": r["train_level"], "task": r["task"], "seed": r["seed"], "fold": r["fold"], "j": int(j),
                      "coef": c} for j, c in r["coef"].items()]
    if not rows:
        return
    c = pd.DataFrame(rows)
    c["abs"] = c["coef"].abs()
    f = c.groupby(["level", "task", "j"]).agg(coef_mean=("coef", "mean"), abs_coef_mean=("abs", "mean"),
                                              sign_consistency=("coef", lambda v: float((v > 0).mean()))).reset_index()
    f["feature"] = catalog["feature"].to_numpy()[f["j"]]
    f["family"] = catalog["family"].to_numpy()[f["j"]]
    f = f.drop(columns="j").sort_values(["level", "task", "abs_coef_mean"], ascending=[True, True, False])
    atomic_write_df(f.groupby(["level", "task"]).head(25), rd / "coef_top_features.csv")
    fam = f.groupby(["level", "task", "family"])["abs_coef_mean"].agg(["sum", "count"]).reset_index()
    fam["share_abs_coef"] = fam["sum"] / fam.groupby(["level", "task"])["sum"].transform("sum")
    atomic_write_df(fam.rename(columns={"sum": "sum_abs_coef", "count": "n_features"}), rd / "coef_families.csv")


def _single_best(fits, catalog, rd):
    s = fits[fits["model"] == "single"].copy()
    if s.empty:
        return
    s["feature_name"] = catalog["feature"].to_numpy()[s["feature"].astype(int)]
    s["family"] = catalog["family"].to_numpy()[s["feature"].astype(int)]
    freq = s.groupby(["train_level", "task", "feature_name", "family"]).agg(
        times_chosen=("fold", "size"), train_auc_mean=("train_auc", "mean")).reset_index()
    tot = s.groupby(["train_level", "task"]).size()
    freq["share_of_folds"] = freq["times_chosen"] / tot.reindex(pd.MultiIndex.from_frame(freq[["train_level", "task"]])).to_numpy()
    atomic_write_df(freq.sort_values(["train_level", "task", "times_chosen"], ascending=[True, True, False]),
                    rd / "single_best.csv")


def _retention(cc, catalog, within, lo, ig, fams, levels, rd):
    rc = cc.get("statistics", {})
    pred = ret.predictive_cells(within, lo, ig[ig["kind"] == "family"] if len(ig) else None, fams,
                                rc.get("metric", "frame_auc"))
    atomic_write_df(pred, rd / "contribution_by_level.csv")
    base = resolve_path(cc["inputs_dir"])
    rel = lambda k: (base / rc[k]) if rc.get(k) else None          # relative to inputs_dir (absolute paths kept)
    eff, stab = ret.load_statistics(rel("effects"), rel("stability"))
    if eff is None:
        return
    ref = rc.get("reference_level", "c0")
    stat = ret.statistical_cells(eff, stab, catalog, levels, ref)
    atomic_write_df(stat, rd / "statistical_cells.csv")
    cells = pred.merge(stat, on=["method", "family", "level"], how="left")
    cmp = ret.compare(stat, pred, ref, float(rc.get("keep_min", 0.5)))
    atomic_write_df(cmp, rd / "retention_comparison.csv")
    atomic_write_df(ret.correlations(cmp, cells), rd / "retention_correlation.csv")
