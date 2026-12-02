#!/usr/bin/env python3
"""Classical smoke-test baseline for real-vs-deepfake classification.

This is deliberately separate from the artifact-analysis pipeline.  It uses
only the already-extracted hand-crafted features and evaluates leave-one-target
out folds: all frames for a target video pair are held out together.

Use combination_analysis.py for performance estimates grouped by whole FF++
split pairs. Leave-one-target-out may put the same face donor in both folds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.config import load_config, resolve_path  # noqa: E402
from ffpp_dip.utils.io import atomic_write_df, atomic_write_json  # noqa: E402


PREFIXES = {"wavelet": "wav_", "spatial": "sp_", "resampling": "rs_", "colour": "col_"}


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties; NaN if one class is absent."""
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if not n_pos or not n_neg:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    i = 0
    while i < len(score):
        j = i + 1
        while j < len(score) and score[order[j]] == score[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float, max_iter: int = 100) -> np.ndarray:
    """Small Newton-Raphson logistic model; intercept is not regularised."""
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xb.shape[1], dtype=float)
    penalty = np.eye(Xb.shape[1]) * l2
    penalty[0, 0] = 0.0
    for _ in range(max_iter):
        z = np.clip(Xb @ w, -35, 35)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (Xb.T @ (p - y)) / len(y) + penalty @ w / len(y)
        curvature = p * (1.0 - p)
        hessian = (Xb.T * curvature) @ Xb / len(y) + penalty / len(y)
        step = np.linalg.solve(hessian + np.eye(len(w)) * 1e-9, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return w


def probabilities(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = np.clip(np.column_stack([np.ones(len(X)), X]) @ w, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def load_features(cfg: dict, families: list[str]) -> tuple[pd.DataFrame, list[str]]:
    out = resolve_path(cfg["outputs"]["dir"])
    merged: pd.DataFrame | None = None
    feature_names: list[str] = []
    ids = ["sample_id", "target_id", "source_id", "role", "method", "compression", "frame_index"]
    for family in families:
        path = out / family / "features.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run the {family} analysis first.")
        table = pd.read_parquet(path)
        features = [c for c in table.columns if c.startswith(PREFIXES[family]) and pd.api.types.is_numeric_dtype(table[c])]
        keep = [c for c in ids if c in table.columns] + features
        table = table[keep]
        merged = table if merged is None else merged.merge(table[["sample_id", *features]], on="sample_id", how="inner", validate="one_to_one")
        feature_names.extend(features)
    assert merged is not None
    if merged["role"].isna().any() or merged["target_id"].isna().any():
        raise ValueError("Feature tables are missing required role or target_id metadata.")
    return merged, feature_names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--families", nargs="+", default=list(PREFIXES), choices=list(PREFIXES))
    parser.add_argument("--top-k", type=int, default=32, help="Maximum features selected inside each training fold.")
    parser.add_argument("--l2", type=float, default=10.0, help="L2 regularisation strength for the logistic baseline.")
    parser.add_argument("--out", help="Override output directory (default: <outputs.dir>/classifier_baseline).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    table, features = load_features(cfg, args.families)
    table = table.copy()
    table["truth"] = np.where(table["role"].eq("manipulated"), "deepfake", "real")
    y = table["truth"].eq("deepfake").to_numpy(dtype=int)
    groups = table["target_id"].astype(str).to_numpy()
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 2:
        raise ValueError("Need at least two target IDs for leave-one-target-out evaluation.")

    X_all = table[features].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    rows, coefficient_rows, fold_rows = [], [], []
    for held_out in unique_groups:
        test = groups == held_out
        train = ~test
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            raise ValueError(f"Fold {held_out} does not contain both classes in train and test sets.")
        med = np.nanmedian(X_all[train], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X = np.where(np.isnan(X_all), med, X_all)
        mean, scale = X[train].mean(axis=0), X[train].std(axis=0)
        keep = scale > 1e-12
        X = (X[:, keep] - mean[keep]) / scale[keep]
        names = np.asarray(features)[keep]
        # Feature selection is fit on the training target(s) only.
        d = np.abs(X[train][y[train] == 1].mean(axis=0) - X[train][y[train] == 0].mean(axis=0))
        selected = np.argsort(-d)[: min(args.top_k, X.shape[1])]
        X = X[:, selected]
        names = names[selected]
        w = fit_logistic(X[train], y[train], args.l2)
        prob = probabilities(X[test], w)
        pred = (prob >= 0.5).astype(int)
        truth = y[test]
        accuracy = float((pred == truth).mean())
        tpr = float((pred[truth == 1] == 1).mean())
        tnr = float((pred[truth == 0] == 0).mean())
        fold_rows.append({"held_out_target": held_out, "n_train": int(train.sum()), "n_test": int(test.sum()),
                          "accuracy": accuracy, "balanced_accuracy": (tpr + tnr) / 2, "roc_auc": auc(truth, prob)})
        for name, coef in zip(names, w[1:]):
            coefficient_rows.append({"held_out_target": held_out, "feature": name, "coefficient": float(coef),
                                     "absolute_coefficient": float(abs(coef))})
        for index, probability, prediction in zip(np.flatnonzero(test), prob, pred):
            rows.append({**table.iloc[index][["sample_id", "target_id", "source_id", "method", "compression", "frame_index", "truth"]].to_dict(),
                         "held_out_target": held_out, "deepfake_probability": float(probability),
                         "prediction": "deepfake" if prediction else "real", "correct": bool(prediction == y[index])})

    predictions = pd.DataFrame(rows).sort_values("sample_id")
    folds = pd.DataFrame(fold_rows).sort_values("held_out_target")
    coefficients = pd.DataFrame(coefficient_rows).sort_values(["held_out_target", "absolute_coefficient"], ascending=[True, False])
    out = Path(args.out) if args.out else resolve_path(cfg["outputs"]["dir"]) / "classifier_baseline"
    atomic_write_df(predictions, out / "predictions.csv")
    atomic_write_df(folds, out / "fold_metrics.csv")
    atomic_write_df(coefficients, out / "fold_coefficients.csv")
    summary = {"method": "leave-one-target-out L2 logistic regression on hand-crafted features", "families": args.families,
               "n_samples": int(len(table)), "n_targets": len(unique_groups), "n_features_input": len(features),
               "top_k_per_fold": int(args.top_k), "mean_accuracy": float(folds["accuracy"].mean()),
               "mean_balanced_accuracy": float(folds["balanced_accuracy"].mean()), "mean_roc_auc": float(folds["roc_auc"].mean()),
               "warning": "Smoke test. Use the split-pair grouped combination analysis for performance estimates."}
    atomic_write_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=2))
    print("\nPer-fold metrics:\n", folds.to_string(index=False))
    print(f"\nWrote predictions and coefficients to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
