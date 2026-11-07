"""Real vs. manipulated comparison of resampling measurements (matched match_key pairs).

Outputs (<outputs.dir>/resampling/comparison/):
  comparison_<level>.csv  continuous measurements (min log10 NFA, peak fractions, n_sig, ...) per
                          (source, method): paired effect sizes and tests (stats/effects.py)
  detection_rates.csv     per (source, category, decision rule): detection rate with Wilson 95% CI
  mcnemar.csv             per (source, method, rule): paired real/fake detections, discordant counts
                          b = fake detected & real not, c = real detected & fake not, exact two-sided
                          McNemar p = binomtest(b, b + c, 0.5)
  positive_control.csv    control source only: share of crops detected and share whose most
                          significant distance is the expected +-crop_side (mod 224) distance
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

from ..analysis.runner import branch_dir, load_features
from ..stats.effects import compare_table
from ..stats.paired import paired_table
from ..utils.io import atomic_write_df, atomic_write_json

log = logging.getLogger(__name__)
CONTINUOUS = ("lognfa_min", "lognfa_min_v", "lognfa_min_h", "lognfa_min_cv_v", "lognfa_min_cv_h",
              "peak_frac_max_v", "peak_frac_max_h", "n_sig_cv_v", "n_sig_cv_h", "n_sig_v", "n_sig_h",
              "d_ratio_cv_v", "d_ratio_cv_h")
RULES = ("detected_eps", "detected_ref")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def _ok(feats: pd.DataFrame, src: str) -> pd.DataFrame:
    col = f"rs_{src}_status"
    return feats[feats[col] == "ok"] if col in feats.columns else feats.iloc[0:0]


def detection_rates(feats: pd.DataFrame, sources) -> pd.DataFrame:
    rows = []
    for src in sources:
        f = _ok(feats, src)
        cat = np.where(f["role"] == "original", "original", f["method"])
        for c in sorted(set(cat)):
            g = f[cat == c]
            for rule in RULES:
                col = f"rs_{src}_{rule}"
                if col not in g.columns:
                    continue
                v = g[col].dropna()
                k, n = int(v.sum()), int(len(v))
                lo, hi = wilson(k, n)
                rows.append({"source": src, "category": c, "rule": rule, "n": n, "detected": k,
                             "rate": k / n if n else np.nan, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def mcnemar(feats: pd.DataFrame, sources) -> pd.DataFrame:
    rows = []
    for src in sources:
        f = _ok(feats, src)
        cols = [f"rs_{src}_{r}" for r in RULES if f"rs_{src}_{r}" in f.columns]
        if not cols:
            continue
        p = paired_table(f, cols, "frame")
        for method, g in p.groupby("method", sort=True):
            for col in cols:
                rr, ff = g[f"{col}__real"], g[f"{col}__fake"]
                keep = rr.notna() & ff.notna()
                rr, ff = rr[keep].astype(bool), ff[keep].astype(bool)
                b, c = int((ff & ~rr).sum()), int((rr & ~ff).sum())
                pval = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c > 0 else 1.0
                rows.append({"source": src, "method": method, "rule": col.split(f"rs_{src}_")[1], "n_pairs": int(keep.sum()),
                             "both": int((ff & rr).sum()), "neither": int((~ff & ~rr).sum()),
                             "fake_only_b": b, "real_only_c": c, "p_mcnemar_exact": pval})
    return pd.DataFrame(rows)


def positive_control(feats: pd.DataFrame) -> pd.DataFrame:
    f = _ok(feats, "control")
    if f.empty:
        return pd.DataFrame()
    cat = np.where(f["role"] == "original", "original", f["method"])
    rows = []
    for c in sorted(set(cat)):
        g = f[cat == c]
        rows.append({"category": c, "n": len(g), "detected_eps": float(g["rs_control_detected_eps"].mean()),
                     "d_star_is_expected": float(g["rs_control_d_star_is_expected"].mean()),
                     "median_lognfa_at_expected": float(g["rs_control_lognfa_at_expected"].median())})
    return pd.DataFrame(rows)


def run_compare(cfg: dict) -> dict[str, pd.DataFrame]:
    rs = cfg["resampling"]
    c = rs["compare"]
    feats = load_features(cfg, "resampling")
    out = branch_dir(cfg, "resampling") / "comparison"
    results: dict[str, pd.DataFrame] = {}
    for level in c["levels"]:
        parts = []
        for src in rs["sources"]:
            f = _ok(feats, src)
            cols = [f"rs_{src}_{x}" for x in CONTINUOUS if f"rs_{src}_{x}" in f.columns]
            if f.empty or not cols:
                continue
            comp = compare_table(paired_table(f, cols, level), cols, ("method",), float(c["fdr_alpha"]))
            comp.insert(0, "source", src)
            parts.append(comp)
        comp = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        atomic_write_df(comp, out / f"comparison_{level}.csv")
        results[level] = comp
    results["detection_rates"] = detection_rates(feats, rs["sources"])
    results["mcnemar"] = mcnemar(feats, rs["sources"])
    atomic_write_df(results["detection_rates"], out / "detection_rates.csv")
    atomic_write_df(results["mcnemar"], out / "mcnemar.csv")
    if "control" in rs["sources"]:
        results["positive_control"] = positive_control(feats)
        atomic_write_df(results["positive_control"], out / "positive_control.csv")
    atomic_write_json({
        "sources": list(rs["sources"]), "variant": rs["variant"], "epsilon": rs["epsilon"],
        "status_counts": {src: feats[f"rs_{src}_status"].value_counts().to_dict() for src in rs["sources"]
                          if f"rs_{src}_status" in feats.columns},
        "note": "real-vs-fake comparison of a contrario resampling measurements; thresholds other than "
                "epsilon=1 come from the reference code and are not calibrated for face crops",
    }, out / "summary.json")
    log.info("resampling compare: %d detection-rate rows, %d McNemar rows", len(results["detection_rates"]),
             len(results["mcnemar"]))
    return results
