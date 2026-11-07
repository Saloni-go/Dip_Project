"""Per-crop summary measurements of a DetectionResult (columns rs_<source>_<stat>).

For every NFA curve a in {v, h, cv_v, cv_h} (log10 NFA(d), d = 0..N-1):
  lognfa_min_<a>    min_d log10 NFA(d)                     strength of the most significant distance
  d_star_<a>        argmin_d NFA(d)                         most significant distance
  d_ratio_<a>       d_star / N                              position as a fraction of the spectrum period
  n_sig_<a>         #{d : NFA(d) < epsilon}                 number of validated distances
  peak_frac_max_<a> max_d k(d) / #P                         (only v, h) largest share of patches whose
                                                            correlation peaks at one distance; 1/(2r+1) under H0
Decisions:
  detected_eps      min over the decision curves of NFA < epsilon     (paper decision rule)
  detected_ref      min log10 NFA < reference threshold of the preprocessing
                    (reference code LOG_THRESHOLDS: rank -5, tv -7, none -17; calibrated by the authors
                    for 1% FPR on 600x600 Raise-1k images - NOT calibrated for face crops)
  decision curves: cv_v and cv_h when cross validation is on, else v and h.
Also: N_v, N_h (image size), n_patches, n_tests, tv_iterations.
Positive control (224x224 crops, known resize from crop_side to 224 per axis):
  lognfa_at_expected   min log10 NFA (decision curves) over expected_distances(crop_side, 224)
  d_star_is_expected   1 if the global d_star of the decision curve is one of those distances
"""
from __future__ import annotations

import numpy as np

from .detector import DetectionResult, expected_distances

LOG_FLOOR = -300.0
AXES = ("v", "h", "cv_v", "cv_h")


def log_nfa(nfa: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.maximum(np.log10(np.asarray(nfa, dtype=np.float64)), LOG_FLOOR)


def summarize(res: DetectionResult, epsilon: float, ref_log_threshold: float | None,
              resize_from: int | None = None) -> dict:
    out: dict = {"N_v": res.shape[0], "N_h": res.shape[1], "tv_iterations": res.preproc_info.get("tv_iterations", np.nan)}
    for ax in AXES:
        if ax not in res.nfa:
            continue
        lg = log_nfa(res.nfa[ax])
        n = len(lg)
        d = int(np.argmin(lg))
        out[f"lognfa_min_{ax}"] = float(lg[d])
        out[f"d_star_{ax}"] = d
        out[f"d_ratio_{ax}"] = d / n
        out[f"n_sig_{ax}"] = int((res.nfa[ax] < epsilon).sum())
    for ax in ("v", "h"):
        if ax in res.details:
            det = res.details[ax]
            out[f"peak_frac_max_{ax}"] = float(det["counts"].max() / det["n_patches"])
            out["n_patches"] = det["n_patches"]
            out[f"n_tests_{ax}"] = det["n_tests"]
    dec = [a for a in ("cv_v", "cv_h") if a in res.nfa] or [a for a in ("v", "h") if a in res.nfa]
    best = min(out[f"lognfa_min_{a}"] for a in dec)
    out["lognfa_min"] = best
    out["detected_eps"] = float(best < np.log10(epsilon))
    out["detected_ref"] = float(best < ref_log_threshold) if ref_log_threshold is not None else np.nan
    if resize_from is not None:
        vals, hits = [], []
        for a in dec:
            n = len(res.nfa[a])
            exp = expected_distances(int(resize_from), n)
            lg = log_nfa(res.nfa[a])
            if exp:
                vals.append(float(lg[exp].min()))
            hits.append(int(np.argmin(lg)) in exp)
        out["lognfa_at_expected"] = min(vals) if vals else np.nan
        out["d_star_is_expected"] = float(any(hits))
    return out
