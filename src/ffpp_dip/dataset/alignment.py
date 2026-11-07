"""Temporal alignment check of original / manipulated pairs (empirical, per pair).

Why: the pipeline compares fake frame i with original frame i. FF++ fakes do not always have the
original's frame count (observed in the pilot: a fake <target>_<source> often has the SOURCE video's
length, and Face2Face fakes can be longer than their target original), so frame-index correspondence
must be verified, not assumed.

How: for n_frames frame indices i spread over the common range, compare the fake frame i with the
original frames i + o for offsets o in [-max_offset, max_offset] (plus the end-aligned offset
n_orig - n_fake when it lies outside that window). Frames are converted to grey and downscaled by
`downscale` (INTER_AREA); similarity = PSNR. Only the face differs between an aligned real/fake pair,
so the correct offset gives clearly the highest PSNR.
  zero_ok(i)   PSNR(o = 0) >= max_o PSNR(o) - tolerance_db
  aligned      share of sampled frames with zero_ok >= min_fraction
Output columns: frac_zero_ok, modal_best_offset, median_psnr0, median_psnr_best, aligned.
"""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..video.reader import iter_frames_at

log = logging.getLogger(__name__)


def _grey(bgr: np.ndarray, downscale: int) -> np.ndarray:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if downscale > 1:
        g = cv2.resize(g, (g.shape[1] // downscale, g.shape[0] // downscale), interpolation=cv2.INTER_AREA)
    return g.astype(np.float64)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def check_pair(orig: Path, fake: Path, n_orig: int, n_fake: int, s: dict) -> dict:
    n_common = min(n_orig, n_fake)
    K = int(s["max_offset"])
    offsets = set(range(-K, K + 1))
    end = n_orig - n_fake
    if abs(end) > K:
        offsets.add(end)
    idx = sorted({int(x) for x in np.linspace(K, max(K, n_common - 1 - K), int(s["n_frames"]))})
    fake_frames = {i: _grey(f, int(s["downscale"])) for i, f in iter_frames_at(fake, idx)}
    want = sorted({i + o for i in idx for o in offsets if 0 <= i + o < n_orig})
    orig_frames = {i: _grey(f, int(s["downscale"])) for i, f in iter_frames_at(orig, want)}
    ok, best_offsets, p0, pb = [], [], [], []
    for i, ff in fake_frames.items():
        ps = {o: _psnr(ff, orig_frames[i + o]) for o in offsets if (i + o) in orig_frames and orig_frames[i + o].shape == ff.shape}
        if 0 not in ps:
            continue
        best = max(ps, key=ps.get)
        best_offsets.append(best)
        p0.append(ps[0])
        pb.append(ps[best])
        ok.append(ps[0] >= ps[best] - float(s["tolerance_db"]))
    if not ok:
        return {"frac_zero_ok": np.nan, "aligned": False, "detail": "no comparable frames"}
    frac = float(np.mean(ok))
    return {"n_checked": len(ok), "frac_zero_ok": frac, "modal_best_offset": Counter(best_offsets).most_common(1)[0][0],
            "end_offset": end, "median_psnr0": float(np.median(p0)), "median_psnr_best": float(np.median(pb)),
            "aligned": frac >= float(s["min_fraction"]), "detail": ""}


def check_pairs(pairs: pd.DataFrame, root: str | Path, s: dict) -> pd.DataFrame:
    root = Path(root)
    rows = []
    for r in pairs[pairs["usable"].astype(bool)].to_dict("records"):
        try:
            res = check_pair(root / r["original_rel_path"], root / r["manipulated_rel_path"],
                             int(r["orig_n_frames"]), int(r["manip_n_frames"]), s)
        except Exception as exc:  # unreadable frame etc. -> not aligned, recorded
            res = {"aligned": False, "detail": f"{type(exc).__name__}: {exc}"}
        rows.append({"pair_id": r["pair_id"], "method": r["method"], "target_id": r["target_id"],
                     "source_id": r["source_id"], "orig_n_frames": r["orig_n_frames"],
                     "manip_n_frames": r["manip_n_frames"], **res})
        log.info("alignment %s: %s", r["pair_id"], {k: res.get(k) for k in ("frac_zero_ok", "modal_best_offset", "median_psnr0", "aligned")})
    return pd.DataFrame(rows)
