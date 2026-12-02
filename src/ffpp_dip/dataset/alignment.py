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


# ---- frame maps for datasets whose fakes are NOT index-aligned (DeepFakeDetection) ----------------------------
#
# DFD fakes are shorter than their originals and start at a pair-specific frame (offsets 0-150 frames observed,
# sometimes drifting within a video), so check_pair would mark most pairs misaligned. Instead of dropping them,
# frame_map_pair finds for EVERY fake frame k the original frame j(k) that shows the same moment: both videos are
# decoded in full (grey, downscaled), PSNR(fake k, original j) for all (k, j) in one matrix product, j(k) = argmax.
# Only the face differs between matching frames, so the right j stands out; a match is accepted when
#   psnr      >= min_psnr_db                      (the frames are the same picture outside the face)
#   margin    >= min_margin_db                    (best PSNR minus the best PSNR more than 2 frames away:
#                                                  rules out ambiguous matches in near-static footage)
#   |offset(k) - rolling median of offsets| <= max_dev   (offset = j - k; the time mapping is locally smooth)


def _grey_stack(path: Path, n: int, downscale: int) -> np.ndarray:
    out = [_grey(f, downscale) for _, f in iter_frames_at(path, range(n))]   # float64: exact MSE via |a|^2+|b|^2-2ab
    return np.stack(out).reshape(len(out), -1)


def frame_map_pair(orig: Path, fake: Path, n_orig: int, n_fake: int, s: dict) -> pd.DataFrame:
    O = _grey_stack(orig, n_orig, int(s["downscale"]))
    F = _grey_stack(fake, n_fake, int(s["downscale"]))
    d = O.shape[1]
    mse = ((F ** 2).sum(1)[:, None] + (O ** 2).sum(1)[None, :] - 2.0 * F @ O.T) / d
    psnr = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-6))
    j = psnr.argmax(1)
    best = psnr[np.arange(len(F)), j]
    cols = np.arange(psnr.shape[1])[None, :]
    far = np.where(np.abs(cols - j[:, None]) > 2, psnr, -np.inf)
    margin = best - far.max(1)
    off = j - np.arange(len(F))
    w = int(s["window"])
    med = pd.Series(off).rolling(2 * w + 1, center=True, min_periods=1).median().to_numpy()
    ok = (best >= float(s["min_psnr_db"])) & (margin >= float(s["min_margin_db"])) & (np.abs(off - med) <= int(s["max_dev"]))
    return pd.DataFrame({"fake_index": np.arange(len(F)), "orig_index": j, "offset": off, "psnr": best,
                         "margin": margin, "valid": ok})


def _map_one(r: dict, root: Path, s: dict):
    cv2.setNumThreads(1)
    try:
        m = frame_map_pair(root / r["original_rel_path"], root / r["manipulated_rel_path"],
                           int(r["orig_n_frames"]), int(r["manip_n_frames"]), s)
    except Exception as exc:  # noqa: BLE001 - recorded, pair becomes unusable
        return None, {"target_id": r["target_id"], "method": r["method"], "n_valid": 0,
                      "detail": f"{type(exc).__name__}: {exc}"}
    m.insert(0, "method", r["method"])
    m.insert(0, "target_id", r["target_id"])
    v = m[m["valid"]]
    return m, {"target_id": r["target_id"], "method": r["method"], "orig_n_frames": r["orig_n_frames"],
               "manip_n_frames": r["manip_n_frames"], "n_valid": int(len(v)), "valid_share": float(m["valid"].mean()),
               "offset_min": int(v["offset"].min()) if len(v) else None,
               "offset_max": int(v["offset"].max()) if len(v) else None,
               "offset_median": float(v["offset"].median()) if len(v) else None,
               "psnr_median": float(m["psnr"].median()), "margin_median": float(m["margin"].median()), "detail": ""}


def build_frame_maps(pairs: pd.DataFrame, root: str | Path, s: dict, compression: str,
                     workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Frame maps of every usable pair at one compression level (used for all levels of the target), one pair
    per worker process. Returns (map rows, per-pair summary)."""
    from joblib import Parallel, delayed

    root = Path(root)
    sel = pairs[pairs["usable"].astype(bool) & (pairs["compression"] == compression)]
    res = Parallel(n_jobs=max(1, int(workers)), backend="loky")(
        delayed(_map_one)(r, root, s) for r in sel.to_dict("records"))
    maps = [m for m, _ in res if m is not None]
    summ = pd.DataFrame([x for _, x in res])
    for x in summ.to_dict("records"):
        log.info("frame map %s: %s", x["target_id"], x)
    return (pd.concat(maps, ignore_index=True) if maps else pd.DataFrame()), summ
