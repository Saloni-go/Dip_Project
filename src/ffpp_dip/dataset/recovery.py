"""Audit an excluded FF++ pair using a horizontal crop and a constant time offset.

The fit uses side strips of the frame to reduce the influence of the manipulated
face. Alternating sampled frames are set aside to check the fitted registration.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..video.meta import probe_video
from ..video.reader import iter_frames_at
from .alignment import _psnr


def _side_pixels(grey: np.ndarray, width: int, left: int) -> np.ndarray:
    side = max(1, width // 6)
    return np.concatenate(
        (grey[:, left:left + side:5], grey[:, left + width - side:left + width:5]),
        axis=1,
    ).astype(np.float32)


def _grey_samples(path: Path, indices: set[int]) -> dict[int, np.ndarray]:
    return {index: cv2.cvtColor(frame[::5], cv2.COLOR_BGR2GRAY)
            for index, frame in iter_frames_at(path, indices)}


def _fit_offsets(original, fake, width, trim, orig_count, fake_count, offsets, n_samples):
    start = max(0, -min(offsets))
    stop = min(fake_count, orig_count - max(offsets))
    if stop - start < 8:
        return None
    indices = np.linspace(start, stop - 1, min(n_samples, stop - start), dtype=int).tolist()
    if len(indices) % 2:
        indices.pop()
    fake_grey = _grey_samples(fake, set(indices))
    orig_grey = _grey_samples(original, {i + offset for i in indices for offset in offsets})
    orig_sides = {
        i: [_side_pixels(frame, width, left) for left in range(trim + 1)]
        for i, frame in orig_grey.items()
    }
    candidates = [(offset, left) for offset in offsets for left in range(trim + 1)]
    scores = np.empty((len(indices), len(candidates)))
    for row, i in enumerate(indices):
        pixels = _side_pixels(fake_grey[i], width, 0)
        scores[row] = [_psnr(pixels, orig_sides[i + offset][left]) for offset, left in candidates]
    train, heldout = scores[::2], scores[1::2]
    train_medians = np.median(train, axis=0)
    best = int(np.argmax(train_medians))
    offset, left = candidates[best]
    zero_at_same_crop = candidates.index((0, left)) if 0 in offsets else None
    if zero_at_same_crop is not None and train_medians[zero_at_same_crop] >= train_medians[best] - 0.5:
        best, offset = zero_at_same_crop, 0
    heldout_medians = np.median(heldout, axis=0)
    score = heldout_medians[best]
    crop_competitors = [j for j, (_, x) in enumerate(candidates) if x != left]
    crop_margin = score - max(heldout_medians[crop_competitors]) if crop_competitors else None
    gain_vs_zero = score - heldout_medians[zero_at_same_crop] if zero_at_same_crop is not None else None
    fraction_near_best = float(np.mean(heldout[:, best] >= heldout.max(axis=1) - 0.5))
    # Zero needs no extra evidence. For a proposed shift, require improvement
    # over zero plus agreement on held-out frames.
    valid = (score >= 30 and fraction_near_best >= 0.8
             and (crop_margin is None or crop_margin >= 0.2)
             and (offset == 0 or gain_vs_zero is None or gain_vs_zero >= 0.5))
    return {"status": "recovered" if valid else "ambiguous",
            "original_crop_left": left, "fake_to_original_frame_offset": offset,
            "fake_frame_start": max(0, -offset), "fake_frame_stop": min(fake_count, orig_count - offset),
            "n_calibration": len(train), "n_heldout": len(heldout),
            "calibration_psnr_db": train_medians[best], "heldout_psnr_db": score,
            "heldout_crop_margin_db": crop_margin, "heldout_gain_vs_zero_db": gain_vs_zero,
            "heldout_fraction_within_0p5db": fraction_near_best}


def audit_pair(original: Path, fake: Path, n_samples: int = 16) -> dict:
    """Return an original-to-fake crop and fake-to-original frame offset if validated."""
    if n_samples < 8:
        raise ValueError("at least eight samples are needed for calibration and verification")
    a, b = (probe_video(path, decode_check="first") for path in (original, fake))
    if not (a["readable"] and b["readable"]):
        return {"status": "unreadable"}
    orig_count, fake_count = int(a["n_frames"]), int(b["n_frames"])
    width = int(b["width"])
    trim = int(a["width"]) - width
    meta = {
        "original_width": a["width"],
        "fake_width": width,
        "original_height": a["height"],
        "fake_height": b["height"],
        "original_frames": orig_count,
        "fake_frames": fake_count,
    }
    if (a["height"] != b["height"] or not 0 <= trim < 32
            or (trim and width % 16) or not np.isclose(a["fps"], b["fps"], rtol=1e-3)):
        return {**meta, "status": "unsupported_geometry_or_rate"}

    near_offsets = [0, -1, 1, -2, 2, -3, 3]
    end_offset = orig_count - fake_count
    offsets = near_offsets if end_offset in near_offsets else [*near_offsets, end_offset]
    common = _fit_offsets(original, fake, width, trim, orig_count, fake_count, offsets, n_samples)
    if common is not None:
        return {**meta, **common, "candidate_coverage": "shared_frames"}

    # For very unequal lengths, start and end candidates may have disjoint
    # valid frame ranges. Verify each in its own range and require a unique fit.
    options = [near_offsets] + ([[end_offset]] if end_offset not in near_offsets else [])
    fits = [fit for group in options
            if (fit := _fit_offsets(original, fake, width, trim, orig_count, fake_count, group, n_samples)) is not None]
    if not fits:
        return {**meta, "status": "insufficient_common_frames"}
    valid = [fit for fit in fits if fit["status"] == "recovered"]
    best = max(valid or fits, key=lambda fit: fit["heldout_psnr_db"])
    return {**meta, **best, "status": "recovered" if len(valid) == 1 else "ambiguous",
            "candidate_coverage": "separate_ranges",
            "accepted_offsets_in_separate_ranges": ";".join(str(fit["fake_to_original_frame_offset"]) for fit in valid)}
