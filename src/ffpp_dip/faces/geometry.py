"""Crop geometry following the reference preprocessing (Marini et al.):
face box -> enlarge x1.3 -> square -> crop -> resize to 224x224.

Boundary handling (boundary=...):
  shift : keep the square size and slide it inside the frame; if the square is
          larger than the frame's short side it is shrunk to that side. No
          artificial pixels are introduced (padding would add straight edges
          that contaminate gradient/frequency statistics). Default.
  pad   : keep the exact centred square; out-of-frame pixels are zero-padded.
Both cases are recorded per crop (shifted / shrunk / padded flags).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

INTERPOLATIONS = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC,
                  "lanczos": cv2.INTER_LANCZOS4}


@dataclass(frozen=True)
class CropBox:
    x0: int
    y0: int
    side: int
    enlarged_side: float   # side before any boundary adjustment (= scale * max(w, h))
    shifted: bool = False
    shrunk: bool = False
    padded: bool = False

    @property
    def x1(self) -> int:
        return self.x0 + self.side

    @property
    def y1(self) -> int:
        return self.y0 + self.side


def enlarged_square(box, scale: float) -> tuple[float, float, float]:
    """Centre and side of the square of side scale*max(w, h) centred on the box."""
    x1, y1, x2, y2 = map(float, box)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        raise ValueError(f"degenerate face box {box}")
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(w, h) * float(scale)


def crop_box_for(box, frame_w: int, frame_h: int, scale: float = 1.3, boundary: str = "shift") -> CropBox:
    cx, cy, side_f = enlarged_square(box, scale)
    side = max(1, int(round(side_f)))
    if boundary == "pad":
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        padded = x0 < 0 or y0 < 0 or x0 + side > frame_w or y0 + side > frame_h
        return CropBox(x0, y0, side, side_f, padded=padded)
    if boundary != "shift":
        raise ValueError(f"unknown boundary mode {boundary!r}")
    shrunk = side > min(frame_w, frame_h)
    if shrunk:
        side = min(frame_w, frame_h)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    xs, ys = min(max(x0, 0), frame_w - side), min(max(y0, 0), frame_h - side)
    return CropBox(xs, ys, side, side_f, shifted=(xs, ys) != (x0, y0), shrunk=shrunk)


def resize_interpolation(side: int, out_size: int, mode: str = "auto") -> str:
    """auto: INTER_AREA when shrinking (anti-aliased), INTER_CUBIC when enlarging."""
    if mode == "auto":
        return "area" if side >= out_size else "cubic"
    if mode not in INTERPOLATIONS:
        raise ValueError(f"unknown interpolation {mode!r}")
    return mode


def extract_crop(frame: np.ndarray, cb: CropBox, out_size: int = 224, interpolation: str = "auto") -> tuple[np.ndarray, str]:
    """Cut the square crop (zero padding where it leaves the frame) and resize to out_size."""
    h, w = frame.shape[:2]
    pad = max(0, -cb.x0, -cb.y0, cb.x1 - w, cb.y1 - h)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    patch = frame[cb.y0 + pad: cb.y1 + pad, cb.x0 + pad: cb.x1 + pad]
    interp = resize_interpolation(cb.side, out_size, interpolation)
    if patch.shape[0] == out_size and patch.shape[1] == out_size:
        return np.ascontiguousarray(patch), "none"
    return cv2.resize(patch, (out_size, out_size), interpolation=INTERPOLATIONS[interp]), interp


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return float(inter / union) if union > 0 else 0.0
