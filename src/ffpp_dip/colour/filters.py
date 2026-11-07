"""High-pass residuals (Talib et al. Eq. 2-3).

    R^c = I^c (*) K,   K = [[ 0, -1,  0],
                            [-1,  4, -1],
                            [ 0, -1,  0]]

K is the negative of the 4-neighbour discrete Laplacian (zero DC gain: constant regions -> 0).
Implementation: cv2.filter2D on float64 input, ddepth CV_64F (no clipping or saturation - the
residual is signed, range [-4*255, 4*255] in 8-bit units), anchor at the kernel centre.
filter2D computes correlation; K is symmetric so correlation = convolution.
Border: the paper does not state it; we use cv2.BORDER_REFLECT_101 (OpenCV's default:
...cb|abcd|cb...) and, in the statistics, ignore `stat_border` pixels on each side so that no
border-extrapolated value enters any feature.
Hue: the paper filters H like any other channel. H is an angle (0 and 179 are neighbours), so a
hue residual is large at the red wrap-around and at near-grey pixels where hue is undefined. The
paper's linear filter is kept as `H`; `hue_mode: circular` (default "paper") additionally reports a
wrap-aware residual of the hue angle: sum of K-weighted wrapped differences.
"""
from __future__ import annotations

import cv2
import numpy as np

KERNEL = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
BORDER = cv2.BORDER_REFLECT_101


def highpass(channel: np.ndarray) -> np.ndarray:
    return cv2.filter2D(np.asarray(channel, dtype=np.float64), cv2.CV_64F, KERNEL, borderType=BORDER)


def circular_hue_residual(h: np.ndarray, period: float = 180.0) -> np.ndarray:
    """4 * h - sum of the 4 neighbours, with each difference (h - h_nb) wrapped into [-period/2, period/2)."""
    h = np.asarray(h, dtype=np.float64)
    pad = cv2.copyMakeBorder(h, 1, 1, 1, 1, BORDER)
    c = pad[1:-1, 1:-1]
    out = np.zeros_like(c)
    for nb in (pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]):
        out += np.mod(c - nb + period / 2, period) - period / 2
    return out


def trim(x: np.ndarray, border: int) -> np.ndarray:
    h, w = x.shape[-2:]
    if border > 0 and h > 2 * border + 2 and w > 2 * border + 2:
        return x[..., border:h - border, border:w - border]
    return x
