"""One-level 2D Haar DWT of RGB face crops.

PyWavelets `pywt.dwt2` returns (cA, (cH, cV, cD)). Naming used throughout this project
(first letter = filter along x / columns, second = filter along y / rows):

    LL = cA   low-pass  x, low-pass  y   approximation (local 2x2 average x 2)
    LH = cH   low-pass  x, high-pass y   horizontal detail -> responds to horizontal edges
    HL = cV   high-pass x, low-pass  y   vertical detail   -> responds to vertical edges
    HH = cD   high-pass x, high-pass y   diagonal detail

For one 2x2 block [[a, b], [c, d]] (rows top->bottom) the orthonormal Haar filters give
    LL = (a + b + c + d) / 2      LH = (a + b - c - d) / 2
    HL = (a - b + c - d) / 2      HH = (a - b - c + d) / 2
(signs of detail coefficients follow pywt's filter convention; all features below are
either sign-free or symmetric). The transform is orthonormal, so Parseval holds:
    sum(LL^2) + sum(LH^2) + sum(HL^2) + sum(HH^2) = sum(pixel^2)   (per channel).
With mode="periodization" a 224x224 crop gives exactly four 112x112 sub-bands.
"""
from __future__ import annotations

import numpy as np
import pywt

CHANNELS = ("R", "G", "B")       # crops are stored RGB (see faces/store.py)
BANDS = ("LL", "LH", "HL", "HH")
DETAIL_BANDS = ("LH", "HL", "HH")


def to_float(crops: np.ndarray, scale: str = "uint8") -> np.ndarray:
    x = np.asarray(crops, dtype=np.float64)
    if scale == "unit":
        x /= 255.0
    elif scale != "uint8":
        raise ValueError(f"unknown scale {scale!r} (uint8 | unit)")
    return x


def dwt_batch(crops: np.ndarray, wavelet: str = "haar", mode: str = "periodization",
              scale: str = "uint8") -> np.ndarray:
    """[N, H, W, 3] RGB crops -> coefficients [N, 3 (R,G,B), 4 (LL,LH,HL,HH), H/2, W/2] float64."""
    crops = np.asarray(crops)
    if crops.ndim == 3:
        crops = crops[None]
    if crops.ndim != 4 or crops.shape[-1] != 3:
        raise ValueError(f"expected [N, H, W, 3] RGB crops, got {crops.shape}")
    if crops.shape[1] % 2 or crops.shape[2] % 2:
        raise ValueError(f"crop size must be even for a one-level DWT, got {crops.shape[1:3]}")
    x = to_float(crops, scale)
    cA, (cH, cV, cD) = pywt.dwt2(x, wavelet, mode=mode, axes=(1, 2))  # each [N, H/2, W/2, 3]
    coef = np.stack([cA, cH, cV, cD], axis=1)                           # [N, 4, h, w, 3]
    return np.ascontiguousarray(coef.transpose(0, 4, 1, 2, 3))           # [N, 3, 4, h, w]


def dwt_rgb(crop: np.ndarray, wavelet: str = "haar", mode: str = "periodization", scale: str = "uint8") -> np.ndarray:
    """Single crop [H, W, 3] -> [3, 4, H/2, W/2]."""
    return dwt_batch(np.asarray(crop)[None], wavelet, mode, scale)[0]


def stack_12_channels(coef: np.ndarray) -> np.ndarray:
    """[3, 4, h, w] -> [12, h, w] ordered R_LL, R_LH, R_HL, R_HH, G_LL, ..., B_HH.

    This is the 12-channel wavelet representation the reference paper feeds to its CNN.
    Provided for reference/visualisation only - this project never trains a network on it.
    """
    c = np.asarray(coef)
    return c.reshape(12, *c.shape[2:])


def subband_labels() -> list[tuple[str, str]]:
    return [(ch, b) for ch in CHANNELS for b in BANDS]
