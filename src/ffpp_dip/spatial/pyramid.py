"""Gaussian and Laplacian pyramids (Burt & Adelson, 1983) with OpenCV.

    G_0     = I                                   (float, 0-255 intensity units)
    G_{k+1} = pyrDown(G_k)                        blur with w = (1/256) [1 4 6 4 1]^T [1 4 6 4 1],
                                                  then keep every second row and column
    L_k     = G_k - pyrUp(G_{k+1}, size(G_k))    pyrUp: insert zeros, blur with 4w
    k = 0 .. n_levels - 1; G_{n_levels} is the remaining low-pass image.

Borders: BORDER_REFLECT_101 (OpenCV default for pyrDown/pyrUp). Reconstruction is exact:
G_k = L_k + pyrUp(G_{k+1}). For a 224x224 crop and n_levels = 5 the residual sizes are
224, 112, 56, 28, 14 and G_5 is 7x7. L_k holds detail in roughly the frequency band
[f_N / 2^(k+1), f_N / 2^k] of the original image (f_N = Nyquist), i.e. L_0 = finest detail.

Channels: "Y" is BT.601 luma Y = 0.299 R + 0.587 G + 0.114 B computed in float (no rounding);
"R", "G", "B" are the raw channels of the RGB crop.
"""
from __future__ import annotations

import cv2
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114])
MIN_TOP_SIZE = 4


def to_channel(crop: np.ndarray, channel: str) -> np.ndarray:
    """RGB uint8 [H, W, 3] -> float32 [H, W] for one of Y, R, G, B."""
    crop = np.asarray(crop)
    if crop.ndim != 3 or crop.shape[-1] != 3:
        raise ValueError(f"expected an RGB crop [H, W, 3], got {crop.shape}")
    if channel == "Y":
        return (crop.astype(np.float64) @ LUMA).astype(np.float32)
    idx = "RGB".index(channel)
    return crop[..., idx].astype(np.float32)


def max_levels(height: int, width: int) -> int:
    """Largest n with min(H, W) / 2^n >= MIN_TOP_SIZE."""
    n, s = 0, min(height, width)
    while s // 2 >= MIN_TOP_SIZE:
        s //= 2
        n += 1
    return n


def gaussian_pyramid(img: np.ndarray, n_levels: int) -> list[np.ndarray]:
    """[G_0, ..., G_n] (n + 1 float32 images)."""
    img = np.asarray(img, dtype=np.float32)
    if n_levels > max_levels(*img.shape[:2]):
        raise ValueError(f"{n_levels} levels too many for a {img.shape[:2]} image (max {max_levels(*img.shape[:2])})")
    out = [img]
    for _ in range(n_levels):
        out.append(cv2.pyrDown(out[-1], borderType=cv2.BORDER_REFLECT_101))
    return out


def expand(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.pyrUp(img, dstsize=(shape[1], shape[0]), borderType=cv2.BORDER_REFLECT_101)


def laplacian_pyramid(gp: list[np.ndarray]) -> list[np.ndarray]:
    """[L_0, ..., L_{n-1}] from a Gaussian pyramid of n + 1 levels."""
    return [gp[k] - expand(gp[k + 1], gp[k].shape[:2]) for k in range(len(gp) - 1)]


def reconstruct(lp: list[np.ndarray], top: np.ndarray) -> np.ndarray:
    img = np.asarray(top, dtype=np.float32)
    for lk in reversed(lp):
        img = lk + expand(img, lk.shape[:2])
    return img
