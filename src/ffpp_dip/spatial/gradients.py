"""Sobel gradients, gradient magnitude/orientation and the Laplacian operator response.

    g_x = S_x * G,  g_y = S_y * G      Sobel, ksize 3: S_x = [1 2 1]^T [-1 0 1]  (OpenCV Sobel, CV_64F)
    |grad| = sqrt(g_x^2 + g_y^2)
    theta  = atan2(g_y, g_x) mod pi    gradient direction folded to [0, 180) degrees
                                       (theta = 0: intensity changes along x -> vertical edge)
    lapresp = Laplacian(G)             ksize 1: kernel [[0,1,0],[1,-4,1],[0,1,0]] (discrete d2/dx2 + d2/dy2)

Borders use BORDER_REFLECT_101. Applied to every Gaussian level G_k, so the gradient and
Laplacian statistics are multi-scale like the pyramid residuals.

Orientation statistics (per map, pixels with |grad| < min_magnitude get zero weight):
    ori_h<i>          magnitude-weighted share of bin i of `bins` equal bins over [0, pi)
    ori_entropy       -sum p_i log2 p_i / log2(bins)            (1 = isotropic, 0 = one direction)
    ori_dominant_frac max_i p_i
    ori_axis_frac     weight within pi/8 of 0 or pi/2 (axis-aligned gradients - e.g. block or
                      resampling grid structure) - computed from the per-pixel angles
    ori_coherence     global structure-tensor coherence  sqrt((Jxx-Jyy)^2 + 4 Jxy^2) / (Jxx + Jyy),
                      J = sum over pixels of [g_x^2, g_x g_y; g_x g_y, g_y^2]
"""
from __future__ import annotations

import cv2
import numpy as np


def sobel_xy(img: np.ndarray, ksize: int = 3) -> tuple[np.ndarray, np.ndarray]:
    img = np.asarray(img, dtype=np.float64)
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=ksize, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=ksize, borderType=cv2.BORDER_REFLECT_101)
    return gx, gy


def gradient_magnitude(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    return np.hypot(gx, gy)


def orientation(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    return np.mod(np.arctan2(gy, gx), np.pi)


def laplacian_response(img: np.ndarray, ksize: int = 1) -> np.ndarray:
    return cv2.Laplacian(np.asarray(img, dtype=np.float64), cv2.CV_64F, ksize=ksize,
                         borderType=cv2.BORDER_REFLECT_101)


def orientation_statistics(gx: np.ndarray, gy: np.ndarray, bins: int = 8, min_magnitude: float = 4.0) -> dict:
    """gx, gy: [N, h, w] -> dict of [N] arrays (see module docstring)."""
    n = gx.shape[0]
    gx2 = gx.reshape(n, -1)
    gy2 = gy.reshape(n, -1)
    mag = np.hypot(gx2, gy2)
    theta = np.mod(np.arctan2(gy2, gx2), np.pi)
    w = np.where(mag >= min_magnitude, mag, 0.0)
    idx = np.minimum((theta / np.pi * bins).astype(np.int64), bins - 1)
    idx += (np.arange(n) * bins)[:, None]
    hist = np.bincount(idx.ravel(), weights=w.ravel(), minlength=n * bins).reshape(n, bins)
    total = hist.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(total > 0, hist / total, np.nan)
        plogp = np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
        entropy = np.where(total[:, 0] > 0, -plogp.sum(axis=1) / np.log2(bins), np.nan)
        dist_axis = np.abs(np.mod(theta + np.pi / 4, np.pi / 2) - np.pi / 4)  # distance to nearest 0 / 90 deg
        axis_w = np.where(dist_axis < np.pi / 8, w, 0.0).sum(axis=1)
        axis_frac = np.where(total[:, 0] > 0, axis_w / total[:, 0], np.nan)
        jxx, jyy, jxy = (gx2 ** 2).sum(1), (gy2 ** 2).sum(1), (gx2 * gy2).sum(1)
        coherence = np.where(jxx + jyy > 0, np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy), np.nan)
    out = {f"ori_h{i}": p[:, i] for i in range(bins)}
    out.update(ori_entropy=entropy, ori_dominant_frac=np.nanmax(np.where(np.isfinite(p), p, -np.inf), axis=1),
               ori_axis_frac=axis_frac, ori_coherence=coherence)
    out["ori_dominant_frac"] = np.where(np.isfinite(out["ori_dominant_frac"]), out["ori_dominant_frac"], np.nan)
    return out
