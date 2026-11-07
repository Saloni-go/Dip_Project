"""Content suppression before spectral analysis (paper Sec. III-B).

Greyscale input (paper Sec. IV: "Experiments were performed on greyscale images"); colour crops
are converted with the luminance weights of the reference code (src/misc.py):
    Y = 0.299 R + 0.587 G + 0.114 B

rank_transform  (paper Eq. 21, 7x7 neighbourhood; App. F "the rank transform takes a local
                 neighborhood of size 7 x 7")
    R(x) = sum_{x' in N(x)} 1{I(x') < I(x)}                       variant "paper" (strict <)
    reference code: ties (I(x') == I(x), including x itself) add 0.5   variant "official_code"
    Border: the paper does not specify it; the reference code computes R only where the full
    7x7 window fits and leaves a 3-pixel frame at 0. Both variants follow that.

tv_residual  (paper Sec. III-B, "Total variation (TV) denoiser [10][15] ... The image residual
              contains the image noise"; App. F "the TV denoiser is detailed in [15] with
              parameter lambda = 1")
    [15] = Duran, Coll, Sbert, "Chambolle's projection algorithm for total variation denoising",
    IPOL 2013. Reproduced as in the reference code's IPOL C++ program (option 4: fixed lambda,
    no added noise):
        p^0 = 0;  repeat  p^{k+1} = (p^k + dt * grad(div p^k - lambda f)) /
                                    (1 + dt * |grad(div p^k - lambda f)|)
                  until max_ij |p^{k+1} - p^k| < tol            (dt = 0.248, tol = 1e-3)
        u = f - (1/lambda) div p          residual = f - u = (1/lambda) div p
    grad: forward differences, 0 on the last row/column; div: its negative adjoint.
    The reference code writes f to an 8-bit PNG (truncation) before denoising; here f stays
    float (the paper describes the residual of the image itself) - documented deviation.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)
LUMA = np.array([0.299, 0.587, 0.114])


def luminance(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb)
    if a.ndim == 2:
        return a.astype(np.float64)
    if a.ndim == 3 and a.shape[-1] == 1:
        return a[..., 0].astype(np.float64)
    if a.ndim == 3 and a.shape[-1] == 3:
        return a.astype(np.float64) @ LUMA
    raise ValueError(f"expected [H, W] or [H, W, 3] image, got {a.shape}")


def rank_transform(img: np.ndarray, half_size: int = 3, ties: str = "strict") -> np.ndarray:
    """Rank of each pixel in its (2*half_size+1)^2 neighbourhood (see module docstring)."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("rank_transform expects a 2-D image")
    s = int(half_size)
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.float64)
    if h <= 2 * s or w <= 2 * s:
        return out
    center = img[s:h - s, s:w - s]
    acc = np.zeros_like(center)
    for di in range(-s, s + 1):
        for dj in range(-s, s + 1):
            nb = img[s + di:h - s + di, s + dj:w - s + dj]
            acc += (nb < center)
            if ties == "half":
                acc += 0.5 * (nb == center)
            elif ties != "strict":
                raise ValueError(f"unknown ties mode {ties!r} (strict | half)")
    out[s:h - s, s:w - s] = acc
    return out


def _grad(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.zeros_like(u)
    gy = np.zeros_like(u)
    gx[:, :-1] = u[:, 1:] - u[:, :-1]
    gy[:-1, :] = u[1:, :] - u[:-1, :]
    return gx, gy


def _div(px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Negative adjoint of _grad: <-div p, u> = <p, grad u> (same as the IPOL code)."""
    d = np.zeros_like(px)
    d[:, :-1] += px[:, :-1]
    d[:, 1:] -= px[:, :-1]
    d[:-1, :] += py[:-1, :]
    d[1:, :] -= py[:-1, :]
    return d


def tv_residual(img: np.ndarray, lam: float = 1.0, dt: float = 0.248, tol: float = 1e-3,
                max_iter: int = 5000) -> tuple[np.ndarray, int]:
    """Chambolle TV denoising with fixed lambda; returns (f - u, iterations used)."""
    f = np.asarray(img, dtype=np.float64)
    px = np.zeros_like(f)
    py = np.zeros_like(f)
    div_p = _div(px, py)
    it = 0
    while True:
        gx, gy = _grad(div_p - lam * f)
        denom = 1.0 + dt * np.hypot(gx, gy)
        npx = (px + dt * gx) / denom
        npy = (py + dt * gy) / denom
        dif = max(np.abs(npx - px).max(), np.abs(npy - py).max())
        px, py = npx, npy
        div_p = _div(px, py)
        it += 1
        if dif < tol:
            break
        if it >= max_iter:  # safeguard only; the IPOL code has no iteration cap
            log.warning("tv_residual: stopped at max_iter=%d (last change %.2e > tol %.0e)", max_iter, dif, tol)
            break
    u = f - div_p / lam
    return f - u, it


def preprocess(img: np.ndarray, method: str, cfg: dict) -> tuple[np.ndarray, dict]:
    """Apply the configured content-suppression filter; returns (residual, info)."""
    if method == "rank":
        ties = "half" if cfg.get("variant") == "official_code" else "strict"
        return rank_transform(img, int(cfg["rank_half_size"]), ties), {"preproc": "rank", "rank_ties": ties}
    if method == "tv":
        res, it = tv_residual(img, float(cfg["tv_lambda"]), float(cfg["tv_dt"]), float(cfg["tv_tolerance"]),
                              int(cfg["tv_max_iter"]))
        return res, {"preproc": "tv", "tv_iterations": it}
    if method == "none":
        return np.asarray(img, dtype=np.float64), {"preproc": "none"}
    raise ValueError(f"unknown preprocessing {method!r} (rank | tv | none)")
