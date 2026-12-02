"""Per-frame statistics and clip-level temporal features of 224 x 224 RGB face crops.

All crops of one clip share ONE crop window (from the original video, applied to its fakes), so frame-to-frame
changes come from the content, the manipulation and the codec - never from box jitter.

Regions (Chebyshev distance from the crop centre, as a fraction of half the side):
  inner   d <= 0.5            face core (the face box spans about d <= 0.77 in a 1.3x crop)
  band    0.6 <= d <= 0.9     ring around the face-box edge, where blending boundaries lie

Per-frame statistics (on YCrCb, high-pass = Talib kernel [[0,-1,0],[-1,4,-1],[0,-1,0]]):
  {Y,Cr,Cb}_mean, {Y,Cr,Cb}_hp (mean |high-pass|, inner), Y_hp_band, Cr_hp_kurt (kurtosis, inner),
  grad (mean Sobel magnitude of Y, inner), lap_std (SD of the 4-neighbour Laplacian of Y, inner),
  hh (energy of the one-level Haar HH band of Y, inner)

Clip features:
  ts_<stat>                 clip mean of each per-frame statistic (static reference, family "tstatic")
  tp_<stat>_sd, _dabs       SD over the clip and mean |lag-1 change| of each per-frame statistic
  tp_diff_<ch>_{inner,band,ratio}   mean |I_t - I_t-1| (Y, Cr, Cb) in each region, and inner / band
  tp_acc_Y_inner, tp_acc_ratio_Y    mean |I_t+1 - 2 I_t + I_t-1| (inner) and its ratio to the first difference:
                                    flicker is not smooth in time, motion mostly is
  tp_hpdiff_{Y_inner,Cr_inner,Y_band}   mean |HP_t - HP_t-1|: flicker of the fine texture
  tp_warp_{Y_inner,Y_band,Y_ratio,Cr_inner}   residual |I_t - warp(I_t-1)| after Farneback optical-flow motion
                                    compensation: temporal change not explained by motion
  tp_flow_mag_inner, tp_flow_smooth_inner      mean |flow| (amount of motion) and mean |grad flow| (smoothness)
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.stats import kurtosis

HP_KERNEL = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32)
FRAME_STATS = ["Y_mean", "Cr_mean", "Cb_mean", "Y_hp", "Cr_hp", "Cb_hp", "Y_hp_band", "Cr_hp_kurt", "grad", "lap_std",
               "hh"]
FARNEBACK = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)


def region_masks(size: int, inner: float = 0.5, band=(0.6, 0.9)) -> tuple[np.ndarray, np.ndarray]:
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.maximum(np.abs(xx - c), np.abs(yy - c)) / (size / 2.0)
    return d <= inner, (d >= band[0]) & (d <= band[1])


def ycrcb(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)


def highpass(x: np.ndarray) -> np.ndarray:
    return cv2.filter2D(x, cv2.CV_32F, HP_KERNEL, borderType=cv2.BORDER_REFLECT)


def frame_stats(ycc: np.ndarray, inner: np.ndarray, band: np.ndarray) -> dict:
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    hy, hcr, hcb = highpass(y), highpass(cr), highpass(cb)
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    a, b, c, d = y[0::2, 0::2], y[0::2, 1::2], y[1::2, 0::2], y[1::2, 1::2]
    hh = (a - b - c + d) / 2.0
    inner2 = inner[0::2, 0::2]
    return {"Y_mean": float(y[inner].mean()), "Cr_mean": float(cr[inner].mean()), "Cb_mean": float(cb[inner].mean()),
            "Y_hp": float(np.abs(hy[inner]).mean()), "Cr_hp": float(np.abs(hcr[inner]).mean()),
            "Cb_hp": float(np.abs(hcb[inner]).mean()), "Y_hp_band": float(np.abs(hy[band]).mean()),
            "Cr_hp_kurt": float(kurtosis(hcr[inner], fisher=True, bias=True)),
            "grad": float(np.hypot(gx, gy)[inner].mean()), "lap_std": float(hy[inner].std()),
            "hh": float((hh[inner2] ** 2).mean())}


def _flow_warp(prev: np.ndarray, nxt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flow from nxt to prev and a sampling map, so that remap(prev, map) aligns prev with nxt."""
    flow = cv2.calcOpticalFlowFarneback(nxt, prev, None, **FARNEBACK)
    h, w = nxt.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return flow, np.dstack([gx + flow[..., 0], gy + flow[..., 1]])


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b > 1e-9 else float("nan")


def clip_features(crops_rgb: list[np.ndarray], inner_frac: float = 0.5, band=(0.6, 0.9), *,
                  static_only: bool = False) -> dict:
    """Features of one clip (list of >= 3 consecutive 224 x 224 RGB crops with the same window)."""
    if len(crops_rgb) < 3:
        raise ValueError("a clip needs at least 3 frames")
    size = crops_rgb[0].shape[0]
    inner, band_m = region_masks(size, inner_frac, band)
    ycc = [ycrcb(c) for c in crops_rgb]
    stats = [frame_stats(x, inner, band_m) for x in ycc]
    values = {s: np.array([st[s] for st in stats], float) for s in FRAME_STATS}
    out = {f"ts_{s}": float(v.mean()) for s, v in values.items()}
    if static_only:
        return out
    for s, v in values.items():
        out[f"tp_{s}_sd"] = float(v.std(ddof=1))
        out[f"tp_{s}_dabs"] = float(np.abs(np.diff(v)).mean())
    stack = np.stack(ycc)                                   # T x H x W x 3
    d1 = np.abs(np.diff(stack, axis=0))                     # T-1
    for k, ch in enumerate(("Y", "Cr", "Cb")):
        di, db = float(d1[..., k][:, inner].mean()), float(d1[..., k][:, band_m].mean())
        out[f"tp_diff_{ch}_inner"], out[f"tp_diff_{ch}_band"] = di, db
        out[f"tp_diff_{ch}_ratio"] = _ratio(di, db)
    d2 = np.abs(stack[2:, ..., 0] - 2 * stack[1:-1, ..., 0] + stack[:-2, ..., 0])
    out["tp_acc_Y_inner"] = float(d2[:, inner].mean())
    out["tp_acc_ratio_Y"] = _ratio(out["tp_acc_Y_inner"], out["tp_diff_Y_inner"])
    hp_y = np.stack([highpass(x[..., 0]) for x in ycc])
    hp_cr = np.stack([highpass(x[..., 1]) for x in ycc])
    out["tp_hpdiff_Y_inner"] = float(np.abs(np.diff(hp_y, axis=0))[:, inner].mean())
    out["tp_hpdiff_Cr_inner"] = float(np.abs(np.diff(hp_cr, axis=0))[:, inner].mean())
    out["tp_hpdiff_Y_band"] = float(np.abs(np.diff(hp_y, axis=0))[:, band_m].mean())
    wy_i, wy_b, wcr, fmag, fsm = [], [], [], [], []
    for t in range(1, len(ycc)):
        prev_y, next_y = ycc[t - 1][..., 0], ycc[t][..., 0]
        flow, mp = _flow_warp(prev_y.astype(np.uint8), next_y.astype(np.uint8))
        warped_y = cv2.remap(prev_y, mp, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped_cr = cv2.remap(ycc[t - 1][..., 1], mp, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ry = np.abs(next_y - warped_y)
        wy_i.append(ry[inner].mean())
        wy_b.append(ry[band_m].mean())
        wcr.append(np.abs(ycc[t][..., 1] - warped_cr)[inner].mean())
        fmag.append(np.hypot(flow[..., 0], flow[..., 1])[inner].mean())
        gxx, gxy = np.gradient(flow[..., 0])
        gyx, gyy = np.gradient(flow[..., 1])
        fsm.append(np.sqrt(gxx ** 2 + gxy ** 2 + gyx ** 2 + gyy ** 2)[inner].mean())
    out["tp_warp_Y_inner"], out["tp_warp_Y_band"] = float(np.mean(wy_i)), float(np.mean(wy_b))
    out["tp_warp_Y_ratio"] = _ratio(out["tp_warp_Y_inner"], out["tp_warp_Y_band"])
    out["tp_warp_Cr_inner"] = float(np.mean(wcr))
    out["tp_flow_mag_inner"], out["tp_flow_smooth_inner"] = float(np.mean(fmag)), float(np.mean(fsm))
    return out
