"""Colour-space conversions with OpenCV and their conventions (crops are stored RGB uint8).

OpenCV conventions for 8-bit input (cv2.cvtColor docs, "Color conversions"):

  RGB       R, G, B in [0, 255]
  YCrCb     COLOR_RGB2YCrCb. Channel ORDER IS Y, Cr, Cb (not Y, Cb, Cr). Full range (not 16-235):
            Y  = 0.299 R + 0.587 G + 0.114 B
            Cr = (R - Y) * 0.713 + 128
            Cb = (B - Y) * 0.564 + 128           all in [0, 255]
  Lab       COLOR_RGB2Lab, sRGB input with D65 white; 8-bit output is scaled:
            L = L* * 255 / 100 in [0, 255];  a = a* + 128;  b = b* + 128
  HSV       COLOR_RGB2HSV, 8-bit: H = hue_degrees / 2 in [0, 180), S, V in [0, 255].
            Hue is an angle (circular) and undefined when S = 0 (OpenCV returns H = 0 there).

Precision modes (colour.precision):
  uint8  convert the uint8 crop with cvtColor (OpenCV's 8-bit path, as in the paper: "OpenCV was
         used for deep color extractions"); outputs are rounded to integers.
  float  convert float32 RGB/255 with cvtColor and map the results to the SAME units as the 8-bit
         path without rounding (L* * 255/100, a* + 128, b* + 128, H/2, others * 255). Same scale,
         no quantisation - useful because rounding adds noise to the high-pass residuals.

The paper's Eq. (1) writes luminance as Y = 0.2126 R + 0.7152 G + 0.0722 B (Rec. 709 / CIE),
while the YCbCr it extracts with OpenCV uses the BT.601 weights above. Default: OpenCV's Y (the
operation the paper actually performed). Channel "Y709" (Eq. 1 weights) can be added to
colour.luminance_channels as an extra.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

REC709 = np.array([0.2126, 0.7152, 0.0722])


@dataclass(frozen=True)
class ChannelInfo:
    name: str        # e.g. "Cb"
    space: str       # RGB | YCrCb | Lab | HSV | Y709
    group: str       # luma | chroma | rgb
    lo: float        # nominal range (8-bit units)
    hi: float
    circular: bool = False


CHANNELS: dict[str, ChannelInfo] = {
    "R": ChannelInfo("R", "RGB", "rgb", 0, 255), "G": ChannelInfo("G", "RGB", "rgb", 0, 255),
    "B": ChannelInfo("B", "RGB", "rgb", 0, 255),
    "Y": ChannelInfo("Y", "YCrCb", "luma", 0, 255), "Cr": ChannelInfo("Cr", "YCrCb", "chroma", 0, 255),
    "Cb": ChannelInfo("Cb", "YCrCb", "chroma", 0, 255),
    "L": ChannelInfo("L", "Lab", "luma", 0, 255), "a": ChannelInfo("a", "Lab", "chroma", 0, 255),
    "b": ChannelInfo("b", "Lab", "chroma", 0, 255),
    "H": ChannelInfo("H", "HSV", "chroma", 0, 180, circular=True), "S": ChannelInfo("S", "HSV", "chroma", 0, 255),
    "V": ChannelInfo("V", "HSV", "luma", 0, 255),
    "Y709": ChannelInfo("Y709", "Y709", "luma", 0, 255),
}
PAPER_CHROMA = ("Cb", "Cr", "a", "b", "H", "S")   # Talib et al. c = {a, b, Cb, Cr, H, S}
PAPER_LUMA = ("Y", "L", "V")                      # Talib et al. l = {L, Y, V}
SPACE_ORDER = {"RGB": ("R", "G", "B"), "YCrCb": ("Y", "Cr", "Cb"), "Lab": ("L", "a", "b"), "HSV": ("H", "S", "V")}
_CODES = {"YCrCb": cv2.COLOR_RGB2YCrCb, "Lab": cv2.COLOR_RGB2Lab, "HSV": cv2.COLOR_RGB2HSV}


def _float_to_8bit_units(space: str, out: np.ndarray) -> np.ndarray:
    o = out.astype(np.float64)
    if space == "YCrCb":
        return o * 255.0                           # float path: Y, Cr, Cb in [0, 1] (offset 0.5)
    if space == "Lab":
        o[..., 0] *= 255.0 / 100.0                 # L* in [0, 100]
        o[..., 1:] += 128.0                        # a*, b* centred on 0
        return o
    if space == "HSV":
        o[..., 0] /= 2.0                           # H in degrees [0, 360)
        o[..., 1:] *= 255.0                        # S, V in [0, 1]
        return o
    raise ValueError(space)


def convert(rgb: np.ndarray, space: str, precision: str = "uint8") -> np.ndarray:
    """RGB uint8 [H, W, 3] -> float64 [H, W, 3] in 8-bit units, channels in SPACE_ORDER[space]."""
    rgb = np.ascontiguousarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"expected RGB uint8 [H, W, 3], got {rgb.dtype} {rgb.shape}")
    if space == "RGB":
        return rgb.astype(np.float64)
    if precision == "uint8":
        return cv2.cvtColor(rgb, _CODES[space]).astype(np.float64)
    if precision == "float":
        return _float_to_8bit_units(space, cv2.cvtColor(rgb.astype(np.float32) / 255.0, _CODES[space]))
    raise ValueError(f"unknown precision {precision!r} (uint8 | float)")


def extract_channels(rgb: np.ndarray, names, precision: str = "uint8") -> dict[str, np.ndarray]:
    """Requested channels of one crop -> {name: float64 [H, W]} (each colour space converted once)."""
    out: dict[str, np.ndarray] = {}
    cache: dict[str, np.ndarray] = {}
    for n in names:
        info = CHANNELS[n]
        if info.space == "Y709":
            out[n] = rgb.astype(np.float64) @ REC709
            continue
        if info.space not in cache:
            cache[info.space] = convert(rgb, info.space, precision)
        out[n] = cache[info.space][..., SPACE_ORDER[info.space].index(n)]
    return out


def check_conventions(precision: str = "uint8", atol: float = 1.0) -> dict[str, bool]:
    """Self-check of channel order and ranges on reference colours (used by tests and logged once)."""
    px = lambda r, g, b: np.full((2, 2, 3), (r, g, b), np.uint8)  # noqa: E731
    ch = lambda img, n: float(extract_channels(img, [n], precision)[n][0, 0])  # noqa: E731
    checks = {
        "ycrcb_order_red": abs(ch(px(255, 0, 0), "Cr") - 255) <= atol and abs(ch(px(255, 0, 0), "Cb") - 85) <= atol,
        "ycrcb_luma_weights": abs(ch(px(0, 255, 0), "Y") - 0.587 * 255) <= atol,
        "ycrcb_grey_neutral": abs(ch(px(128, 128, 128), "Cr") - 128) <= atol and abs(ch(px(128, 128, 128), "Cb") - 128) <= atol,
        "lab_white": abs(ch(px(255, 255, 255), "L") - 255) <= atol and abs(ch(px(255, 255, 255), "a") - 128) <= atol,
        "lab_black": abs(ch(px(0, 0, 0), "L")) <= atol,
        "hsv_red_hue0": abs(ch(px(255, 0, 0), "H")) <= atol and abs(ch(px(255, 0, 0), "S") - 255) <= atol,
        "hsv_green_hue60": abs(ch(px(0, 255, 0), "H") - 60) <= atol,
        "hsv_blue_hue120": abs(ch(px(0, 0, 255), "H") - 120) <= atol,
        "hsv_value_is_max": abs(ch(px(10, 200, 30), "V") - 200) <= atol,
    }
    return checks
