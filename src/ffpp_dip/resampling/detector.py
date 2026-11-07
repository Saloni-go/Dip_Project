"""End-to-end detector (paper Fig. 7): preprocess -> DFT -> patch correlations at all distances
-> local maxima counts -> NFA -> [JPEG distance suppression] -> [bidirectional cross validation].

    det = ResamplingDetector(settings)
    res = det.detect(gray_image, compression="c0")
    res.nfa["v"]  NFA(d) along the first axis (rows, "vertical" in the reference code)
    res.nfa["h"]  NFA(d) along the second axis (columns)
    res.nfa["cv_v"], res.nfa["cv_h"]  after cross validation (Eq. 23)
Decision (paper Sec. III-A): the image is called resampled if at least one distance has NFA < epsilon.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .crossval import cross_validate
from .nfa import compute_nfa
from .preprocess import luminance, preprocess
from .spectral import correlations_all_distances, patch_grid, spectrum

UNCOMPRESSED = ("c0", "raw", None)


def expected_distances(m: int, n: int, include_neighbours: bool = True) -> list[int]:
    """Distances where resampling from M to N samples puts correlation peaks: d = +-M (mod N)
    (paper Sec. III-A; App. E adds d +- 1 for non-aligned resampling grids)."""
    base = {int(m % n), int((-m) % n)}
    if include_neighbours:
        base |= {(b + s) % n for b in list(base) for s in (-1, 1)}
    return sorted(d for d in base if d != 0)


def candidate_original_sizes(d: int, n: int, max_size: int | None = None) -> list[int]:
    """{+-d + kN, k in Z} intersected with positive integers (paper Sec. III-A, last paragraph)."""
    max_size = max_size or 4 * n
    out = set()
    for k in range(0, max_size // n + 2):
        for s in (d + k * n, -d + k * n):
            if 0 < s <= max_size:
                out.add(int(s))
    return sorted(out)


@dataclass
class DetectionResult:
    shape: tuple[int, int]
    preproc_info: dict
    nfa: dict = field(default_factory=dict)        # axis -> NFA array
    details: dict = field(default_factory=dict)    # axis -> compute_nfa() output (without nfa)
    jpeg_handling: bool = False
    residual: np.ndarray | None = None
    rho: dict = field(default_factory=dict)        # axis -> correlation matrix (only if keep_rho)


class ResamplingDetector:
    def __init__(self, settings: dict):
        self.s = settings

    def preprocess_method(self, compression: str | None) -> str:
        m = self.s["preprocess"]
        if m != "auto":
            return m
        return "rank" if compression in UNCOMPRESSED else "tv"   # paper Sec. III-B / IV-A

    def jpeg_handling(self, compression: str | None) -> bool:
        j = self.s["jpeg_suppression"]
        if j == "auto":
            return compression not in UNCOMPRESSED   # extension to H.264 - see docs
        return bool(j)

    def _axis(self, residual: np.ndarray, jpeg: bool, keep_rho: bool):
        rho = correlations_all_distances(spectrum(residual), float(self.s["patch_ratio"]))
        out = compute_nfa(rho, int(self.s["r"]), self.s["variant"], jpeg, int(self.s["jpeg_block"]),
                          int(self.s["jpeg_post_suppress"]))
        return out, (rho if keep_rho else None)

    def detect(self, img: np.ndarray, compression: str | None = "c0", keep_residual: bool = False,
               keep_rho: bool = False) -> DetectionResult:
        gray = luminance(img)
        n1, n2 = gray.shape
        l1, l2, r1, r2 = patch_grid(n1, n2, float(self.s["patch_ratio"]))
        if min(n1, n2) < 2 * int(self.s["r"]) + 3 or r1 * r2 < 1:
            raise ValueError(f"image {gray.shape} too small for r={self.s['r']}")
        residual, info = preprocess(gray, self.preprocess_method(compression), self.s)
        jpeg = self.jpeg_handling(compression)
        res = DetectionResult((n1, n2), info, jpeg_handling=jpeg, residual=residual if keep_residual else None)
        dirs = self.s["directions"]
        if dirs in ("both", "v"):
            o, rho = self._axis(residual, jpeg, keep_rho)
            res.nfa["v"] = o.pop("nfa")
            res.details["v"] = o
            if rho is not None:
                res.rho["v"] = rho
        if dirs in ("both", "h"):
            o, rho = self._axis(residual.T, jpeg, keep_rho)
            res.nfa["h"] = o.pop("nfa")
            res.details["h"] = o
            if rho is not None:
                res.rho["h"] = rho
        if dirs == "both" and self.s["cross_validation"]:
            beta, var = float(self.s["beta"]), self.s["variant"]
            res.nfa["cv_v"] = cross_validate(res.nfa["v"], res.nfa["h"], beta, var)
            res.nfa["cv_h"] = cross_validate(res.nfa["h"], res.nfa["v"], beta, var)
        return res
