"""Deterministic uniform temporal sampling.

The usable range [margin, n_frames - margin) is split into k equal integer bins
(k = min(n_samples, usable frames)). Without jitter the centre of each bin is
taken; with jitter one frame per bin is drawn from a RNG seeded by
stable_seed(global seed, target id), so results are identical across runs,
machines and Python processes (no reliance on Python's randomised hash()).
"""
from __future__ import annotations

import hashlib

import numpy as np


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def uniform_indices(n_frames, n_samples: int, margin_frames: int = 0, jitter: bool = False,
                    seed: int = 0) -> np.ndarray:
    empty = np.empty(0, dtype=np.int64)
    if n_frames is None or n_samples <= 0:
        return empty
    lo, hi = int(margin_frames), int(n_frames) - int(margin_frames)
    usable = hi - lo
    if usable <= 0:
        return empty
    k = min(int(n_samples), usable)
    edges = lo + (usable * np.arange(k + 1, dtype=np.int64)) // k  # strictly increasing since usable >= k
    if jitter:
        idx = edges[:-1] + np.random.default_rng(seed).integers(0, edges[1:] - edges[:-1])
    else:
        idx = (edges[:-1] + edges[1:] - 1) // 2
    return idx.astype(np.int64)
