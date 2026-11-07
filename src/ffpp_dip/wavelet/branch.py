"""Wavelet branch adapter for the shared runner (analysis/runner.py).

Per face shard it produces
  features      one row per crop (wav_* columns, see features.py)
  arrays        hist [N, 3, 4, bins] int32 fixed-bin coefficient histograms
  accumulators  absmap_sum__<category> [3, 4, h, w] and absmap_n__<category>
                    -> mean |coefficient| map per category (original + each method)
                pairdiff_sum__<method> [3, 4, h, w] and pairdiff_n__<method>
                    -> mean paired difference |c_fake| - |c_real| over matched frames
                       (crops share the crop window, so the maps are spatially aligned)
Originals are processed first so their |coef| maps are available when the matching
manipulated crops of the same shard are processed (face shards keep every video of a
target together, so all pairs of a target live in one shard).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.runner import ShardResult
from .features import HistSpec, band_features
from .transform import dwt_batch

EXCLUDED_SETTINGS = ("plots", "compare")


def _add(acc: dict, key: str, value) -> None:
    v = np.asarray(value, dtype=np.float64)
    acc[key] = acc[key] + v if key in acc else v.copy()


class WaveletBranch:
    name = "wavelet"
    version = "1"

    def settings(self, cfg: dict) -> dict:
        return {k: v for k, v in cfg["wavelet"].items() if k not in EXCLUDED_SETTINGS}

    def process_shard(self, crops: np.ndarray, rows: pd.DataFrame, s: dict) -> ShardResult:
        n = len(rows)
        spec = HistSpec.from_settings(s)
        chunk = max(1, int(s["chunk_size"]))
        maps = bool(s.get("accumulate_maps", True))
        roles = rows["role"].to_numpy()
        methods = rows["method"].fillna("original").to_numpy()
        keys = rows["match_key"].to_numpy()
        order_real = np.flatnonzero(roles == "original")
        order_fake = np.flatnonzero(roles != "original")

        parts: list[pd.DataFrame] = []
        hists = np.zeros((n, 3, 4, spec.bins), dtype=np.int32)
        acc: dict[str, np.ndarray] = {}
        real_abs: dict[str, np.ndarray] = {}
        for subset in (order_real, order_fake):
            for start in range(0, len(subset), chunk):
                sel = subset[start:start + chunk]
                coef = dwt_batch(crops[sel], s["wavelet"], s["mode"], s["scale"])
                feats, h = band_features(coef, spec, s["percentiles"], float(s["near_zero_threshold"]))
                feats.index = sel
                parts.append(feats)
                hists[sel] = h
                if not maps:
                    continue
                absc = np.abs(coef).astype(np.float32)
                for j, i in enumerate(sel):
                    cat = "original" if roles[i] == "original" else methods[i]
                    _add(acc, f"absmap_sum__{cat}", absc[j])
                    _add(acc, f"absmap_n__{cat}", 1.0)
                    if roles[i] == "original":
                        real_abs[keys[i]] = absc[j]
                    elif keys[i] in real_abs:
                        _add(acc, f"pairdiff_sum__{cat}", absc[j] - real_abs[keys[i]])
                        _add(acc, f"pairdiff_n__{cat}", 1.0)
        features = pd.concat(parts).sort_index() if parts else pd.DataFrame(index=range(0))
        return ShardResult(features.reset_index(drop=True), {"hist": hists}, acc)
