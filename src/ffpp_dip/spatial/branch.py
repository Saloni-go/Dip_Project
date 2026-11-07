"""Spatial branch adapter for the shared runner (analysis/runner.py).

Per face shard:
  features      sp_* columns (features.py), one row per crop
  arrays        hist_gauss / hist_lpyr / hist_gradmag / hist_lapresp  [N, channels, levels, bins] int32
  accumulators  (first configured channel only, every scale k)
                lpyrabs_sum__<cat>__<k>, gradmagabs_sum__<cat>__<k>   sums of |L_k| and |grad G_k|
                n__<cat>                                              number of crops in the sums
                lpyrpairdiff_sum__<method>__<k>, gradmagpairdiff_sum__<method>__<k>
                    sums of (|map_fake| - |map_real|) over matched pairs (aligned crop windows)
                pairdiff_n__<method>                                  number of pairs
Originals are processed first so their maps are available for the paired differences.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.runner import ShardResult
from .features import SpatialSpec, spatial_features

EXCLUDED_SETTINGS = ("plots", "compare")


def _add(acc: dict, key: str, value) -> None:
    v = np.asarray(value, dtype=np.float64)
    acc[key] = acc[key] + v if key in acc else v.copy()


class SpatialBranch:
    name = "spatial"
    version = "1"

    def settings(self, cfg: dict) -> dict:
        return {k: v for k, v in cfg["spatial"].items() if k not in EXCLUDED_SETTINGS}

    def process_shard(self, crops: np.ndarray, rows: pd.DataFrame, s: dict) -> ShardResult:
        spec = SpatialSpec.from_settings(s)
        n = len(rows)
        chunk = max(1, int(s["chunk_size"]))
        maps = bool(s.get("accumulate_maps", True))
        roles = rows["role"].to_numpy()
        methods = rows["method"].fillna("original").to_numpy()
        keys = rows["match_key"].to_numpy()

        parts: list[pd.DataFrame] = []
        arrays: dict[str, np.ndarray] = {}
        acc: dict[str, np.ndarray] = {}
        real_maps: dict[str, dict] = {}
        for subset in (np.flatnonzero(roles == "original"), np.flatnonzero(roles != "original")):
            for start in range(0, len(subset), chunk):
                sel = subset[start:start + chunk]
                feats, hists, kept = spatial_features(crops[sel], spec, keep_maps=maps)
                feats.index = sel
                parts.append(feats)
                for name, h in hists.items():
                    if name not in arrays:
                        arrays[name] = np.zeros((n, *h.shape[1:]), dtype=h.dtype)
                    arrays[name][sel] = h
                if not maps:
                    continue
                for j, i in enumerate(sel):
                    cat = "original" if roles[i] == "original" else methods[i]
                    _add(acc, f"n__{cat}", 1.0)
                    for (m, k), arr in kept.items():
                        _add(acc, f"{m}abs_sum__{cat}__{k}", arr[j])
                    if roles[i] == "original":
                        real_maps[keys[i]] = {mk: arr[j] for mk, arr in kept.items()}
                    elif keys[i] in real_maps:
                        ref = real_maps[keys[i]]
                        for (m, k), arr in kept.items():
                            _add(acc, f"{m}pairdiff_sum__{cat}__{k}", arr[j] - ref[(m, k)])
                        _add(acc, f"pairdiff_n__{cat}", 1.0)
        features = pd.concat(parts).sort_index() if parts else pd.DataFrame(index=range(0))
        return ShardResult(features.reset_index(drop=True), arrays, acc)
