"""Colour branch adapter for the shared runner (analysis/runner.py).

Per face shard:
  features      col_* columns (features.py)
  arrays        hist_<channel>_<map>  [N, bins] int32 fixed-range histograms (raw and residual)
  accumulators  for channels in colour.map_channels (default Y, Cb, Cr):
                hpabs_sum__<cat>__<ch> mean |high-pass residual| maps; n__<cat>
                hppairdiff_sum__<method>__<ch> sum of |R_fake| - |R_real| over matched pairs; pairdiff_n__<method>
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.runner import ShardResult
from .features import ColourSpec, colour_features

EXCLUDED_SETTINGS = ("plots", "compare")


def _add(acc: dict, key: str, value) -> None:
    v = np.asarray(value, dtype=np.float64)
    acc[key] = acc[key] + v if key in acc else v.copy()


class ColourBranch:
    name = "colour"
    version = "1"

    def settings(self, cfg: dict) -> dict:
        return {k: v for k, v in cfg["colour"].items() if k not in EXCLUDED_SETTINGS}

    def process_shard(self, crops: np.ndarray, rows: pd.DataFrame, s: dict) -> ShardResult:
        spec = ColourSpec.from_settings(s)
        n = len(rows)
        chunk = max(1, int(s["chunk_size"]))
        keep = tuple(c for c in s["map_channels"] if c in spec.channels) if s.get("accumulate_maps", True) else ()
        roles = rows["role"].to_numpy()
        methods = rows["method"].fillna("original").to_numpy()
        keys = rows["match_key"].to_numpy()
        parts, arrays, acc, real_maps = [], {}, {}, {}
        for subset in (np.flatnonzero(roles == "original"), np.flatnonzero(roles != "original")):
            for start in range(0, len(subset), chunk):
                sel = subset[start:start + chunk]
                feats, hists, kept = colour_features(crops[sel], spec, keep)
                feats.index = sel
                parts.append(feats)
                for k, h in hists.items():
                    if k not in arrays:
                        arrays[k] = np.zeros((n, h.shape[-1]), dtype=np.int32)
                    arrays[k][sel] = h
                for j, i in enumerate(sel):
                    cat = "original" if roles[i] == "original" else methods[i]
                    if not kept:
                        continue
                    _add(acc, f"n__{cat}", 1.0)
                    for ch, arr in kept.items():
                        _add(acc, f"hpabs_sum__{cat}__{ch}", arr[j])
                    if roles[i] == "original":
                        real_maps[keys[i]] = {ch: arr[j] for ch, arr in kept.items()}
                    elif keys[i] in real_maps:
                        for ch, arr in kept.items():
                            _add(acc, f"hppairdiff_sum__{cat}__{ch}", arr[j] - real_maps[keys[i]][ch])
                        _add(acc, f"pairdiff_n__{cat}", 1.0)
        features = pd.concat(parts).sort_index() if parts else pd.DataFrame(index=range(0))
        return ShardResult(features.reset_index(drop=True), arrays, acc)
