"""Attach video metadata to the pair table and re-check pair validity.

A pair stays usable only if both videos decode and have identical resolution
(required for pixel-aligned comparison). Frame-count / FPS differences are
recorded as flags; the sampler then restricts itself to the common frame range.
"""
from __future__ import annotations

import pandas as pd

META_FIELDS = ("n_frames", "fps", "width", "height", "codec", "readable")


def annotate_pairs(pairs: pd.DataFrame, meta: pd.DataFrame, fps_rel_tol: float = 1e-3) -> pd.DataFrame:
    mi = meta.drop_duplicates("rel_path").set_index("rel_path")

    def lookup(path):
        return mi.loc[path] if isinstance(path, str) and path in mi.index else None

    out = []
    for rec in pairs.to_dict("records"):
        flags = [f for f in str(rec.get("flags") or "").split(";") if f and f != "nan"]
        o, m = lookup(rec.get("original_rel_path")), lookup(rec.get("manipulated_rel_path"))
        for prefix, row in (("orig", o), ("manip", m)):
            for f in META_FIELDS:
                rec[f"{prefix}_{f}"] = row[f] if row is not None else None
        status = rec["pair_status"]
        o_ok = o is not None and bool(o["readable"])
        m_ok = m is not None and bool(m["readable"])
        if status == "ok":
            if not o_ok:
                status = "undecodable_original"
            elif not m_ok:
                status = "undecodable_manipulated"
            elif (int(o["width"]), int(o["height"])) != (int(m["width"]), int(m["height"])):
                status = "resolution_mismatch"
        rec["frame_count_diff"] = None
        rec["n_frames_common"] = None
        if o_ok and m_ok:
            n_o, n_m = int(o["n_frames"]), int(m["n_frames"])
            rec["frame_count_diff"] = n_m - n_o
            rec["n_frames_common"] = min(n_o, n_m)
            if n_o != n_m:
                flags.append("frame_count_mismatch")
            if abs(float(o["fps"]) - float(m["fps"])) > fps_rel_tol * max(float(o["fps"]), 1e-9):
                flags.append("fps_mismatch")
        rec["pair_status"] = status
        rec["usable"] = status == "ok"
        rec["flags"] = ";".join(dict.fromkeys(flags))
        out.append(rec)
    return pd.DataFrame(out)
