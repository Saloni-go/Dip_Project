"""Experimental controls and the limitations ledger.

Checks (status ok / limitation / fail), written to controls.csv:
  ids_consistent          the same target ids (and per method the same source ids) at every level
  frames_aligned          identical sampled frame indices per target across levels (sampling manifest
                          with align_across_compressions = true)
  preprocessing_identical one face-preprocessing config hash for all crops
  crop_windows_shared     identical crop windows across levels for the same (target, frame)
                          (requires faces.box_reference = <level>; otherwise reported as limitation)
  resolution_equal        frame size identical across levels per target
  feature_definitions     each branch has one config hash; and settings that intentionally depend on
                          compression (resampling preprocess/jpeg_suppression = auto) are flagged
Per-item exclusions (target missing at a level, unmatched frames, failed detections at one level)
go to limitations.csv (scope, key, level, reason). Comparisons only use fully matched items; the
ledger documents everything that was dropped.
"""
from __future__ import annotations

import pandas as pd

from ..analysis.runner import branch_dir
from ..config import resolve_path

BRANCHES = ("wavelet", "spatial", "resampling", "colour")


def _row(check, status, detail):
    return {"check": check, "status": status, "detail": detail}


def run_controls(cfg: dict, levels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_root = resolve_path(cfg["outputs"]["dir"])
    faces = pd.read_parquet(out_root / "faces" / "faces.parquet")
    faces = faces[faces["compression"].isin(levels)]
    checks, limits = [], []

    # ids
    ids = faces.groupby(["compression", "role", "method"], dropna=False)["target_id"].apply(lambda s: frozenset(s))
    ref_targets = {}
    for (comp, role, meth), s in ids.items():
        ref_targets.setdefault((role, meth), {})[comp] = s
    bad = []
    for key, by in ref_targets.items():
        common = frozenset.intersection(*by.values()) if by else frozenset()
        for comp, s in by.items():
            for t in sorted(s - common):
                limits.append({"scope": f"{key[0]}/{key[1]}", "key": t, "level": comp,
                               "reason": "target not available at every compression level"})
            if s != common:
                bad.append(f"{key}@{comp}")
        if len(by) < len(levels):
            bad.append(f"{key} missing levels {sorted(set(levels) - set(by))}")
    checks.append(_row("ids_consistent", "ok" if not bad else "limitation", "; ".join(bad[:10])))

    # frame alignment
    fr = faces.groupby(["target_id", "compression"])["frame_index"].apply(lambda s: tuple(sorted(set(s))))
    mis = [t for t, g in fr.groupby(level=0) if len(set(g)) > 1]
    checks.append(_row("frames_aligned", "ok" if not mis else "fail",
                       f"{len(mis)} targets with different frame indices across levels" if mis else "same indices"))
    for t in mis:
        limits.append({"scope": "frames", "key": t, "level": "*", "reason": "sampled frame indices differ across levels"})

    # preprocessing
    hashes = faces["config_hash"].dropna().unique()
    checks.append(_row("preprocessing_identical", "ok" if len(hashes) == 1 else "fail", f"{len(hashes)} face config hashes"))

    # crop windows
    ok = faces[faces["status"] == "ok"].copy()
    ok["cat"] = ok["method"].where(ok["role"] == "manipulated", "original")
    win = ok.groupby(["cat", "target_id", "frame_index"])[["crop_x0", "crop_y0", "crop_side"]].nunique()
    differing = int((win.max(axis=1) > 1).sum())
    box_ref = cfg["faces"].get("box_reference", "per_compression")
    status = "ok" if differing == 0 else ("limitation" if box_ref == "per_compression" else "fail")
    checks.append(_row("crop_windows_shared", status,
                       f"{differing} (category, target, frame) with different windows across levels; "
                       f"faces.box_reference={box_ref}"))
    for comp, g in faces[faces["status"] != "ok"].groupby("compression"):
        for r in g.itertuples():
            limits.append({"scope": "faces", "key": r.sample_id, "level": comp, "reason": f"face status {r.status}"})

    # resolution
    res = faces.groupby(["target_id"])[["frame_w", "frame_h"]].nunique()
    nres = int((res.max(axis=1) > 1).sum())
    checks.append(_row("resolution_equal", "ok" if nres == 0 else "fail", f"{nres} targets with differing frame size"))

    # feature definitions
    det = []
    for b in BRANCHES:
        p = branch_dir(cfg, b) / "features.parquet"
        if p.is_file():
            h = pd.read_parquet(p, columns=["config_hash"])["config_hash"].nunique()
            det.append(f"{b}: {h} hash(es)")
    rs = cfg.get("resampling", {})
    auto = [k for k in ("preprocess", "jpeg_suppression") if rs.get(k) == "auto"]
    status = "limitation" if auto else "ok"
    checks.append(_row("feature_definitions", status,
                       "; ".join(det) + (f"; resampling {auto}=auto -> preprocessing differs by compression "
                                         "(paper setting); set fixed values for definition-identical comparisons"
                                         if auto else "")))
    return pd.DataFrame(checks), pd.DataFrame(limits, columns=["scope", "key", "level", "reason"])
