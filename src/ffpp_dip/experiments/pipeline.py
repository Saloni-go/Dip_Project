"""Experiment orchestration. Requires: branch outputs and an evaluation run that include the
compression levels to compare (one outputs.dir in which dataset.compressions lists every level).

Steps (each writes to <outputs.dir>/evaluation/runs/<run_name>/experiments/):
  availability  read-only scan of the dataset: which levels / videos exist (never downloads)
  controls      experimental controls + limitations ledger
  cross_method  commonality, method similarity, pairwise method tests, family summaries
  compression   feature shift, signal retention, stability classes (needs >= 2 levels)
  decoding      frame types / keyframes / timestamp errors of sampled frames, cross-copy frame
                alignment, frame-type dependence of compression changes; optionally writes the
                alternative I-frame manifest (never replaces the default manifest)
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from ..config import resolve_path
from ..evaluation.integrate import FAMILIES, eval_dir, wide_table
from ..evaluation.pipeline import run_dir
from ..utils.io import atomic_write_df, atomic_write_json, read_table
from . import availability as av
from .compression import feature_shift, signal_retention, stability_classes
from .controls import run_controls
from .cross_method import commonality, family_method_summary, method_similarity, pairwise_methods
from .decoding import (build_iframe_manifest, frame_alignment, frame_decoding_table, frame_type_feature_effects,
                       write_iframe_manifest)

log = logging.getLogger(__name__)


def exp_dir(cfg: dict) -> Path:
    return run_dir(cfg) / "experiments"


def _effects(cfg: dict) -> pd.DataFrame:
    p = run_dir(cfg) / "effects.parquet"
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing - run scripts/statistical_analysis.py analyze first")
    return pd.read_parquet(p)


def _levels(cfg: dict, effects: pd.DataFrame | None = None) -> list[str]:
    from ..evaluation.heterogeneity import COMPRESSION_ORDER
    present = set(effects["compression"]) if effects is not None else set(cfg["dataset"]["compressions"])
    return [c for c in COMPRESSION_ORDER if c in present]


def run_availability(cfg: dict) -> dict:
    from ..pipeline import dataset_root
    out = exp_dir(cfg) / "availability"
    table = av.availability(dataset_root(cfg), cfg["dataset"]["methods"])
    atomic_write_df(table, out / "availability.csv")
    atomic_write_df(av.summary(table), out / "summary.csv")
    miss = av.missing(table, cfg["experiments"]["reference_level"])
    atomic_write_df(miss, out / "missing.csv")
    log.info("availability: %s", av.summary(table).to_dict("records") if len(table) else "no videos found")
    return {"videos": int(len(table)), "missing_rows": int(len(miss))}


def run_controls_step(cfg: dict) -> dict:
    levels = _levels(cfg)
    checks, limits = run_controls(cfg, levels)
    out = exp_dir(cfg) / "controls"
    atomic_write_df(checks, out / "controls.csv")
    atomic_write_df(limits, out / "limitations.csv")
    log.info("controls: %s", dict(zip(checks["check"], checks["status"])))
    return {"failed": checks.loc[checks["status"] == "fail", "check"].tolist(), "limitations": int(len(limits))}


def run_cross_method(cfg: dict) -> dict:
    eff = _effects(cfg)
    out = exp_dir(cfg) / "cross_method"
    com = commonality(eff)
    atomic_write_df(com, out / "commonality.csv")
    counts = com.groupby(["family", "compression", "pattern"], observed=True).size().rename("n").reset_index()
    atomic_write_df(counts, out / "commonality_counts.csv")
    atomic_write_df(method_similarity(eff), out / "method_similarity.csv")
    atomic_write_df(family_method_summary(eff), out / "family_method_summary.csv")
    parts = []
    xcfg = cfg["experiments"]
    for fam in [f for f in FAMILIES if f in set(eff["family"])]:
        wide, feats = wide_table(cfg, fam)
        for comp in _levels(cfg, eff):
            parts.append(pairwise_methods(wide, feats, fam, comp, xcfg))
    pw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    atomic_write_df(pw, out / "pairwise_methods.csv")
    return {"patterns": counts.groupby("pattern")["n"].sum().to_dict() if len(counts) else {}}


def run_compression(cfg: dict) -> dict:
    eff = _effects(cfg)
    levels = _levels(cfg, eff)
    out = exp_dir(cfg) / "compression"
    if len(levels) < 2:
        msg = f"only {levels} present - compression comparison needs >= 2 levels (nothing is downloaded automatically)"
        atomic_write_json({"skipped": msg}, out / "summary.json")
        log.warning("compression: %s", msg)
        return {"skipped": msg}
    ref = cfg["experiments"]["reference_level"]
    shifts = []
    for fam in [f for f in FAMILIES if f in set(eff["family"])]:
        wide, feats = wide_table(cfg, fam)
        shifts.append(feature_shift(wide, feats, fam, ref, levels, cfg["experiments"]))
    shift = pd.concat(shifts, ignore_index=True) if shifts else pd.DataFrame()
    atomic_write_df(shift, out / "feature_shift.csv")
    try:
        cs = pd.read_csv(run_dir(cfg) / "compression_sensitivity.csv")
    except (pd.errors.EmptyDataError, FileNotFoundError):
        cs = pd.DataFrame()
    ret = signal_retention(eff, cs, ref)
    atomic_write_df(ret, out / "signal_retention.csv")
    cls = stability_classes(ret, shift, cfg["experiments"])
    atomic_write_df(cls, out / "stability_classes.csv")
    counts = cls.groupby(["family", "method", "level", "stability_class"]).size().rename("n").reset_index() if len(cls) else cls
    atomic_write_df(counts, out / "stability_counts.csv")
    return {"levels": levels, "classes": cls["stability_class"].value_counts().to_dict() if len(cls) else {}}


def run_decoding(cfg: dict, write_iframe: bool = False) -> dict:
    from ..pipeline import dataset_root, output_paths
    P = output_paths(cfg)
    root = dataset_root(cfg)
    out = exp_dir(cfg) / "decoding"
    manifest = read_table(P["manifest"])
    meta = read_table(P["meta"]) if P["meta"].is_file() else None
    dec = frame_decoding_table(manifest, root, meta)
    atomic_write_df(dec, out / "frame_decoding.parquet")
    summary = {"n_sampled": int(len(manifest)), "n_probed": int(len(dec))}
    if len(dec):
        share = dec.groupby("compression")["pict_type"].value_counts(normalize=True).round(4)
        summary["pict_type_share"] = {f"{c}/{t}": float(v) for (c, t), v in share.items()}
        summary["max_abs_time_error_s"] = float(dec["time_error"].abs().max())
        summary["frame_count_mismatch_videos"] = int((dec.drop_duplicates("rel_path").eval("n_frames_ffprobe != n_frames_opencv")).sum())
    levels = sorted(manifest["compression"].unique())
    ref = cfg["experiments"]["reference_level"]
    if len(levels) > 1 and ref in levels:
        al = frame_alignment(manifest, root, ref, int(cfg["experiments"]["alignment_max_offset"]))
        atomic_write_df(al, out / "frame_alignment.csv")
        summary["misaligned_frames"] = int((al["best_offset"] != 0).sum()) if len(al) else 0
        parts = []
        for fam in [f for f in FAMILIES if (eval_dir(cfg) / "features_long" / f"{f}.parquet").is_file()]:
            wide, feats = wide_table(cfg, fam)
            ft = frame_type_feature_effects(wide, dec, feats, ref)
            if len(ft):
                ft.insert(0, "family", fam)
                parts.append(ft)
        atomic_write_df(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), out / "frame_type_effects.csv")
    if write_iframe:
        x = cfg["experiments"]
        man, lim = build_iframe_manifest(manifest, dec, root, levels, int(x["iframe_n_frames"]), int(x["iframe_min_frames"]))
        p = write_iframe_manifest(P["manifest"].parent, man, lim)
        summary["iframe_manifest"] = {"path": str(p), "rows": int(len(man)), "excluded_targets": int(len(lim))}
    atomic_write_json(summary, out / "summary.json")
    log.info("decoding: %s", summary)
    return summary
