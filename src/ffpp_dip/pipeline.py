"""Dataset-preparation pipeline: inspect -> metadata -> manifest.

Every step reads the previous step's tables from outputs/ and writes its own
tables atomically, so steps can be re-run independently and an interrupted
run never leaves partial files. Only a handful of files are written in total
(important for the /share1 file-count quota).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from .config import REPO_ROOT, resolve_path
from .dataset.inventory import PROBE_STATUSES, scan_dataset
from .dataset.layout import canonical_compression
from .dataset.naming import normalize_id
from .dataset.pairing import annotate_pairs
from .dataset.splits import expected_sources, load_splits, split_of_ids
from .sampling.manifest import build_frame_manifest
from .utils.io import atomic_write_df, atomic_write_json, df_content_hash, git_state, read_table
from .video.meta import collect_metadata, find_ffprobe

log = logging.getLogger("ffpp_dip.pipeline")


def output_paths(cfg: dict) -> dict[str, Path]:
    out = resolve_path(cfg["outputs"]["dir"])
    inv, meta, smp = out / "inventory", out / "metadata", out / "sampling"
    return {
        "out": out,
        "files": inv / "files.csv", "pairs": inv / "pairs.csv", "issues": inv / "issues.csv",
        "inventory_summary": inv / "summary.json",
        "meta": meta / "video_metadata.csv", "meta_cache": meta / "probe_cache.jsonl",
        "pairs_annotated": meta / "pairs_annotated.csv", "metadata_summary": meta / "summary.json",
        "manifest": smp / "frame_manifest.parquet", "manifest_csv": smp / "frame_manifest.csv",
        "groups": smp / "sampling_groups.csv", "manifest_meta": smp / "manifest_meta.json",
    }


def dataset_root(cfg: dict) -> Path:
    root = cfg["dataset"].get("root")
    if not root:
        raise ValueError("dataset.root is not set (config or --root)")
    return resolve_path(root)


def _expected(cfg: dict):
    ds = cfg["dataset"]
    ep = ds.get("expected_pairs", "splits")
    if ep in (None, "none"):
        return None, None
    if ep == "splits":
        splits = load_splits(resolve_path(ds["splits_dir"]))
    else:
        splits = {"custom": [(normalize_id(a), normalize_id(b)) for a, b in ep]}
    return expected_sources(splits), split_of_ids(splits)


def resolve_workers(cfg: dict) -> int:
    w = cfg["metadata"].get("workers", "auto")
    if w in (None, "auto"):
        return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or 1))  # 1 on the login node
    return max(1, int(w))


def _provenance(cfg: dict, step: str) -> dict:
    return {"step": step, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git": git_state(REPO_ROOT),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "config": cfg}


def run_inspect(cfg: dict):
    P, ds = output_paths(cfg), cfg["dataset"]
    root = dataset_root(cfg)
    exp, split_of = _expected(cfg)
    log.info("inspect: root=%s compressions=%s methods=%s subset=%s", root, ds["compressions"], ds["methods"],
             ds.get("id_subset"))
    inv = scan_dataset(root, ds["compressions"], ds["methods"], ds["video_extensions"], exp, ds.get("id_subset"),
                       split_of)
    atomic_write_df(inv.files, P["files"])
    atomic_write_df(inv.pairs, P["pairs"])
    atomic_write_df(inv.issues, P["issues"])
    summary = inv.summary()
    atomic_write_json({**summary, "dataset_root": str(root), "provenance": _provenance(cfg, "inspect")},
                      P["inventory_summary"])
    log.info("inspect: %d entries, %d usable pairs, issues=%s", summary["n_entries"], summary["usable_pairs"],
             summary["issues_by_code"])
    return inv


def run_metadata(cfg: dict):
    P, md = output_paths(cfg), cfg["metadata"]
    if not P["files"].is_file():
        raise FileNotFoundError(f"{P['files']} missing - run the 'inspect' step first")
    if md["use_ffprobe"] and not find_ffprobe():
        log.warning("ffprobe not found - codec/bit-rate columns will be filled from OpenCV only")
    files = read_table(P["files"])
    meta = collect_metadata(files, dataset_root(cfg), P["meta_cache"], PROBE_STATUSES, md["use_ffprobe"],
                            md["decode_check"], resolve_workers(cfg))
    atomic_write_df(meta, P["meta"])
    annotated = annotate_pairs(read_table(P["pairs"]), meta)
    atomic_write_df(annotated, P["pairs_annotated"])
    summary = {
        "n_videos": int(len(meta)), "n_unreadable": int((~meta["readable"].astype(bool)).sum()),
        "pairs_by_status": {k: int(v) for k, v in annotated["pair_status"].value_counts().items()},
        "usable_pairs": int(annotated["usable"].sum()),
        "frame_count_mismatch_pairs": int(annotated["flags"].fillna("").str.contains("frame_count_mismatch").sum()),
        "provenance": _provenance(cfg, "metadata"),
    }
    atomic_write_json(summary, P["metadata_summary"])
    log.info("metadata: %d videos (%d unreadable); pair status %s", summary["n_videos"], summary["n_unreadable"],
             summary["pairs_by_status"])
    return meta, annotated


def run_align(cfg: dict):
    """Empirical temporal-alignment check of every usable pair (dataset/alignment.py).
    Misaligned pairs become unusable (pair_status frame_misaligned) before frame sampling."""
    from .dataset.alignment import check_pairs

    P, s = output_paths(cfg), cfg["dataset"]["alignment_check"]
    if cfg["dataset"].get("frame_map", {}).get("enabled"):
        return run_frame_map(cfg)
    if not s.get("enabled", True):
        log.info("align: disabled")
        return None
    pairs = read_table(P["pairs_annotated"])
    res = check_pairs(pairs, dataset_root(cfg), s)
    atomic_write_df(res, P["pairs_annotated"].with_name("pair_alignment.csv"))
    bad = set(res.loc[~res["aligned"].astype(bool), "pair_id"]) if len(res) else set()
    sel = pairs["pair_id"].isin(bad)
    pairs.loc[sel, "pair_status"] = "frame_misaligned"
    pairs.loc[sel, "usable"] = False
    atomic_write_df(pairs, P["pairs_annotated"])
    log.info("align: %d pairs checked, %d misaligned -> unusable: %s", len(res), len(bad), sorted(bad))
    return res


def _frame_map_path(cfg: dict) -> Path:
    return output_paths(cfg)["pairs_annotated"].with_name("frame_map.parquet")


def run_frame_map(cfg: dict):
    """Per-frame time mapping fake -> original for fakes that are not index-aligned (DFD; dataset/alignment.py).
    Computed at the faces.box_reference level (else the first listed level) and used for every level; the frame
    counts of each video must agree across levels. Pairs with fewer valid frames than sampling.n_frames become
    unusable (pair_status frame_unmatched)."""
    from .dataset.alignment import build_frame_maps

    P, s = output_paths(cfg), cfg["dataset"]["frame_map"]
    pairs = read_table(P["pairs_annotated"])
    ref = cfg["faces"].get("box_reference")
    comps = [canonical_compression(c) for c in cfg["dataset"]["compressions"]]
    ref = ref if ref in comps else comps[0]
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    maps, summ = build_frame_maps(pairs, dataset_root(cfg), s, ref, workers)
    atomic_write_df(maps, _frame_map_path(cfg))
    atomic_write_df(summ, P["pairs_annotated"].with_name("frame_map_summary.csv"))
    meta = read_table(P["meta"]).drop_duplicates("rel_path").set_index("rel_path")
    need = int(cfg["sampling"]["n_frames"])
    bad = set(summ.loc[summ["n_valid"] < need, "target_id"].astype(str)) if len(summ) else set()
    for t, g in pairs[pairs["usable"].astype(bool)].groupby("target_id"):
        for col in ("original_rel_path", "manipulated_rel_path"):
            if g[col].map(lambda p: int(meta.at[p, "n_frames"])).nunique() > 1:
                log.warning("frame map: %s %s has different frame counts across levels -> unusable", t, col)
                bad.add(str(t))
    sel = pairs["target_id"].astype(str).isin(bad | (set(pairs["target_id"].astype(str)) - set(summ["target_id"].astype(str))))
    pairs.loc[sel & pairs["usable"].astype(bool), "pair_status"] = "frame_unmatched"
    pairs.loc[sel, "usable"] = False
    atomic_write_df(pairs, P["pairs_annotated"])
    log.info("frame map at %s: %d pairs, valid share median %.2f; unusable: %s", ref, len(summ),
             summ["valid_share"].median() if len(summ) else float("nan"), sorted(bad))
    return summ


def run_manifest(cfg: dict):
    P, s = output_paths(cfg), cfg["sampling"]
    if not P["pairs_annotated"].is_file():
        raise FileNotFoundError(f"{P['pairs_annotated']} missing - run the 'metadata' step first")
    fmaps = None
    if cfg["dataset"].get("frame_map", {}).get("enabled"):
        fm = read_table(_frame_map_path(cfg))
        fm = fm[fm["valid"].astype(bool)]
        fmaps = {str(t): dict(zip(g["fake_index"].astype(int), g["orig_index"].astype(int)))
                 for t, g in fm.groupby("target_id")}
    manifest, groups = build_frame_manifest(read_table(P["pairs_annotated"]), read_table(P["meta"]),
                                            int(s["n_frames"]), int(s["margin_frames"]), bool(s["jitter"]),
                                            int(s["seed"]), bool(s["align_across_compressions"]), frame_maps=fmaps)
    atomic_write_df(manifest, P["manifest"])
    if s.get("write_csv", True):
        atomic_write_df(manifest, P["manifest_csv"])
    atomic_write_df(groups, P["groups"])
    meta = {"n_rows": int(len(manifest)), "n_videos": int(manifest["rel_path"].nunique()) if len(manifest) else 0,
            "n_targets": int(len(groups)), "content_sha256": df_content_hash(manifest),
            "sampling": s, "provenance": _provenance(cfg, "manifest")}
    atomic_write_json(meta, P["manifest_meta"])
    log.info("manifest: %d frame rows over %d videos / %d targets (sha256 %s...)", meta["n_rows"], meta["n_videos"],
             meta["n_targets"], meta["content_sha256"][:12])
    return manifest, groups


def run_all(cfg: dict):
    run_inspect(cfg)
    run_metadata(cfg)
    run_align(cfg)
    return run_manifest(cfg)
