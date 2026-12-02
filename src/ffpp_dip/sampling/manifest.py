"""Build the frame manifest: which frame indices to analyse in which video.

Fair comparison rule: every video that shares a target id (the original
``XXX`` and all manipulated ``XXX_*`` across methods, and across compressions
when align_across_compressions=True) receives the *same* frame indices, drawn
from the frame range common to all of them. ``match_key`` joins an original
frame with its manipulated counterparts.

frame_maps (optional, {target: {fake index: original index}}, dataset/alignment.py): for datasets whose fakes are
not index-aligned with the original (DFD, one fake per target). The indices are then drawn uniformly from the
fake's frames that have a valid match; the fake is read at k and the original at j(k). match_key and
match_frame carry k for both, so every pairing (match_key, face crop window) follows the time mapping.
"""
from __future__ import annotations

import pandas as pd

from .sampler import stable_seed, uniform_indices

MANIFEST_COLUMNS = ["sample_id", "match_key", "target_id", "source_id", "role", "method", "compression", "rel_path",
                    "frame_index", "sample_rank", "n_sampled", "timestamp_s", "fps", "width", "height", "codec",
                    "n_frames_video", "n_frames_common", "split", "match_frame"]
_ROLE_ORDER = {"original": 0, "manipulated": 1}


def build_frame_manifest(pairs: pd.DataFrame, meta: pd.DataFrame, n_frames: int, margin_frames: int = 0,
                         jitter: bool = False, seed: int = 0,
                         align_across_compressions: bool = True,
                         frame_maps: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = pairs[pairs["usable"].astype(bool)]
    mi = meta.drop_duplicates("rel_path").set_index("rel_path")
    keys = ["target_id"] if align_across_compressions else ["compression", "target_id"]
    rows, groups = [], []
    for _, g in usable.groupby(keys, sort=True):
        target = g["target_id"].iloc[0]
        videos: dict[str, dict] = {}
        for r in g.to_dict("records"):
            videos.setdefault(r["original_rel_path"], dict(role="original", method="original",
                                                           compression=r["compression"], source_id=None))
            videos[r["manipulated_rel_path"]] = dict(role="manipulated", method=r["method"],
                                                     compression=r["compression"], source_id=r["source_id"])
        split = g["split"].iloc[0] if "split" in g.columns else None
        n_common = int(min(int(mi.at[p, "n_frames"]) for p in videos))
        fmap = frame_maps.get(str(target)) if frame_maps is not None else None
        if frame_maps is not None:
            if not fmap or len({v["method"] for v in videos.values() if v["role"] != "original"}) != 1:
                continue  # a time mapping needs exactly one fake per target
            valid = sorted(fmap)
            n_common = len(valid)
            pos = uniform_indices(n_common, n_frames, margin_frames, jitter, stable_seed(seed, target))
            idx = [valid[int(p)] for p in pos]
        else:
            idx = uniform_indices(n_common, n_frames, margin_frames, jitter, stable_seed(seed, target))
        groups.append(dict(target_id=target, compressions=";".join(sorted(g["compression"].unique())),
                           n_videos=len(videos), n_frames_common=n_common, n_sampled=len(idx),
                           frame_indices=" ".join(map(str, idx))))
        for path, info in videos.items():
            fps = float(mi.at[path, "fps"]) if pd.notna(mi.at[path, "fps"]) else float("nan")
            for rank, k in enumerate(idx):
                k = int(k)
                fi = int(fmap[k]) if fmap is not None and info["role"] == "original" else k
                rows.append(dict(
                    sample_id=f"{info['compression']}/{info['method']}/{target}/{fi:06d}",
                    match_key=f"{info['compression']}/{target}/{k:06d}", match_frame=k,
                    target_id=target, source_id=info["source_id"], role=info["role"], method=info["method"],
                    compression=info["compression"], rel_path=path, frame_index=fi, sample_rank=rank,
                    n_sampled=len(idx), timestamp_s=fi / fps if fps > 0 else float("nan"), fps=fps,
                    width=int(mi.at[path, "width"]), height=int(mi.at[path, "height"]),
                    codec=mi.at[path, "codec"], n_frames_video=int(mi.at[path, "n_frames"]),
                    n_frames_common=n_common, split=split))
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if len(manifest):
        manifest = (manifest.assign(_r=manifest["role"].map(_ROLE_ORDER))
                    .sort_values(["compression", "target_id", "_r", "method", "frame_index"])
                    .drop(columns="_r").reset_index(drop=True))
    return manifest, pd.DataFrame(groups)
