"""Video-decoding investigation: is frame sampling affected by compression, keyframes, decoding or
timestamp rounding?

Motivation. FF++ c23/c40 are H.264 encodes (CRF 23 / 40). In H.264, I-frames are coded on their own
(intra prediction + transform coding), while P/B-frames are predicted from other frames by motion
compensation and carry a residual, usually at a coarser quantisation. Two consequences for a
per-frame forensic analysis:
  1. Within one compressed video, low-level statistics (high frequencies, residual energy, block
     traces, colour residuals) can depend on the frame TYPE, independently of the manipulation.
     If real and fake videos have different GOP structures, uniformly sampled frames may mix
     frame types differently in real and fake videos -> a confound.
  2. The c0, c23 and c40 copies are separate encodes; frame i of one copy should show the same
     picture as frame i of another, but this has to be verified (decoder start-up, dropped/duplicated
     frames, timestamp rounding of index <-> time conversions).
The default uniform sampling is NOT changed. This module (a) measures these effects for the frames
already sampled, and (b) can write an ALTERNATIVE manifest restricted to I-frames
(frame_manifest_iframe.parquet), to be used only by choosing sampling.manifest_variant: iframe in a
separate outputs directory.

Per video (ffprobe, one decode pass; `-show_frames`):
  frame n: pict_type (I/P/B), key_frame, pts (time base units), best_effort_timestamp_time
Per sampled frame (frame_decoding.parquet):
  pict_type, is_key, gop_pos (frames since the last keyframe), gop_len (keyframe interval),
  t_index = frame_index / fps (what the manifest stores), t_pts (decoded presentation time),
  time_error = t_index - t_pts, n_frames_ffprobe vs n_frames_opencv
Cross-copy alignment (frame_alignment.parquet), for every sampled frame of every video available at
c0 and another level: PSNR(frame_c0[i], frame_c[i + k]) for k in [-K, K]; best_offset = argmax k
(0 = aligned); psnr_aligned = PSNR at k = 0; also returned for the luma channel only.
"""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..utils.io import atomic_write_df, df_content_hash
from ..video.meta import find_ffprobe
from ..video.reader import iter_frames_at

log = logging.getLogger(__name__)


def probe_frames(path: str | Path, timeout: int = 900) -> pd.DataFrame:
    ffprobe = find_ffprobe()
    if ffprobe is None:
        raise RuntimeError("ffprobe not found")
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
           "frame=pict_type,key_frame,pts,best_effort_timestamp_time", "-of", "json", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip()[:300])
    frames = json.loads(res.stdout or "{}").get("frames", [])
    df = pd.DataFrame(frames)
    if df.empty:
        return df
    df["frame_index"] = np.arange(len(df))
    df["key_frame"] = df["key_frame"].astype(int)
    df["t_pts"] = pd.to_numeric(df.get("best_effort_timestamp_time"), errors="coerce")
    keys = np.flatnonzero(df["key_frame"].to_numpy() == 1)
    last = np.maximum.accumulate(np.where(df["key_frame"].to_numpy() == 1, df["frame_index"].to_numpy(), -1))
    df["gop_pos"] = np.where(last >= 0, df["frame_index"] - last, np.nan)
    df["gop_len"] = float(np.median(np.diff(keys))) if len(keys) > 1 else np.nan
    return df[["frame_index", "pict_type", "key_frame", "t_pts", "gop_pos", "gop_len"]]


def frame_decoding_table(manifest: pd.DataFrame, root: Path, video_meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join every sampled frame with its decoding facts (one ffprobe pass per video)."""
    rows = []
    nmeta = video_meta.set_index("rel_path")["n_frames"] if video_meta is not None else None
    for rel, g in manifest.groupby("rel_path", sort=True):
        try:
            fr = probe_frames(root / rel)
        except Exception as exc:
            log.warning("probe_frames %s: %s", rel, exc)
            continue
        m = g.merge(fr, on="frame_index", how="left")
        m["t_index"] = m["frame_index"] / m["fps"]
        m["time_error"] = m["t_index"] - m["t_pts"]
        m["n_frames_ffprobe"] = len(fr)
        m["n_frames_opencv"] = nmeta.get(rel, np.nan) if nmeta is not None else np.nan
        m["is_key"] = m["key_frame"] == 1
        rows.append(m)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def frame_alignment(manifest: pd.DataFrame, root: Path, reference: str = "c0", max_offset: int = 2) -> pd.DataFrame:
    """PSNR between frame i of the reference copy and frames i+k of the other copies (luma)."""
    rows = []
    man = manifest.copy()
    man["cat"] = np.where(man["role"] == "original", "original", man["method"])
    for (cat, target), g in man.groupby(["cat", "target_id"]):
        ref = g[g["compression"] == reference]
        if ref.empty:
            continue
        idx = sorted(ref["frame_index"].unique())
        want = sorted({i + k for i in idx for k in range(-max_offset, max_offset + 1) if i + k >= 0})
        ref_frames = {i: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for i, f in iter_frames_at(root / ref["rel_path"].iloc[0], idx)}
        for comp, gc in g[g["compression"] != reference].groupby("compression"):
            try:
                other = {i: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for i, f in iter_frames_at(root / gc["rel_path"].iloc[0], want)}
            except Exception as exc:
                log.warning("alignment %s %s %s: %s", cat, target, comp, exc)
                continue
            for i in idx:
                if i not in ref_frames:
                    continue
                ps = {k: _psnr(ref_frames[i], other[i + k]) for k in range(-max_offset, max_offset + 1) if (i + k) in other}
                if not ps:
                    continue
                best = max(ps, key=ps.get)
                rows.append({"category": cat, "target_id": target, "compression": comp, "frame_index": i,
                             "best_offset": best, "psnr_aligned": ps.get(0, np.nan), "psnr_best": ps[best],
                             "psnr_margin": ps.get(0, np.nan) - max([v for k, v in ps.items() if k != 0], default=np.nan)})
    return pd.DataFrame(rows)


def build_iframe_manifest(manifest: pd.DataFrame, decoding: pd.DataFrame, root: Path, levels, n_frames: int,
                          min_frames: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Alternative manifest: for each target, frame indices that are keyframes in EVERY video of the
    target group (original + all methods, all `levels`), evenly thinned to n_frames. Targets with fewer
    than min_frames common keyframes are excluded and listed in the returned limitations table.
    Requires full per-video frame tables, so the videos are probed again here (all frames, not only
    the sampled ones)."""
    groups, limits, rows = {}, [], []
    man = manifest[manifest["compression"].isin(levels)]
    videos = man.drop_duplicates("rel_path")
    keyframes: dict[str, set] = {}
    for rel in videos["rel_path"]:
        try:
            fr = probe_frames(root / rel)
            keyframes[rel] = set(fr.loc[fr["key_frame"] == 1, "frame_index"])
        except Exception as exc:
            keyframes[rel] = set()
            log.warning("iframe manifest: probe failed for %s: %s", rel, exc)
    for target, g in man.groupby("target_id"):
        rels = g["rel_path"].unique()
        common = set.intersection(*(keyframes[r] for r in rels)) if len(rels) else set()
        n_common = int(g["n_frames_common"].iloc[0])
        common = sorted(i for i in common if i < n_common)
        if len(common) < min_frames:
            limits.append({"target_id": target, "n_common_keyframes": len(common),
                           "reason": f"fewer than {min_frames} keyframes shared by all {len(rels)} videos"})
            continue
        pick = [common[int(round(x))] for x in np.linspace(0, len(common) - 1, min(n_frames, len(common)))]
        pick = sorted(set(pick))
        groups[target] = pick
        base = g.drop_duplicates("rel_path")
        for r in base.to_dict("records"):
            for rank, fi in enumerate(pick):
                rec = dict(r)
                rec.update(frame_index=fi, sample_rank=rank, n_sampled=len(pick), timestamp_s=fi / r["fps"],
                           sample_id=f"{r['compression']}/{r['method']}/{target}/{fi:06d}",
                           match_key=f"{r['compression']}/{target}/{fi:06d}")
                rows.append(rec)
    out = pd.DataFrame(rows, columns=manifest.columns) if rows else manifest.iloc[0:0]
    return out, pd.DataFrame(limits)


def write_iframe_manifest(sampling_dir: Path, manifest: pd.DataFrame, limits: pd.DataFrame) -> Path:
    p = sampling_dir / "frame_manifest_iframe.parquet"
    atomic_write_df(manifest, p)
    atomic_write_df(limits, sampling_dir / "frame_manifest_iframe_limitations.csv")
    (sampling_dir / "frame_manifest_iframe.meta.json").write_text(json.dumps(
        {"rows": int(len(manifest)), "targets": int(manifest["target_id"].nunique()) if len(manifest) else 0,
         "content_sha256": df_content_hash(manifest), "excluded_targets": int(len(limits))}, indent=2))
    return p


def frame_type_feature_effects(wide: pd.DataFrame, decoding: pd.DataFrame, features: list[str], reference: str = "c0") -> pd.DataFrame:
    """Does the compression-induced change of a feature depend on the frame type?
    For each (category, compression != reference, feature): per video, mean |x_c - x_ref| over I-frames
    and over non-I-frames (frame types of the compressed copy); exact/MC sign-flip test across videos of
    the paired difference (I minus non-I). Videos without both frame types among the sampled frames are skipped."""
    from ..evaluation.inference import sign_flip_pvalue
    rng = np.random.default_rng(0)
    dec = decoding[["sample_id", "pict_type"]]
    w = wide.merge(dec, on="sample_id", how="left")
    w["xc"] = w["category"] + "/" + w["target_id"].astype(str) + "/" + w["frame_index"].astype(str)
    ref = w[w["compression"] == reference].set_index("xc")
    rows = []
    for comp, wc in w[w["compression"] != reference].groupby("compression"):
        wc = wc[wc["xc"].isin(ref.index)]
        is_i = (wc["pict_type"] == "I").to_numpy()
        for cat, g in wc.groupby("category"):
            gi = (g["pict_type"] == "I").to_numpy()
            for f in features:
                delta = np.abs(g[f].to_numpy() - ref.loc[g["xc"], f].to_numpy())
                per = pd.DataFrame({"v": g["video_id"].to_numpy(), "i": gi, "d": delta}).dropna()
                piv = per.groupby(["v", "i"])["d"].mean().unstack()
                if True not in piv.columns or False not in piv.columns:
                    continue
                D = (piv[True] - piv[False]).dropna().to_numpy()
                if len(D) < 2:
                    continue
                p, _ = sign_flip_pvalue(D, 5000, 16, rng)
                rows.append({"category": cat, "compression": comp, "feature": f, "n_videos": len(D),
                             "mean_change_I": float(piv[True].mean()), "mean_change_nonI": float(piv[False].mean()),
                             "mean_diff_I_minus_nonI": float(D.mean()), "p_signflip": p})
        del is_i
    return pd.DataFrame(rows)
