"""Temporal analysis: clip sampling, clip features (static / flicker / motion), end-to-end on synthetic videos."""
import numpy as np
import pandas as pd

from ffpp_dip import pipeline
from ffpp_dip.config import load_config
from ffpp_dip.faces.detectors import ColorBlobDetector
from ffpp_dip.synthetic import face_spec, make_synthetic_ffpp
from ffpp_dip.temporal.extract import clip_starts, run_extract
from ffpp_dip.temporal.features import clip_features, region_masks


def test_clip_starts_disjoint_and_inside():
    s = clip_starts(300, 8, 8)
    assert len(s) == 8 and np.diff(s).min() >= 8 and s.min() >= 0 and s.max() + 8 <= 300
    for n in (30, 33, 17, 8):
        short = clip_starts(n, 8, 8)
        assert len(short) == min(8, n // 8) and short.min() >= 0 and short.max() + 8 <= n
        assert len(short) == 1 or np.diff(short).min() >= 8
    assert len(clip_starts(7, 8, 8)) == 0


def _textured(seed=0, size=224):
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 215, size=(size // 8, size // 8, 3)).astype(np.uint8)
    import cv2
    return cv2.resize(base, (size, size), interpolation=cv2.INTER_CUBIC)


def test_static_clip_has_no_temporal_change():
    f = _textured()
    out = clip_features([f.copy() for _ in range(6)])
    assert out["tp_diff_Y_inner"] == 0 and out["tp_warp_Y_inner"] < 1e-3 and out["tp_Y_mean_sd"] == 0
    assert out["ts_Y_mean"] > 0 and np.isnan(out["tp_diff_Y_ratio"])
    assert clip_features([f] * 6, static_only=True) == {k: v for k, v in out.items() if k.startswith("ts_")}


def test_inner_flicker_vs_global_motion():
    rng = np.random.default_rng(1)
    f = _textured(1).astype(np.int16)
    inner, _ = region_masks(224)
    sigma = 1.0 + 5.0 * inner[..., None]                                     # weak noise everywhere, strong in the core
    flick = [np.clip(f + rng.normal(0, 1, f.shape) * sigma, 0, 255).astype(np.uint8) for _ in range(8)]
    a = clip_features(flick)
    assert a["tp_diff_Y_ratio"] > 3 and a["tp_warp_Y_ratio"] > 1.5        # change concentrated in the face core
    moving = [np.roll(f, k, axis=1).astype(np.uint8) for k in range(8)]    # smooth global translation
    b = clip_features(moving)
    assert b["tp_warp_Y_inner"] < 0.5 * b["tp_diff_Y_inner"]               # motion compensation explains it
    assert b["tp_flow_mag_inner"] > 0.5 and a["tp_acc_ratio_Y"] > b["tp_acc_ratio_Y"]


def test_extract_end_to_end(workdir, monkeypatch):
    root = workdir / "ff"
    methods = ["Deepfakes", "FaceSwap"]
    make_synthetic_ffpp(root, spec=face_spec("drawn", methods), extra_files={}, n_frames=30)
    cfg = load_config(overrides={
        "dataset": {"root": str(root), "methods": methods, "expected_pairs": [["000", "001"]]},
        "metadata": {"decode_check": "full", "workers": 1}, "sampling": {"n_frames": 10},
        "faces": {"detector": "color_blob"}, "temporal": {"n_clips": 3, "clip_length": 4},
        "outputs": {"dir": str(workdir / "out")}, "logging": {"dir": str(workdir / "logs")}})
    pipeline.run_all(cfg)
    summary = run_extract(cfg, detector=ColorBlobDetector())
    f = pd.read_parquet(workdir / "out" / "temporal" / "features.parquet")
    clips = pd.read_csv(workdir / "out" / "temporal" / "clips.csv", dtype={"target_id": str})
    assert len(clips) == 6 and set(clips["status"]) <= {"ok", "no_face"}
    ok = clips[clips["status"] == "ok"]
    assert len(f) == 3 * len(ok) and summary["n_rows"] == len(f)                 # original + 2 fakes per clip
    assert (f.groupby("match_key")["role"].apply(set) == {"original", "manipulated"}).all()
    assert {c for c in f.columns if c.startswith("tp_")} and {c for c in f.columns if c.startswith("ts_")}
    assert np.isfinite(f[[c for c in f.columns if c.startswith("tp_diff")]].to_numpy()).all()

    from ffpp_dip.temporal import extract

    opened = []
    read = extract.iter_frames_at

    def record_reads(path, indices):
        opened.append(path)
        return read(path, indices)

    monkeypatch.setattr(extract, "iter_frames_at", record_reads)
    cfg["temporal"]["box_source"] = "self"
    cfg["branch_dirs"]["temporal"] = "temporal_self"
    summary = run_extract(cfg, detector=ColorBlobDetector())
    self_clips = pd.read_csv(workdir / "out" / "temporal_self" / "clips.csv")
    self_features = pd.read_parquet(workdir / "out" / "temporal_self" / "features.parquet")
    assert len(opened) == len(set(opened)) == 6
    assert len(self_clips) == 18 and {"original", "manipulated"} == set(self_clips["role"])
    assert summary["n_rows"] == (self_clips["status"] == "ok").sum()
    assert set(self_features["sample_id"]) == set(f["sample_id"])
    assert not self_features.empty

    manifest = pd.read_parquet(workdir / "out" / "sampling" / "frame_manifest.parquet")
    target, videos = extract.video_groups(manifest)[0]
    frame_map = {i: i + 2 for i in range(28)}
    for source in ("original", "self"):
        temporal = {**cfg["temporal"], "box_source": source}
        rows, _ = extract._target_job((target, videos, root, temporal, cfg["faces"], ColorBlobDetector(), frame_map))
        mapped = pd.DataFrame(rows)
        assert len(mapped) == 9
        offset = mapped["video_clip_start"] - mapped["clip_start"]
        assert (offset == 2 * mapped["role"].eq("original")).all()


def test_video_groups_across_levels_share_one_reference():
    from ffpp_dip.temporal.extract import video_groups
    rows = []
    for lv in ("c0", "c23"):
        rows += [{"rel_path": f"{lv}/o/000", "role": "original", "method": "original", "compression": lv,
                  "source_id": None, "n_frames_common": 100, "split": "train", "target_id": "000"},
                 {"rel_path": f"{lv}/f/000_001", "role": "manipulated", "method": "FaceSwap", "compression": lv,
                  "source_id": "001", "n_frames_common": 100, "split": "train", "target_id": "000"}]
    m = pd.DataFrame(rows)
    per_level = video_groups(m)
    across = video_groups(m, across_levels=True)
    assert len(per_level) == 2 and len(across) == 1 and len(across[0][1]) == 4
    assert across[0][1][0]["role"] == "original" and across[0][1][0]["compression"] == "c0"


def test_aligned_clip_starts_need_consecutive_original_frames():
    from ffpp_dip.temporal.extract import aligned_clip_starts
    # fake frame k shows original frame k + 10, except that the fake skips one original frame after k = 49
    fmap = {k: k + 10 if k < 50 else k + 11 for k in range(100)}
    starts = aligned_clip_starts(fmap, n_clips=6, clip_length=8)
    assert len(starts) >= 4
    for s in starts:
        js = [fmap[int(s) + i] for i in range(8)]
        assert js == list(range(js[0], js[0] + 8))          # same moments, same time step as the original
        assert not (s <= 49 < s + 7)                        # no clip across the skipped frame
    assert (np.diff(starts) >= 8).all()                     # disjoint clips
    gaps = {k: v for k, v in fmap.items() if k % 10 != 3}  # unmatched fake frames are never inside a clip
    for s in aligned_clip_starts(gaps, 5, 8):
        assert all(int(s) + i in gaps for i in range(8))
