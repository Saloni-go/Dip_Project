"""Pair alignment check: an aligned fake passes, a temporally shifted fake is caught."""
import numpy as np

from ffpp_dip.dataset.alignment import check_pair
from ffpp_dip.synthetic import write_face_video

S = {"n_frames": 6, "max_offset": 3, "tolerance_db": 0.5, "min_fraction": 0.8, "downscale": 1}


def _shifted_video(path, n, shift):
    import cv2
    from ffpp_dip.synthetic import drawn_face_frame
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 240))
    for i in range(n):
        w.write(drawn_face_frame(i + shift, n + shift, (320, 240), variant=1))
    w.release()
    return path


def test_aligned_and_shifted(workdir):
    orig = write_face_video(workdir / "o.mp4", 40, "drawn")
    good = write_face_video(workdir / "g.mp4", 40, "drawn", variant=1)
    r = check_pair(orig, good, 40, 40, S)
    assert r["aligned"] and r["modal_best_offset"] == 0
    bad = _shifted_video(workdir / "b.mp4", 37, 2)          # fake frame i shows original frame i + 2
    r = check_pair(orig, bad, 40, 37, S)
    assert not r["aligned"] and r["modal_best_offset"] == 2


def test_frame_map_recovers_offset(workdir):
    from ffpp_dip.dataset.alignment import frame_map_pair
    orig = write_face_video(workdir / "o.mp4", 40, "drawn")
    fake = _shifted_video(workdir / "f.mp4", 30, 5)          # starts at original frame 5 (DFD-like)
    m = frame_map_pair(orig, fake, 40, 30, {"downscale": 1, "min_psnr_db": 20.0, "min_margin_db": 0.0,
                                            "window": 5, "max_dev": 2})
    v = m[m["valid"]]
    assert len(v) >= 25
    assert (v["offset"] == 5).mean() > 0.9


def test_manifest_with_frame_map():
    import pandas as pd
    from ffpp_dip.sampling.manifest import build_frame_manifest
    pairs = pd.DataFrame([{"usable": True, "target_id": "000", "source_id": "001", "method": "DeepFakeDetection",
                           "compression": "c23", "original_rel_path": "o.mp4", "manipulated_rel_path": "f.mp4",
                           "split": "test"}])
    meta = pd.DataFrame([{"rel_path": "o.mp4", "n_frames": 100, "fps": 24.0, "width": 64, "height": 48, "codec": "h264"},
                         {"rel_path": "f.mp4", "n_frames": 60, "fps": 24.0, "width": 64, "height": 48, "codec": "h264"}])
    fmap = {"000": {k: k + 30 for k in range(5, 55)}}
    man, _ = build_frame_manifest(pairs, meta, 8, frame_maps=fmap)
    o, f = man[man["role"] == "original"], man[man["role"] == "manipulated"]
    assert len(o) == len(f) == 8
    j = o.merge(f, on="match_key", suffixes=("_o", "_f"))
    assert len(j) == 8 and (j["frame_index_o"] == j["frame_index_f"] + 30).all()
    assert j["frame_index_f"].between(5, 54).all() and (j["match_frame_o"] == j["frame_index_f"]).all()


def test_recovery_uses_common_crop_and_end_offset(workdir):
    import cv2

    from ffpp_dip.dataset.recovery import audit_pair

    def write(path, frames):
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (width, height))
        assert writer.isOpened()
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()

    frames = np.random.default_rng(42).integers(0, 256, size=(35, 64, 86, 3), dtype=np.uint8)
    original, fake = workdir / "original.avi", workdir / "fake.avi"
    write(original, frames)
    cropped = frames[5:, :, 11:75].copy()
    cropped[:, :, 18:46] = 50  # synthetic face edit outside the alignment strips
    write(fake, cropped)

    result = audit_pair(original, fake)
    assert result["status"] == "recovered"
    assert result["original_crop_left"] == 11
    assert result["fake_to_original_frame_offset"] == 5
    assert (result["fake_frame_start"], result["fake_frame_stop"]) == (0, 30)

    write(fake, cropped[::-1])
    assert audit_pair(original, fake)["status"] == "ambiguous"
