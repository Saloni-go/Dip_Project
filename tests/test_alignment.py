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
