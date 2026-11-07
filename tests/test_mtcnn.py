"""Real MTCNN on a real face (skimage astronaut). Skipped until torch + facenet-pytorch are installed."""
import numpy as np
import pytest

pytest.importorskip("facenet_pytorch")

from ffpp_dip.faces.detectors import MTCNNDetector, select_face  # noqa: E402
from ffpp_dip.synthetic import astronaut_frame  # noqa: E402


def test_mtcnn_finds_astronaut_face():
    import cv2
    det = MTCNNDetector(threads=2)
    frames = [cv2.cvtColor(astronaut_frame(i, 10, (640, 480), face=True), cv2.COLOR_BGR2RGB) for i in (0, 3)]
    frames.append(cv2.cvtColor(astronaut_frame(5, 10, (640, 480), face=False), cv2.COLOR_BGR2RGB))
    out = det.detect(frames)
    for dets in out[:2]:
        sel, n_conf, _ = select_face(dets, 0.9)
        assert sel is not None and sel.prob > 0.95 and n_conf >= 1
        x1, y1, x2, y2 = sel.box
        assert 30 < x2 - x1 < 200 and y1 > 480 - 288 - 10       # face lies inside the pasted photo
    assert select_face(out[2], 0.9)[0] is None                  # empty canvas: no face
