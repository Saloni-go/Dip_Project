import numpy as np
import pytest

from ffpp_dip.faces.detectors import Detection, select_face
from ffpp_dip.faces.geometry import CropBox, crop_box_for, enlarged_square, extract_crop, iou, resize_interpolation


def test_enlargement_is_1_3_of_long_side():
    cx, cy, side = enlarged_square((100, 100, 200, 150), 1.3)
    assert (cx, cy, side) == (150, 125, pytest.approx(130.0))
    cb = crop_box_for((100, 100, 200, 150), 640, 480)
    assert (cb.x0, cb.y0, cb.side, cb.x1, cb.y1) == (85, 60, 130, 215, 190)
    assert not (cb.shifted or cb.shrunk or cb.padded)


def test_square_is_centred_on_face():
    cb = crop_box_for((300.4, 200.2, 380.9, 300.7), 1280, 720)
    face_c = ((300.4 + 380.9) / 2, (200.2 + 300.7) / 2)
    assert abs((cb.x0 + cb.x1) / 2 - face_c[0]) <= 1 and abs((cb.y0 + cb.y1) / 2 - face_c[1]) <= 1
    assert cb.side == round(1.3 * 100.5)


def test_shift_keeps_size_inside_frame():
    cb = crop_box_for((0, 100, 100, 200), 640, 480)          # square would start at x=-15
    assert (cb.x0, cb.side, cb.shifted, cb.shrunk) == (0, 130, True, False)
    cb = crop_box_for((560, 400, 640, 480), 640, 480)        # bottom-right corner
    assert cb.x1 == 640 and cb.y1 == 480 and cb.side == 104 and cb.shifted


def test_shrink_when_larger_than_frame():
    cb = crop_box_for((0, 0, 100, 100), 120, 110)
    assert (cb.side, cb.shrunk, cb.x0, cb.y0) == (110, True, 0, 0)
    assert cb.x1 <= 120 and cb.y1 <= 110


def test_pad_mode_keeps_geometry_and_zero_fills():
    frame = np.full((480, 640, 3), 200, np.uint8)
    cb = crop_box_for((0, 100, 100, 200), 640, 480, boundary="pad")
    assert (cb.x0, cb.side, cb.padded) == (-15, 130, True)
    crop, _ = extract_crop(frame, cb, out_size=130)
    assert crop.shape == (130, 130, 3)
    assert crop[:, :15].max() == 0 and crop[:, 15:].min() == 200


def test_extract_crop_shape_dtype_and_channel_order():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[100:300, 200:400, 0] = 255                          # channel 0 (R in an RGB frame)
    cb = crop_box_for((200, 100, 400, 300), 640, 480)
    crop, interp = extract_crop(frame, cb, 224)
    assert crop.shape == (224, 224, 3) and crop.dtype == np.uint8 and interp == "area"
    c = crop[112, 112]
    assert c[0] == 255 and c[1] == 0 and c[2] == 0            # channel order untouched


def test_resize_interpolation_choice():
    assert resize_interpolation(300, 224) == "area"
    assert resize_interpolation(100, 224) == "cubic"
    assert resize_interpolation(100, 224, "linear") == "linear"
    with pytest.raises(ValueError):
        resize_interpolation(100, 224, "nearestish")


def test_crop_matches_manual_resize():
    import cv2
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (360, 480, 3), dtype=np.uint8)
    cb = CropBox(50, 40, 260, 260.0)
    crop, _ = extract_crop(frame, cb, 224, "area")
    ref = cv2.resize(frame[40:300, 50:310], (224, 224), interpolation=cv2.INTER_AREA)
    assert np.array_equal(crop, ref)


def test_select_face_and_iou():
    dets = [Detection((0, 0, 10, 10), 0.99), Detection((0, 0, 50, 50), 0.95), Detection((0, 0, 90, 90), 0.5)]
    sel, n_conf, n_all = select_face(dets, 0.9, "largest")
    assert sel.box == (0, 0, 50, 50) and (n_conf, n_all) == (2, 3)
    assert select_face(dets, 0.9, "most_confident")[0].prob == 0.99
    assert select_face(dets, 0.999)[0] is None
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0 and iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
