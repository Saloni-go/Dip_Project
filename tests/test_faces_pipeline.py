from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ffpp_dip import pipeline
from ffpp_dip.config import load_config
from ffpp_dip.faces.detectors import ColorBlobDetector
from ffpp_dip.faces.preprocess import faces_dir, run_preprocess
from ffpp_dip.faces.store import FaceCropStore, shard_paths
from ffpp_dip.faces.visualize import crop_sheet, failure_sheet
from ffpp_dip.synthetic import face_spec, make_synthetic_ffpp
from ffpp_dip.utils.io import atomic_write_df, read_table

METHODS = ["Deepfakes", "FaceSwap"]


@pytest.fixture()
def face_cfg(workdir):
    root = workdir / "ff"
    make_synthetic_ffpp(root, spec=face_spec("drawn", METHODS), extra_files={}, n_frames=30)
    cfg = load_config(overrides={
        "dataset": {"root": str(root), "methods": METHODS, "expected_pairs": [["000", "001"]]},
        "metadata": {"decode_check": "full", "workers": 1},
        "sampling": {"n_frames": 10},
        "faces": {"detector": "color_blob", "targets_per_shard": 1, "visualization_dir": str(workdir / "vis")},
        "outputs": {"dir": str(workdir / "out")}, "logging": {"dir": str(workdir / "logs")}})
    pipeline.run_all(cfg)
    return cfg


def test_every_manifest_row_is_recorded(face_cfg):
    summary = run_preprocess(face_cfg, detector=ColorBlobDetector(), progress=False)
    manifest = read_table(pipeline.output_paths(face_cfg)["manifest"])
    faces = pd.read_parquet(faces_dir(face_cfg) / "faces.parquet")
    assert len(faces) == len(manifest) == summary["n_rows"] == 2 * 3 * 10
    assert set(faces["sample_id"]) == set(manifest["sample_id"])
    # original 001 has no face in frames 4..11 -> sampled frames 4, 7, 10 fail; fakes inherit the failure
    o = faces[(faces["role"] == "original") & (faces["status"] == "no_face")]
    assert o[["target_id", "frame_index"]].values.tolist() == [["001", 4], ["001", 7], ["001", 10]]
    nr = faces[faces["status"] == "no_reference_box"]
    assert len(nr) == 6 and set(nr["frame_index"]) == {4, 7, 10}
    failed = pd.read_csv(faces_dir(face_cfg) / "failed_detections.csv")
    assert len(failed) == 9 and set(failed["status"]) == {"no_face", "no_reference_box"}
    assert summary["pairs"] == {"total": 40, "both_ok": 34, "unmatched": 0}


def test_crops_geometry_and_pairing(face_cfg):
    run_preprocess(face_cfg, detector=ColorBlobDetector(), progress=False)
    store = FaceCropStore(faces_dir(face_cfg))
    ok = store.ok
    own = ok[ok["box_source"] == "self"]
    side = np.maximum(own["face_x2"] - own["face_x1"], own["face_y2"] - own["face_y1"])
    assert np.allclose(own["enl_side"] / side, 1.3)
    assert ((own["crop_side"] - (1.3 * side).round()).abs() <= 1).all()
    assert own["crop_shifted"].any()                                    # face reaches the frame border
    assert (ok["crop_x0"] >= 0).all() and (ok["crop_x1"] <= ok["frame_w"]).all()
    assert (ok["crop_y1"] <= ok["frame_h"]).all() and not ok["crop_padded"].any()
    assert set(ok["frame_w"]) == {320} and set(ok["frame_h"]) == {240}
    # pixel-aligned pairs: same crop window for real and fake frames
    pairs = store.pairs()
    assert len(pairs) == 34
    m = ok.set_index("sample_id")
    for r in pairs.itertuples():
        a, b = m.loc[r.sample_id_real], m.loc[r.sample_id_fake]
        assert (a.crop_x0, a.crop_y0, a.crop_side) == (b.crop_x0, b.crop_y0, b.crop_side)
    crops = store.get(pairs["sample_id_fake"].head(5))
    assert crops.shape == (5, 224, 224, 3) and crops.dtype == np.uint8
    c = store.crop(*ok.iloc[0][["shard", "shard_row"]])
    assert c[112, 112, 0] > c[112, 112, 2]                              # RGB: skin is red-dominant
    assert (ok["self_iou_with_crop_source"].dropna() > 0.8).all()       # fakes' own detection agrees


def test_storage_is_chunked(face_cfg):
    run_preprocess(face_cfg, detector=ColorBlobDetector(), progress=False)
    d = faces_dir(face_cfg)
    files = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())
    assert files == ["faces.parquet", "failed_detections.csv", "pair_consistency.csv",
                     "shards/shard_00000.npy", "shards/shard_00000.parquet",
                     "shards/shard_00001.npy", "shards/shard_00001.parquet", "summary.json"]
    arr = np.load(shard_paths(d, 0)[0], mmap_mode="r")
    assert arr.dtype == np.uint8 and arr.shape[1:] == (224, 224, 3)


def test_restart_skips_finished_shards(face_cfg):
    run_preprocess(face_cfg, detector=ColorBlobDetector(), progress=False)
    det = ColorBlobDetector()
    run_preprocess(face_cfg, detector=det, progress=False)
    assert det.calls == 0
    shard_paths(faces_dir(face_cfg), 1)[1].unlink()                    # simulate a job killed mid-shard
    run_preprocess(face_cfg, detector=det, progress=False)
    assert det.calls > 0 and shard_paths(faces_dir(face_cfg), 1)[1].is_file()
    changed = {**face_cfg, "faces": {**face_cfg["faces"], "enlarge": 1.5}}  # new config -> recompute
    det2 = ColorBlobDetector()
    run_preprocess(changed, detector=det2, progress=False)
    assert det2.calls > 0


def test_read_errors_are_recorded(face_cfg):
    P = pipeline.output_paths(face_cfg)
    manifest = read_table(P["manifest"])
    extra = manifest[manifest["role"] == "manipulated"].iloc[[0]].copy()
    extra["frame_index"] = 500
    extra["sample_id"] = extra["sample_id"].str.replace(r"/\d+$", "/000500", regex=True)
    extra["match_key"] = extra["match_key"].str.replace(r"/\d+$", "/000500", regex=True)
    atomic_write_df(pd.concat([manifest, extra], ignore_index=True), P["manifest"])
    summary = run_preprocess(face_cfg, detector=ColorBlobDetector(), progress=False)
    faces = pd.read_parquet(faces_dir(face_cfg) / "faces.parquet")
    bad = faces[faces["frame_index"] == 500]
    assert bad["status"].tolist() == ["read_error"] and "stream ended" in bad["detail"].iloc[0]
    assert summary["pairs"]["unmatched"] == 1                           # no original row for that frame


def test_box_source_self(face_cfg):
    cfg = {**face_cfg, "faces": {**face_cfg["faces"], "box_source": "self"}}
    summary = run_preprocess(cfg, detector=ColorBlobDetector(), progress=False)
    faces = pd.read_parquet(faces_dir(cfg) / "faces.parquet")
    assert "no_reference_box" not in set(faces["status"])
    assert (faces.loc[faces["status"] == "ok", "box_source"] == "self").all()
    # only original 001 lacks a face (frames 4, 7, 10); its fakes are now detected on their own
    assert summary["status_counts"]["no_face"] == 3
    fakes = faces[(faces["role"] == "manipulated") & (faces["target_id"] == "001")]
    assert (fakes.loc[fakes["frame_index"].isin([4, 7, 10]), "status"] == "ok").all()


def test_visual_sheets(face_cfg):
    run_preprocess(face_cfg, detector=ColorBlobDetector(), progress=False)
    store = FaceCropStore(faces_dir(face_cfg))
    vis = Path(face_cfg["faces"]["visualization_dir"])
    a = crop_sheet(store, face_cfg["dataset"]["root"], vis / "crops.png", n=4)
    b = failure_sheet(store, face_cfg["dataset"]["root"], vis / "failed.png")
    assert a.stat().st_size > 10_000 and b is not None and b.stat().st_size > 5_000
    assert len(list(vis.iterdir())) == 2
