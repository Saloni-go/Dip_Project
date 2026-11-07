"""Wavelet branch unit tests (synthetic arrays; no dataset needed)."""
import numpy as np
import pandas as pd
import pytest

from ffpp_dip.stats.effects import bh_fdr, compare_feature, compare_table
from ffpp_dip.stats.paired import paired_table
from ffpp_dip.wavelet.branch import WaveletBranch
from ffpp_dip.wavelet.features import HistSpec, band_features, feature_catalog, feature_name, histograms
from ffpp_dip.wavelet.transform import BANDS, dwt_batch, dwt_rgb, stack_12_channels

SETTINGS = {"wavelet": "haar", "level": 1, "mode": "periodization", "scale": "uint8", "hist_bins": 64,
            "detail_hist_range": 64.0, "near_zero_threshold": 1.0, "percentiles": [1, 5, 25, 50, 75, 95, 99],
            "chunk_size": 3, "accumulate_maps": True}


def _crops(n=4, size=224, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, size, size, 3), dtype=np.uint8)


def test_shapes_and_parseval():
    crops = _crops(2)
    coef = dwt_batch(crops)
    assert coef.shape == (2, 3, 4, 112, 112)
    x = crops.astype(np.float64)
    for c in range(3):
        assert np.isclose((coef[0, c] ** 2).sum(), (x[0, ..., c] ** 2).sum())
    assert stack_12_channels(coef[0]).shape == (12, 112, 112)


def test_band_orientation():
    img = np.zeros((224, 224, 3), np.uint8)
    img[::2] = 255                              # horizontal stripes: intensity changes along y
    e = (dwt_rgb(img) ** 2).sum(axis=(-1, -2))[0]
    assert e[BANDS.index("LH")] > 0 and e[BANDS.index("HL")] == 0 and e[BANDS.index("HH")] == 0
    e = (dwt_rgb(np.ascontiguousarray(img.transpose(1, 0, 2))) ** 2).sum(axis=(-1, -2))[0]
    assert e[BANDS.index("HL")] > 0 and e[BANDS.index("LH")] == 0


def test_ll_is_scaled_block_mean():
    crop = _crops(1)[0]
    coef = dwt_rgb(crop)
    block = crop[:2, :2, 0].astype(np.float64)
    assert np.isclose(coef[0, 0, 0, 0], block.sum() / 2)


def test_features_definitions():
    crops = _crops(3)
    coef = dwt_batch(crops)
    feats, hists = band_features(coef, HistSpec(bins=64), near_zero_threshold=1.0)
    x = coef[1, 2, 3].ravel()                   # crop 1, B, HH
    assert np.isclose(feats.loc[1, feature_name("B", "HH", "energy")], (x ** 2).mean())
    assert np.isclose(feats.loc[1, feature_name("B", "HH", "var")], x.var())
    assert np.isclose(feats.loc[1, feature_name("B", "HH", "abs_mean")], np.abs(x).mean())
    rel = [feats.loc[0, feature_name("R", b, "energy_rel")] for b in BANDS]
    assert np.isclose(sum(rel), 1.0)
    det = [feats.loc[0, feature_name("R", b, "energy_rel_detail")] for b in ("LH", "HL", "HH")]
    assert np.isclose(sum(det), 1.0)
    assert hists.shape == (3, 3, 4, 64) and (hists.sum(-1) == 112 * 112).all()
    assert set(feats.columns) == set(feature_catalog()["feature"])
    assert feature_name("R", "LL", "near_zero_frac") not in feats.columns


def test_histogram_overflow_bins():
    edges = np.linspace(-1, 1, 5)
    h = histograms(np.array([[-5.0, -0.9, 0.0, 0.9, 5.0]]), edges)
    assert h.tolist() == [[2, 0, 1, 2]]


def test_branch_shard_and_pair_maps():
    crops = _crops(4)
    rows = pd.DataFrame({"role": ["original", "manipulated", "original", "manipulated"],
                         "method": ["original", "Deepfakes", "original", "Deepfakes"],
                         "match_key": ["c0/000/000001", "c0/000/000001", "c0/000/000002", "c0/000/000002"]})
    res = WaveletBranch().process_shard(crops, rows, SETTINGS)
    assert len(res.features) == 4 and res.arrays["hist"].shape == (4, 3, 4, 64)
    single, _ = band_features(dwt_batch(crops[1:2]), HistSpec(bins=64))
    assert np.isclose(res.features.loc[1, "wav_G_LH_energy"], single.loc[0, "wav_G_LH_energy"])
    assert float(res.accumulators["pairdiff_n__Deepfakes"]) == 2.0
    assert res.accumulators["absmap_sum__original"].shape == (3, 4, 112, 112)


def test_paired_comparison():
    rng = np.random.default_rng(1)
    real = rng.normal(0, 1, 50)
    fake = real + 0.5 + rng.normal(0, 0.1, 50)
    res = compare_feature(real, fake)
    assert res["d_z"] > 3 and res["p_wilcoxon"] < 1e-6 and res["cliffs_delta"] > 0
    feats = pd.DataFrame({
        "match_key": [f"k{i}" for i in range(50)] * 2, "role": ["original"] * 50 + ["manipulated"] * 50,
        "method": ["original"] * 50 + ["FaceSwap"] * 50, "target_id": ["000"] * 100,
        "source_id": [None] * 50 + ["001"] * 50, "compression": ["c0"] * 100, "frame_index": list(range(50)) * 2,
        "wav_R_HH_energy": np.concatenate([real, fake])})
    p = paired_table(feats, ["wav_R_HH_energy"], "frame")
    assert len(p) == 50 and np.allclose(p["wav_R_HH_energy__fake"] - p["wav_R_HH_energy__real"], fake - real)
    table = compare_table(p, ["wav_R_HH_energy"])
    assert table.loc[0, "method"] == "FaceSwap" and table.loc[0, "significant"]
    v = paired_table(feats, ["wav_R_HH_energy"], "video")
    assert len(v) == 1 and v.loc[0, "n_frames"] == 50


def test_bh_fdr():
    q = bh_fdr([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(q[:3], [0.03, 0.04, 0.04]) and np.isnan(q[3])
