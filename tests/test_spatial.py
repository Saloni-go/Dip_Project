"""Spatial branch unit tests (synthetic arrays; no dataset needed)."""
import numpy as np
import pandas as pd
import pytest

from ffpp_dip.config import DEFAULTS
from ffpp_dip.spatial.branch import SpatialBranch
from ffpp_dip.spatial.features import (SpatialSpec, catalog, crop_maps, edge_statistics, feature_name, map_statistics,
                                       parse_feature, spatial_features, trim)
from ffpp_dip.spatial.gradients import laplacian_response, orientation_statistics, sobel_xy
from ffpp_dip.spatial.pyramid import gaussian_pyramid, laplacian_pyramid, max_levels, reconstruct, to_channel

SETTINGS = {k: v for k, v in DEFAULTS["spatial"].items() if k not in ("plots", "compare")}


def _crops(n=3, size=224, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, size, size, 3), dtype=np.uint8)


def test_pyramid_sizes_and_exact_reconstruction():
    img = to_channel(_crops(1)[0], "Y")
    gp = gaussian_pyramid(img, 5)
    lp = laplacian_pyramid(gp)
    assert [g.shape[0] for g in gp] == [224, 112, 56, 28, 14, 7]
    assert [lk.shape[0] for lk in lp] == [224, 112, 56, 28, 14]
    assert np.allclose(reconstruct(lp, gp[-1]), img, atol=1e-3)
    assert max_levels(224, 224) == 5
    with pytest.raises(ValueError):
        gaussian_pyramid(img, 6)


def test_luma_definition():
    crop = np.zeros((4, 4, 3), np.uint8)
    crop[..., 0], crop[..., 1], crop[..., 2] = 100, 50, 200
    assert np.allclose(to_channel(crop, "Y"), 0.299 * 100 + 0.587 * 50 + 0.114 * 200)
    assert np.allclose(to_channel(crop, "G"), 50)


def test_constant_image_has_no_detail():
    img = np.full((224, 224), 128, np.float32)
    lp = laplacian_pyramid(gaussian_pyramid(img, 5))
    assert all(np.abs(lk).max() < 1e-3 for lk in lp)
    gx, gy = sobel_xy(img)
    assert np.abs(gx).max() == 0 and np.abs(gy).max() == 0 and np.abs(laplacian_response(img)).max() == 0


def test_sobel_and_orientation_on_ramp():
    x = np.tile(np.arange(64, dtype=np.float64), (64, 1))  # intensity increases along x
    gx, gy = sobel_xy(x)
    assert np.allclose(gx[2:-2, 2:-2], 8.0) and np.allclose(gy[2:-2, 2:-2], 0.0)  # Sobel 3x3 gain 8
    o = orientation_statistics(gx[None, 2:-2, 2:-2], gy[None, 2:-2, 2:-2], bins=8, min_magnitude=1.0)
    assert np.isclose(o["ori_h0"][0], 1.0) and np.isclose(o["ori_coherence"][0], 1.0)
    assert np.isclose(o["ori_axis_frac"][0], 1.0) and np.isclose(o["ori_entropy"][0], 0.0)


def test_map_statistics_definitions():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 3, (2, 20, 20))
    st, hist, sumsq = map_statistics(x, np.linspace(-32, 32, 65), (1, 5, 25, 50, 75, 95, 99))
    f = x[1].ravel()
    assert np.isclose(st["energy"][1], (f ** 2).mean()) and np.isclose(st["var"][1], f.var())
    assert np.isclose(st["abs_mean"][1], np.abs(f).mean()) and np.isclose(sumsq[1], (f ** 2).sum())
    assert hist.shape == (2, 64) and (hist.sum(1) == 400).all()
    e = edge_statistics(np.abs(x), (2.0,))
    assert np.isclose(e["edge_density_t2"][0], (np.abs(x[0]) > 2).mean())
    assert trim(x, 2).shape == (2, 16, 16) and trim(np.zeros((1, 5, 5)), 2).shape == (1, 5, 5)


def test_spatial_features_columns():
    spec = SpatialSpec.from_settings(SETTINGS)
    feats, hists, kept = spatial_features(_crops(2), spec, keep_maps=True)
    assert len(feats) == 2
    assert feature_name("Y", "lpyr", 0, "energy") in feats.columns
    assert feature_name("Y", "gradmag", 4, "edge_density_t32") in feats.columns
    assert feature_name("Y", "gauss", 5, "mean") in feats.columns
    shares = feats[[feature_name("Y", "lpyr", k, "energy_share") for k in range(5)]].sum(axis=1)
    assert np.allclose(shares, 1.0)
    assert hists["hist_lpyr"].shape == (2, 1, 5, 64) and hists["hist_gauss"].shape == (2, 1, 6, 64)
    assert kept[("lpyr", 0)].shape == (2, 224, 224)
    cat = catalog(feats.columns)
    assert len(cat) == feats.shape[1] and parse_feature("sp_Y_gradmag3_ori_h2")["level"] == 3


def test_branch_shard_and_pair_maps():
    crops = _crops(4)
    rows = pd.DataFrame({"role": ["original", "manipulated", "original", "manipulated"],
                         "method": ["original", "FaceSwap", "original", "FaceSwap"],
                         "match_key": ["c0/000/000001", "c0/000/000001", "c0/000/000002", "c0/000/000002"]})
    res = SpatialBranch().process_shard(crops, rows, {**SETTINGS, "chunk_size": 3})
    spec = SpatialSpec.from_settings(SETTINGS)
    single, _, _ = spatial_features(crops[1:2], spec)
    assert len(res.features) == 4
    col = feature_name("Y", "lpyr", 1, "energy")
    assert np.isclose(res.features.loc[1, col], single.loc[0, col])
    assert float(res.accumulators["pairdiff_n__FaceSwap"]) == 2.0
    assert res.accumulators["lpyrpairdiff_sum__FaceSwap__0"].shape == (224, 224)
    assert res.arrays["hist_gradmag"].shape == (4, 1, 5, 64)
