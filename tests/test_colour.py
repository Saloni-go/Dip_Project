"""Colour branch unit tests (synthetic arrays; no dataset needed)."""
import numpy as np
import pandas as pd
import pytest

from ffpp_dip.colour.branch import ColourBranch
from ffpp_dip.colour.features import ColourSpec, colour_features, feature_name
from ffpp_dip.colour.filters import KERNEL, circular_hue_residual, highpass, trim
from ffpp_dip.colour.spaces import CHANNELS, check_conventions, extract_channels
from ffpp_dip.config import DEFAULTS
from ffpp_dip.stats.histograms import distances

S = {k: v for k, v in DEFAULTS["colour"].items() if k not in ("plots", "compare")}


@pytest.mark.parametrize("precision", ["uint8", "float"])
def test_opencv_conventions(precision):
    checks = check_conventions(precision)
    assert all(checks.values()), checks


def test_float_and_uint8_agree():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    a = extract_channels(img, ["Y", "Cr", "Cb", "L", "a", "b", "S", "V"], "uint8")
    b = extract_channels(img, ["Y", "Cr", "Cb", "L", "a", "b", "S", "V"], "float")
    for k in a:
        assert np.abs(a[k] - b[k]).max() <= 1.5, k


def test_highpass_definition():
    rng = np.random.default_rng(1)
    x = rng.normal(100, 20, (20, 20))
    r = highpass(x)
    i, j = 7, 11
    assert np.isclose(r[i, j], 4 * x[i, j] - x[i - 1, j] - x[i + 1, j] - x[i, j - 1] - x[i, j + 1])
    assert np.allclose(highpass(np.full((10, 10), 77.0)), 0)
    assert KERNEL.sum() == 0


def test_circular_hue_residual_wraps():
    h = np.full((5, 5), 1.0)
    h[2, 2] = 179.0                                   # 179 and 1 are 2 hue units apart
    assert abs(circular_hue_residual(h)[2, 2] - 4 * (-2.0)) < 1e-9
    assert abs(highpass(h)[2, 2] - 4 * 178.0) < 1e-9  # linear filter (paper) sees a huge jump


def test_features_groups_and_values():
    rng = np.random.default_rng(2)
    crops = rng.integers(0, 256, (3, 40, 40, 3), dtype=np.uint8)
    spec = ColourSpec.from_settings({**S, "hue_mode": "circular"})
    feats, hists, kept = colour_features(crops, spec, keep_maps=("Y",))
    assert feature_name("Cb", "hp", "energy") == "col_chroma_Cb_hp_energy"
    assert feature_name("Y", "raw", "mean") == "col_luma_Y_raw_mean"
    y = extract_channels(crops[1], ["Y"])["Y"]
    assert np.isclose(feats.loc[1, "col_luma_Y_raw_mean"], trim(y, 2).mean())
    r = trim(highpass(y), 2)
    assert np.isclose(feats.loc[1, "col_luma_Y_hp_energy"], (r ** 2).mean())
    assert "col_chroma_H_hpc_energy" in feats.columns and "col_chroma_H_raw_circ_R" in feats.columns
    assert "col_cross_corr_Cb_Cr" in feats.columns
    assert hists["hist_Cr_raw"].shape == (3, 64) and kept["Y"].shape == (3, 40, 40)
    assert {CHANNELS[c].group for c in S["luminance_channels"]} == {"luma"}
    assert {CHANNELS[c].group for c in S["chrominance_channels"]} == {"chroma"}


def test_histogram_distances():
    p = np.array([10, 0, 0, 0])
    q = np.array([0, 0, 0, 10])
    d = distances(p, p)
    assert all(abs(v) < 1e-9 for k, v in d.items())
    d = distances(p, q, bin_width=2.0)
    assert np.isclose(d["intersection"], 1.0) and np.isclose(d["hellinger"], 1.0)
    assert np.isclose(d["emd"], 6.0) and np.isclose(d["js"], np.log(2))


def test_branch_shard():
    rng = np.random.default_rng(3)
    crops = rng.integers(0, 256, (4, 40, 40, 3), dtype=np.uint8)
    rows = pd.DataFrame({"role": ["original", "manipulated", "original", "manipulated"],
                         "method": ["original", "Face2Face", "original", "Face2Face"],
                         "match_key": ["c0/000/000001", "c0/000/000001", "c0/000/000002", "c0/000/000002"]})
    res = ColourBranch().process_shard(crops, rows, {**S, "chunk_size": 3})
    assert len(res.features) == 4 and res.arrays["hist_Y_hp"].shape == (4, 64)
    assert float(res.accumulators["pairdiff_n__Face2Face"]) == 2.0
    assert res.accumulators["hppairdiff_sum__Face2Face__Cb"].shape == (40, 40)
