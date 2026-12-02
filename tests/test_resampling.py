"""Resampling branch unit tests (synthetic data; no dataset needed)."""
import numpy as np
import pytest
from scipy import stats

from ffpp_dip.config import DEFAULTS
from ffpp_dip.resampling.crossval import cross_validate_code, cross_validate_paper
from ffpp_dip.resampling.detector import ResamplingDetector, candidate_original_sizes, expected_distances
from ffpp_dip.resampling.features import summarize
from ffpp_dip.resampling.nfa import (binomial_tail, count_maxima_paper, excluded_integer_distances, nfa_paper)
from ffpp_dip.resampling.preprocess import luminance, rank_transform, tv_residual
from ffpp_dip.resampling.spectral import correlations_all_distances, patch_grid, spectrum

S = {k: v for k, v in DEFAULTS["resampling"].items() if k not in ("plots", "compare", "workers")}


def test_rank_transform_definition():
    img = np.arange(81, dtype=float).reshape(9, 9)
    r = rank_transform(img, 1, "strict")
    assert r[4, 4] == 4                       # 4 of 9 neighbours are smaller
    assert r[0, 0] == 0 and r[8, 8] == 0       # border frame left at 0
    assert rank_transform(img, 1, "half")[4, 4] == 4.5   # centre tie counts 0.5


def test_tv_residual_constant_and_sum():
    f = np.full((32, 32), 100.0)
    res, it = tv_residual(f)
    assert np.allclose(res, 0) and it >= 1
    rng = np.random.default_rng(0)
    g = rng.normal(100, 10, (40, 40))
    res, _ = tv_residual(g)
    assert abs(res.sum()) < 1e-6 * g.size     # div p sums to zero -> mean preserved
    assert res.std() > 0


def test_correlation_matches_eq15():
    rng = np.random.default_rng(1)
    spec = spectrum(rng.normal(size=(60, 60)))
    l1, l2, r1, r2 = patch_grid(60, 60, 0.10)
    rho = correlations_all_distances(spec, 0.10, distances=[0, 7])
    assert np.allclose(rho[0], 1.0)
    x = spec[0:l1, 0:l2].ravel()
    y = np.roll(spec, -7, axis=0)[0:l1, 0:l2].ravel()
    xc, yc = x - x.mean(), y - y.mean()
    ref = abs(np.sum(xc * np.conj(yc)) / (np.linalg.norm(xc) * np.linalg.norm(yc)))
    assert np.isclose(rho[1, 0], ref)


def test_binomial_tail_and_nfa_formula():
    assert np.isclose(binomial_tail(3, 10, 0.1), stats.binom.sf(2, 10, 0.1))
    assert np.isclose(binomial_tail(0, 10, 0.1), 1.0)
    rng = np.random.default_rng(2)
    rho = rng.random((100, 50))
    out = nfa_paper(rho, r=5)
    tested = np.flatnonzero(out["tested"])
    assert tested.min() == 6 and tested.max() == 100 - 5 - 1 and out["n_tests"] == 100 - 2 * 5 - 1
    d = tested[10]
    assert np.isclose(out["nfa"][d], out["n_tests"] * stats.binom.sf(out["counts"][d] - 1, 50, 1 / 11))


def test_maxima_count_on_planted_peak():
    rng = np.random.default_rng(3)
    rho = rng.random((80, 40)) * 0.5
    rho[30] = 0.9                               # every patch peaks at d = 30
    counts, tested = count_maxima_paper(rho, r=4)
    assert counts[30] == 40 and tested[30]
    assert nfa_paper(rho, r=4)["nfa"][30] < 1e-20


def test_jpeg_exclusion_sets():
    assert excluded_integer_distances(64).tolist() == [8, 16, 24, 32, 40, 48, 56]
    ex = excluded_integer_distances(100)        # 12.5 -> 12 and 13
    assert {12, 13, 25, 37, 38}.issubset(set(ex.tolist()))
    rng = np.random.default_rng(4)
    out = nfa_paper(rng.random((64, 30)), r=3, jpeg=True)
    assert not out["tested"][[8, 16, 24]].any() and out["suppressed"][[5, 11, 19]].all()
    grid = np.arange(1, 16) * 16
    assert np.array_equal(excluded_integer_distances(256, block=16), grid)
    out = nfa_paper(rng.random((256, 30)), r=3, jpeg=True, block=16)
    assert not out["tested"][grid].any()
    assert out["suppressed"][grid - 3].all() and out["suppressed"][grid + 3].all()


def test_cross_validation_eq23():
    n1 = np.array([1.0, 1e-9, 1.0, 1.0])
    n2 = np.array([1.0, 1.0, 1e-8, 1.0])
    assert cross_validate_paper(n1, n2, beta=0.3)[1] == pytest.approx(1e-8)   # partner within beta
    assert cross_validate_paper(n1, n2, beta=0.01)[1] == pytest.approx(1.0)   # no partner -> rejected
    assert cross_validate_code(n1, n1, 0.0)[1] == pytest.approx(1e-9)


def test_expected_and_candidate_sizes():
    assert set(expected_distances(512, 665, include_neighbours=False)) == {153, 512}   # paper Fig. 1/2
    assert 512 in candidate_original_sizes(153, 665)


def _resample(img, n):
    import cv2
    return cv2.resize(img, (n, n), interpolation=cv2.INTER_CUBIC)


def test_detects_upsampled_noise_at_expected_distance():
    rng = np.random.default_rng(5)
    orig = rng.normal(128, 30, (160, 160)).clip(0, 255)
    up = _resample(orig, 208)                   # 160 -> 208 bicubic (factor 1.3)
    det = ResamplingDetector({**S, "preprocess": "rank"})
    res = det.detect(up, "c0")
    feats = summarize(res, 1.0, -5.0, resize_from=160)
    assert feats["detected_eps"] == 1.0
    assert feats["d_star_is_expected"] == 1.0   # +-160 mod 208 = {48, 160} (+-1)


def test_no_detection_on_white_noise():
    rng = np.random.default_rng(6)
    img = rng.normal(128, 30, (208, 208)).clip(0, 255)
    res = ResamplingDetector({**S, "preprocess": "rank"}).detect(img, "c0")
    assert summarize(res, 1.0, -5.0)["lognfa_min"] > -5     # nothing at the reference threshold


def test_luminance():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[..., 0] = 100
    assert np.allclose(luminance(rgb), 29.9)


@pytest.mark.parametrize("shape", [(60, 60), (73, 61), (128, 96), (257, 199)])
def test_fft_correlations_match_naive(shape):
    from ffpp_dip.resampling.spectral import correlations_all_distances_naive
    rng = np.random.default_rng(sum(shape))
    spec = spectrum(rng.normal(size=shape))
    a = correlations_all_distances(spec, 0.10)
    b = correlations_all_distances_naive(spec, 0.10)
    assert a.shape == b.shape and np.allclose(a, b, rtol=1e-9, atol=1e-10)
    d = [0, 5, shape[0] - 1, shape[0] + 3]
    assert np.allclose(correlations_all_distances(spec, 0.10, d), correlations_all_distances_naive(spec, 0.10, np.array(d) % shape[0]))
