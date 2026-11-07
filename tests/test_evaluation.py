"""Evaluation framework unit tests (synthetic tables; no dataset needed)."""
import numpy as np
import pandas as pd
import pytest

from ffpp_dip.evaluation.descriptive import summarize
from ffpp_dip.evaluation.inference import compare_one, icc_oneway, min_achievable_p, overlap_coefficient, sign_flip_pvalue
from ffpp_dip.evaluation.integrate import add_identity, feature_columns, paired_frames
from ffpp_dip.evaluation.interpret import label_rows
from ffpp_dip.evaluation.multiple import adjust, by_fdr, holm

CFG = {"n_permutations": 2000, "exact_max": 16, "n_bootstrap": 500, "ci_level": 0.95, "ovl_bins": 30,
       "mixed_model": False}


def _wide(n_videos=8, frames=6, shift=1.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_videos):
        base = rng.normal(0, 3)                     # strong video effect -> clustered data
        for j in range(frames):
            x = base + rng.normal(0, 0.3)
            key = f"c0/{v:03d}/{j:06d}"
            rows.append(dict(sample_id=f"c0/original/{v:03d}/{j}", match_key=key, target_id=f"{v:03d}", source_id=None,
                             role="original", method="original", compression="c0", frame_index=j, split="test",
                             wav_R_HH_energy=x, rs_native_status="ok"))
            rows.append(dict(sample_id=f"c0/FaceSwap/{v:03d}/{j}", match_key=key, target_id=f"{v:03d}", source_id="999",
                             role="manipulated", method="FaceSwap", compression="c0", frame_index=j, split="test",
                             wav_R_HH_energy=x + shift + rng.normal(0, 0.3), rs_native_status="ok"))
    return add_identity(pd.DataFrame(rows), None)


def test_identity_and_pairing():
    w = _wide()
    assert w.loc[w["role"] == "manipulated", "video_id"].iloc[0] == "c0/FaceSwap/000_999"
    assert w.loc[w["role"] == "original", "video_id"].iloc[0] == "c0/original/000"
    assert feature_columns(w, "wavelet") == ["wav_R_HH_energy"]
    p = paired_frames(w, ["wav_R_HH_energy"], "FaceSwap", "c0")
    assert len(p) == 48 and p["pair_video"].nunique() == 8


def test_sign_flip_exact():
    rng = np.random.default_rng(0)
    p, exact = sign_flip_pvalue(np.ones(8), 100, 16, rng)
    assert exact and np.isclose(p, 2 / 256) and np.isclose(min_achievable_p(8), 2 / 256)
    p, _ = sign_flip_pvalue(np.array([1.0, -1.0, 1.0, -1.0]), 100, 16, rng)
    assert p == 1.0


def test_compare_one_respects_clustering():
    w = _wide(shift=1.0)
    p = paired_frames(w, ["wav_R_HH_energy"], "FaceSwap", "c0")
    res = compare_one(p["wav_R_HH_energy__real"].to_numpy(), p["wav_R_HH_energy__fake"].to_numpy(),
                      p["pair_video"].to_numpy(), CFG, np.random.default_rng(1), {})
    assert res["n_videos"] == 8 and res["n_frames"] == 48
    assert res["mean_diff_video"] == pytest.approx(1.0, abs=0.3)
    assert res["p_signflip_video"] == pytest.approx(2 / 256)        # all 8 video differences positive
    assert res["mean_diff_video_ci_low"] > 0
    assert res["paired_auc_frame"] > 0.95


def test_null_effect_not_supported():
    w = _wide(shift=0.0, seed=3)
    p = paired_frames(w, ["wav_R_HH_energy"], "FaceSwap", "c0")
    res = compare_one(p["wav_R_HH_energy__real"].to_numpy(), p["wav_R_HH_energy__fake"].to_numpy(),
                      p["pair_video"].to_numpy(), CFG, np.random.default_rng(2), {})
    assert res["p_signflip_video"] > 0.01


def test_icc_and_overlap():
    g = np.repeat(np.arange(10), 20)
    v = np.repeat(np.arange(10.0), 20) + np.random.default_rng(4).normal(0, 0.01, 200)
    icc, m = icc_oneway(v, g)
    assert icc > 0.99 and m == 20
    a = np.random.default_rng(5).normal(0, 1, 2000)
    assert overlap_coefficient(a, a) == pytest.approx(1.0)
    assert overlap_coefficient(a, a + 100) < 0.01


def test_multiple_testing():
    p = np.array([0.01, 0.02, 0.03, 0.04])
    assert np.allclose(holm(p), [0.04, 0.06, 0.06, 0.06])
    assert (by_fdr(p) >= p).all()
    df = pd.DataFrame({"family": ["a"] * 4, "method": ["m"] * 4, "compression": ["c0"] * 4, "p": p})
    out = adjust(df, "p", ("bh", "holm"))
    assert {"q_bh_primary", "q_bh_global", "q_holm_primary"} <= set(out.columns)


def test_labels():
    eff = pd.DataFrame({"d_av_video": [1.2, 0.1], "mean_diff_video": [2.0, 0.1], "mean_diff_video_ci_low": [1.0, -0.5],
                        "mean_diff_video_ci_high": [3.0, 0.6], "q_bh_primary": [0.01, 0.6], "n_videos": [10, 10],
                        "ovl_frame": [0.3, 0.95], "paired_auc_frame": [0.95, 0.52]})
    lab = label_rows(eff, {"alpha": 0.05, "magnitude_thresholds": [0.2, 0.5, 0.8], "min_videos": 5, "ovl_high": 0.8})
    assert lab["evidence_class"].tolist() == ["strong", "negligible"]
    assert lab["overlap"].tolist() == ["partial", "substantial"]


def test_summarize():
    s = summarize(np.array([1.0, 2.0, 3.0, 4.0, np.nan]))
    assert s["n"] == 4 and s["mean"] == 2.5 and s["median"] == 2.5 and s["iqr"] == pytest.approx(1.5)
