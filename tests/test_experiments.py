"""Experiments framework unit tests (synthetic tables; no dataset needed)."""
import numpy as np
import pandas as pd
import pytest

from ffpp_dip.evaluation.integrate import add_identity
from ffpp_dip.experiments.availability import availability, missing, summary
from ffpp_dip.experiments.compression import ccc, feature_shift, matched_levels, stability_classes, xc_keys
from ffpp_dip.experiments.cross_method import commonality, method_similarity, pairwise_methods
from ffpp_dip.synthetic import make_synthetic_ffpp

XCFG = {"n_permutations": 1000, "exact_max": 16, "seed": 0, "ccc_stable": 0.9, "retained_min": 0.5, "shift_large": 0.5}


def test_availability_reads_aliases(workdir):
    spec = {"c0": {"original": {"000": {}, "001": {}}, "FaceSwap": {"000_001": {}}},
            "c23": {"original": {"000": {}}, "FaceSwap": {"000_001": {}}}}
    make_synthetic_ffpp(workdir / "ff", spec=spec, extra_files={}, n_frames=3)
    av = availability(workdir / "ff", ["FaceSwap"])
    assert set(av["stem"]) == {"000", "001", "000_001"}
    assert av.set_index("stem").loc["000", "path_c0"].startswith("original_sequences/youtube/raw/")
    s = summary(av).set_index("category")
    assert s.loc["original", "c0"] == 2 and s.loc["original", "c23"] == 1
    m = missing(av, "c0")
    assert "001" in m[m["level"] == "c23"]["stems"].iloc[0] and "sbatch" in m.iloc[0]["manual_command (not executed)"]


def _effects():
    rows = []
    for f, sup in (("wav_a", [1, 1, 1, 1]), ("wav_b", [1, 0, 0, 0]), ("wav_c", [0, 0, 0, 0])):
        for m, s in zip(["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"], sup):
            rows.append({"family": "wavelet", "feature": f, "compression": "c0", "method": m, "supported": bool(s),
                         "mean_diff_video": 1.0, "d_av_video": 1.0 if s else 0.1})
    return pd.DataFrame(rows)


def test_commonality_classes():
    c = commonality(_effects()).set_index("feature")["pattern"]
    assert c.to_dict() == {"wav_a": "common_all", "wav_b": "specific", "wav_c": "none"}
    sim = method_similarity(_effects())
    assert len(sim) == 6 and {"spearman_d_av", "sign_agreement"} <= set(sim.columns)


def _wide(levels=("c0", "c23"), shift=0.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(6):
        base = rng.normal(0, 2)
        for j in range(4):
            x = base + rng.normal(0, 0.2)
            for lvl in levels:
                y = x + (shift if lvl != "c0" else 0) + rng.normal(0, noise)
                for role, m, src, add in (("original", "original", None, 0.0), ("manipulated", "FaceSwap", "999", 1.0),
                                          ("manipulated", "Deepfakes", "999", 0.0)):
                    rows.append(dict(sample_id=f"{lvl}/{m}/{t}/{j}", match_key=f"{lvl}/{t:03d}/{j:06d}",
                                     target_id=f"{t:03d}", source_id=src, role=role, method=m, compression=lvl,
                                     frame_index=j, split="test", wav_x=y + add))
    return add_identity(pd.DataFrame(rows), None)


def test_xc_matching_and_shift():
    w = _wide(shift=2.0)
    assert xc_keys(w).iloc[0] == "original/000/0"
    m = matched_levels(w, ["wav_x"], "c0", "c23")
    assert len(m) == 6 * 4 * 3
    sh = feature_shift(w, ["wav_x"], "wavelet", "c0", ["c0", "c23"], XCFG)
    r = sh[sh["category"] == "original"].iloc[0]
    assert r["mean_shift_video"] == pytest.approx(2.0, abs=0.1) and r["spearman"] > 0.9


def test_ccc():
    x = np.arange(20.0)
    assert ccc(x, x) == pytest.approx(1.0)
    assert ccc(x, x + 10) < 0.5                       # perfectly correlated but shifted -> low concordance


def test_pairwise_methods():
    w = _wide(levels=("c0",))
    pw = pairwise_methods(w, ["wav_x"], "wavelet", "c0", XCFG)
    r = pw.iloc[0]
    assert {r["method_a"], r["method_b"]} == {"Deepfakes", "FaceSwap"}
    assert abs(r["mean_diff_a_minus_b"]) == pytest.approx(1.0, abs=0.1) and r["p_signflip"] < 0.05


def test_stability_classes():
    ret = pd.DataFrame({"family": ["wavelet"] * 3, "feature": ["a", "b", "c"], "method": ["FaceSwap"] * 3,
                        "level": ["c23"] * 3, "d_av_ref": [1.0, 1.0, 0.1], "d_av_level": [0.9, 0.1, 1.0],
                        "retention": [0.9, 0.1, 10.0], "supported_ref": [True, True, False],
                        "supported_level": [True, False, True], "sign_ref": [1, 1, 1], "sign_level": [1, 1, 1]})
    shift = pd.DataFrame({"family": ["wavelet"] * 3, "feature": ["a", "b", "c"], "category": ["original"] * 3,
                          "level": ["c23"] * 3, "ccc": [0.95, 0.5, 0.95], "shift_std": [0.1, 1.0, 0.1]})
    cls = stability_classes(ret, shift, XCFG).set_index("feature")
    assert cls["stability_class"].to_dict() == {"a": "stable_retained", "b": "signal_lost", "c": "emerges"}
    assert cls.loc["b", "compression_sensitive"]
