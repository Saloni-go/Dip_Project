"""Independent-findings counting: clusters of correlated features and the effective number of tests (Galwey)."""
import numpy as np
import pandas as pd

from ffpp_dip.evaluation.independence import analyze_one, cluster_labels, frame_differences, meff_galwey, spearman_abs, video_differences


def test_meff_uses_signed_correlation_and_is_capped_by_rank():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(10, 40))                          # 10 rows, 40 features: rank <= 9
    from ffpp_dip.evaluation.independence import spearman
    assert meff_galwey(spearman(pd.DataFrame(x))) <= 9 + 1e-9


def test_meff_limits():
    assert abs(meff_galwey(np.eye(7)) - 7.0) < 1e-9        # independent tests
    assert abs(meff_galwey(np.ones((5, 5))) - 1.0) < 1e-9  # one test repeated five times


def test_three_latent_signals_give_three_clusters():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(800, 3))
    cols = {}
    for k in range(3):                                      # 4 noisy copies of each latent signal
        for j in range(4):
            cols[f"f{k}_{j}"] = z[:, k] + 0.15 * rng.normal(size=800)
    cols["f2_3"] = np.exp(cols["f2_3"])                     # monotone transform: same Spearman cluster
    diffs = pd.DataFrame(cols)
    r = spearman_abs(diffs)
    lab = cluster_labels(r, 0.8)
    assert len(set(lab)) == 3
    assert all(len(set(lab[[i for i, c in enumerate(diffs) if c.startswith(f"f{k}")]])) == 1 for k in range(3))
    eff = pd.DataFrame({"feature": list(cols), "d_av_video": np.linspace(0.1, 1.2, 12)})
    fam = {c: ("wavelet" if c.startswith("f0") else "colour") for c in cols}
    res, cl = analyze_one(diffs, eff, fam)
    assert res["n_supported"] == 12 and res["clusters_rho80"] == 3 and 2.5 < res["meff"] < 5.0
    assert set(cl["representative"]) == {"f0_3", "f1_3", "f2_3"}   # largest |d_av| in each cluster
    assert res["clusters_rho50"] <= res["clusters_rho80"] <= res["clusters_rho90"]


def test_constant_and_missing_columns_do_not_break():
    diffs = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [5.0, 5, 5, 5], "c": [1.0, np.nan, 3, 4]})
    r = spearman_abs(diffs)
    assert r[0, 1] == 0 and r[0, 2] > 0.9 and np.allclose(np.diag(r), 1)


def test_frame_differences_match_on_match_key():
    wide = pd.DataFrame({"match_key": ["k1", "k2", "k1", "k2", "k1"],
                         "role": ["original", "original", "manipulated", "manipulated", "manipulated"],
                         "method": ["original", "original", "FaceSwap", "FaceSwap", "Deepfakes"],
                         "compression": ["c0"] * 5, "x": [1.0, 2.0, 4.0, 7.0, 10.0]})
    d = frame_differences(wide, ["x"], "FaceSwap", "c0")
    assert d.loc["k1", "x"] == 3.0 and d.loc["k2", "x"] == 5.0 and len(d) == 2
    fd = pd.DataFrame({"x": [1.0, 3.0, 10.0]}, index=["c0/000/1", "c0/000/7", "c0/001/1"])
    v = video_differences(fd)
    assert v.loc["c0/000", "x"] == 2.0 and v.loc["c0/001", "x"] == 10.0
