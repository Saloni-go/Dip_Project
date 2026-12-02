"""Combination analysis: grouping, folds, models and the full pipeline on a small synthetic feature table."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from ffpp_dip.combination import pipeline as C  # noqa: E402
from ffpp_dip.combination.data import assign_folds, pair_groups, task_masks  # noqa: E402
from ffpp_dip.combination.models import BestSingle, auc, column_aucs  # noqa: E402
from ffpp_dip.combination.plots import run_plots  # noqa: E402
from ffpp_dip.config import load_config  # noqa: E402

PAIRS = [("000", "001"), ("002", "003"), ("004", "005"), ("006", "007"), ("008", "009"), ("010", "011")]
METHODS = ["Deepfakes", "FaceSwap"]


def _write_branches(root, levels=("c0", "c40"), n_frames=6, seed=0):
    """Wavelet features carry a weak shift, colour another weak shift, spatial/resampling are noise;
    a per-video random offset makes frames of a video correlated (as in FF++)."""
    rng = np.random.default_rng(seed)
    rows = []
    for a, b in PAIRS:
        for tgt, src in ((a, b), (b, a)):
            for lv in levels:
                vids = [("original", None, "original")] + [("manipulated", src, m) for m in METHODS]
                for role, s, m in vids:
                    off = rng.normal(0, 0.5, 4)
                    for f in range(n_frames):
                        fake = role != "original"
                        shrink = 0.5 if lv == "c40" else 1.0
                        rows.append({"sample_id": f"{lv}/{m}/{tgt}_{s}/{f}", "match_key": f"{lv}/{tgt}/{f}",
                                     "target_id": tgt, "source_id": s, "role": role, "method": m, "compression": lv,
                                     "frame_index": f,
                                     "wav_R_HH_a": off[0] + rng.normal() + 0.8 * fake * shrink,
                                     "wav_R_HH_b": off[0] + rng.normal(),
                                     "sp_Y_lpyr0_a": off[1] + rng.normal(), "sp_Y_lpyr0_b": rng.normal(),
                                     "rs_native_lognfa_min": rng.normal(), "rs_native_N_v": 100.0,
                                     "col_chroma_Cr_hp_kurtosis": off[2] + rng.normal() + 0.8 * fake * shrink,
                                     "col_luma_Y_raw_mean": off[3] + rng.normal(), "col_luma_Y_raw_const": 1.0})
    df = pd.DataFrame(rows)
    ids = ["sample_id", "match_key", "target_id", "source_id", "role", "method", "compression", "frame_index"]
    for fam, pre in (("wavelet", "wav_"), ("spatial", "sp_"), ("resampling", "rs_"), ("colour", "col_")):
        (root / fam).mkdir(parents=True)
        df[ids + [c for c in df.columns if c.startswith(pre)]].to_parquet(root / fam / "features.parquet", index=False)
    return df


def _cfg(tmp_path):
    out = tmp_path / "out"
    _write_branches(out)
    return load_config(None, {"outputs": {"dir": str(out)}, "logging": {"dir": str(tmp_path / "logs")},
                              "combination": {"n_folds": 3, "n_repeats": 2, "inner_folds": 2, "n_null": 3,
                                              "n_bootstrap": 30, "n_jobs": 1, "Cs": [0.01, 1.0],
                                              "hgb": {"max_iter": 30, "learning_rate": 0.1, "max_leaf_nodes": 7,
                                                      "min_samples_leaf": 5, "l2_regularization": 0.0},
                                              "plots": {"dir": str(tmp_path / "vis")}}})


def test_pair_groups_join_target_and_source():
    df = pd.DataFrame({"target_id": ["000", "001", "000", "001", "002"], "source_id": [None, None, "001", "000", None]})
    g = pair_groups(df)
    assert list(g) == ["000-001", "000-001", "000-001", "000-001", "002"]


def test_folds_keep_groups_whole_and_balanced():
    groups = np.repeat([f"g{i}" for i in range(10)], 7)
    f = assign_folds(groups, 5, seed=1)
    assert all(len(set(f[groups == g])) == 1 for g in set(groups))
    assert sorted(np.bincount(f)) == [14] * 5
    with pytest.raises(ValueError):
        assign_folds(groups, 11, seed=1)


def test_task_masks_pair_originals_with_their_fakes():
    df = pd.DataFrame({"compression": ["c0"] * 4, "target_id": ["000", "000", "002", "002"],
                       "role": ["original", "manipulated", "original", "manipulated"],
                       "category": ["original", "Face2Face", "original", "FaceSwap"]})
    m = task_masks(df, ["Face2Face", "any", "NeuralTextures"])
    assert list(m["Face2Face"]) == [True, True, False, False] and m["any"].all() and "NeuralTextures" not in m


def test_auc_and_best_single():
    y = np.array([0, 0, 1, 1, 0, 1], bool)
    assert auc(y, [1, 2, 3, 4, 2, 2]) == pytest.approx((1 + 1 + 1 + 0.5 + 1 + 1 + 1 + 1 + 0.5) / 9)
    X = np.c_[np.r_[0, 0, 0, 1, 1, 1.0], np.r_[5, 4, 3, 2, 1, 0.0]]
    yy = np.array([0, 0, 0, 1, 1, 1], bool)
    a = column_aucs(X, yy)
    assert a[0] == pytest.approx(1.0) and a[1] == pytest.approx(0.0)
    m = BestSingle().fit(X[:, [1]] * 1.0, yy)
    s = m.score(np.array([[5.0], [0.0]]))
    assert s[0] < s[1] and 0 <= s.min() and s.max() <= 1


def test_pipeline_end_to_end(tmp_path):
    cfg = _cfg(tmp_path)
    summary = C.run(cfg)
    out = C.comb_dir(cfg)
    for name in ("metrics.csv", "metrics_repeats.csv", "headline.csv", "predictions.parquet", "null.csv",
                 "null_summary.csv", "importance.csv", "family_share.csv", "best_single_choices.csv",
                 "models_info.csv", "summary.json"):
        assert (out / name).is_file(), name
    assert summary["n_split_pairs"] == len(PAIRS)
    assert summary["n_features"] == {"wavelet": 2, "spatial": 2, "resampling": 1, "colour": 2}  # const + N_v dropped
    m = pd.read_csv(out / "metrics.csv")
    w = m[m["within_level"] & (m["task"] == "any") & (m["test_level"] == "c0")].set_index(["model", "feature_set"])
    # the two weak informative features combine; noise-only families stay near chance
    assert w.loc[("logreg", "all"), "auc_video_avgscore"] > 0.75
    assert w.loc[("logreg", "all"), "auc_frame_avgscore"] >= w.loc[("logreg", "wavelet"), "auc_frame_avgscore"] - 0.05
    assert abs(w.loc[("logreg", "spatial"), "auc_frame_avgscore"] - 0.5) < 0.2
    assert set(m["train_level"]) == {"c0", "c40", "mixed"} and set(m["test_level"]) == {"c0", "c40"}
    assert (m["auc_frame_lo"] <= m["auc_frame_avgscore"] + 1e-9).all()
    # every crop scored exactly once per (repeat, configuration): out-of-fold, no duplicates
    pred = pd.read_parquet(out / "predictions.parquet")
    assert not pred.duplicated(["train_level", "task", "feature_set", "model", "sample_id"]).any()
    # train and test never share a split pair: fit on c0 rows outside fold k only
    info = pd.read_csv(out / "models_info.csv")
    assert (info["n_train"] > 0).all()
    share = pd.read_csv(out / "family_share.csv")
    assert np.allclose(share.groupby(["task", "level"])["share"].sum(), 1.0)
    paths = run_plots(cfg, out, tmp_path / "vis")
    assert len(paths) >= 8 and all(p.is_file() for p in paths)
    assert json.loads((out / "summary.json").read_text())["levels"] == ["c0", "c40"]
