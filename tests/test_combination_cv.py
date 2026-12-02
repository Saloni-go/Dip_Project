"""Feature-combination study on synthetic branch tables with the real schema (no videos needed)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ffpp_dip.combination_cv import data
from ffpp_dip.combination_cv.evaluate import audit, fold_assignment, inner_folds, paired_auc, permute_labels
from ffpp_dip.combination_cv.models import column_auc
from ffpp_dip.combination_cv.pipeline import run

REPO = Path(__file__).resolve().parents[1]
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
FEATS = {
    "wavelet": ["wav_R_HH_energy", "wav_G_HH_kurtosis", "wav_B_LL_mean", "wav_R_LH_p1", "wav_G_LL_const"],
    "spatial": ["sp_Y_lpyr0_energy", "sp_Y_gradmag0_p1", "sp_Y_gauss2_var", "sp_Y_lapresp1_var"],
    "resampling": ["rs_native_min_log10_nfa", "rs_native_detected_eps1", "rs_native_N_v", "rs_native_tv_iterations",
                   "rs_native_status", "rs_control_min_log10_nfa"],
    "colour": ["col_chroma_Cr_hp_kurtosis", "col_chroma_Cb_raw_mean", "col_luma_Y_raw_mean", "col_luma_L_hp_energy"],
}
# two weak, complementary signals per method (only their combination is strong)
SIGNAL = {"Deepfakes": {"col_chroma_Cb_raw_mean": 1.0, "wav_B_LL_mean": 1.0},
          "Face2Face": {"sp_Y_lpyr0_energy": 1.0, "col_chroma_Cr_hp_kurtosis": 1.0},
          "FaceSwap": {"wav_R_HH_energy": 1.0, "col_luma_Y_raw_mean": 1.0},
          "NeuralTextures": {"rs_native_min_log10_nfa": -1.0, "sp_Y_gradmag0_p1": 1.0}}


def make_tables(root: Path, n_pairs=10, n_frames=6, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    pairs = [tuple(p) for p in json.loads((REPO / "configs/ffpp_splits/train.json").read_text())[:n_pairs]]
    names = [f for fs in FEATS.values() for f in fs]
    rows = []
    for a, b in pairs:
        for t, s in ((a, b), (b, a)):
            scene = {f: rng.normal(0, 2) for f in names}
            for fi in range(n_frames):
                base = {f: scene[f] + rng.normal() for f in names}
                rows.append({"role": "original", "method": None, "target_id": t, "source_id": None, "frame_index": fi, **base})
                for m in METHODS:
                    v = {f: base[f] + rng.normal(0, 0.2) for f in names}
                    if signal:
                        for f, d in SIGNAL[m].items():
                            v[f] += 2.0 * d
                    rows.append({"role": "manipulated", "method": m, "target_id": t, "source_id": s, "frame_index": fi, **v})
    df = pd.DataFrame(rows)
    df["compression"] = "c0"
    df["sample_id"] = [f"s{i:06d}" for i in range(len(df))]
    df["match_key"] = "c0/" + df["target_id"] + "/" + df["frame_index"].astype(str)
    df["split"] = "train"
    df["wav_G_LL_const"] = 3.0
    df["rs_native_N_v"] = 400.0
    df.loc[df.sample(frac=0.05, random_state=1).index, "rs_native_min_log10_nfa"] = np.nan
    ids = ["sample_id", "match_key", "target_id", "source_id", "role", "method", "compression", "frame_index", "split"]
    for fam, cols in FEATS.items():
        (root / fam).mkdir(parents=True, exist_ok=True)
        df[ids + cols].sample(frac=1.0, random_state=hash(fam) % 1000).to_parquet(root / fam / "features.parquet")


def cfg(tmp: Path, **kw) -> dict:
    c = {"inputs_dir": str(tmp / "in"), "evaluation_run": None, "out_dir": str(tmp / "out"), "run_name": "t",
         "splits_dir": str(REPO / "configs/ffpp_splits"), "compression": "c0",
         "families": ["wavelet", "spatial", "colour", "resampling"], "exclude_patterns": None,
         "methods": METHODS, "tasks": METHODS + ["any"], "n_splits": 5, "seeds": [0, 1], "inner_splits": 3,
         "lr": {"c_grid": [0.01, 1.0]}, "gbm": {"max_iter": 40, "learning_rate": 0.1, "max_leaf_nodes": 7,
                                                 "min_samples_leaf": 10, "l2_regularization": 1.0},
         "importance_repeats": 2, "null": {"fset": "all", "models": ["lr"], "n_permutations": 4}, "n_jobs": 1}
    c.update(kw)
    return c


def test_assembly_excludes_metadata_and_constants(tmp_path):
    make_tables(tmp_path / "in")
    df, cat, aud = data.assemble(tmp_path / "in")
    f = set(cat["feature"])
    for bad in ("rs_native_N_v", "rs_native_status", "rs_control_min_log10_nfa", "wav_G_LL_const",
                "rs_native_tv_iterations"):
        assert bad not in f
    assert "wav_G_LL_const" in aud["constant_dropped"]
    assert len(df) == 20 * 6 * 5 and df["sample_id"].is_unique
    df, g = data.attach_groups(df, data.load_split_pairs(REPO / "configs/ffpp_splits"))
    assert g["n_groups"] == 10 and g["all_groups_are_official_split_pairs"]


def test_grouping_prevents_identity_leak(tmp_path):
    make_tables(tmp_path / "in")
    df, _, _ = data.assemble(tmp_path / "in")
    df, _ = data.attach_groups(df, data.load_split_pairs(REPO / "configs/ffpp_splits"))
    fo = fold_assignment(df["group_id"], 5, 0)
    test = df["group_id"].map(fo).eq(0).to_numpy()
    a = audit(df, np.flatnonzero(~test), np.flatnonzero(test))
    assert a["identity_overlap"] == 0 and a["group_overlap"] == 0
    # grouping by target only WOULD leak: the face of b is in a_b while b's own videos are tested
    tgt = sorted(df["target_id"].unique())
    test_t = df["target_id"].isin(tgt[1::2]).to_numpy()
    assert audit(df, np.flatnonzero(~test_t), np.flatnonzero(test_t))["identity_overlap"] > 0


def test_permutation_is_within_group_and_video_level(tmp_path):
    make_tables(tmp_path / "in")
    df, _, _ = data.assemble(tmp_path / "in")
    df, _ = data.attach_groups(df, data.load_split_pairs(REPO / "configs/ffpp_splits"))
    rows = np.flatnonzero(data.task_mask(df, "FaceSwap", METHODS))
    y = permute_labels(df, rows, 3)
    d = df.iloc[rows].assign(yp=y[rows])
    assert d.groupby("video_id")["yp"].nunique().eq(1).all()                       # one label per video
    assert (d.groupby("group_id")["yp"].sum() == d.groupby("group_id")["label"].sum()).all()
    assert not np.array_equal(y[rows], df["label"].to_numpy()[rows])


def test_paired_auc_and_inner_folds():
    meta = pd.DataFrame({"match_key": ["k1", "k1", "k2", "k2"], "target_id": ["1", "1", "1", "1"],
                         "video_id": ["r", "f", "r", "f"], "role": ["original", "manipulated"] * 2})
    assert paired_auc(meta, np.arange(4), np.array([0.1, 0.9, 0.5, 0.2]), "frame") == 0.5
    assert paired_auc(meta, np.arange(4), np.array([0.1, 0.9, 0.5, 0.2]), "video") == 1.0
    g = np.repeat(np.array(list("abcdefgh")), 4)
    for tr, te in inner_folds(g, 3, 1):
        assert not set(g[tr]) & set(g[te])
    X = np.c_[np.r_[np.zeros(5), np.ones(5)], np.ones(10)]
    assert column_auc(X, np.r_[np.zeros(5), np.ones(5)].astype(int))[0] == 1.0


def test_end_to_end(tmp_path):
    make_tables(tmp_path / "in")
    rd = run(cfg(tmp_path))
    aud = pd.read_csv(rd / "leakage_audit.csv")
    assert (aud[["group_overlap", "video_overlap", "target_overlap", "identity_overlap"]] == 0).all().all()
    s = pd.read_csv(rd / "metrics_summary.csv")
    own = s[s["eval_set"] == np.where(s["task"] == "any", "any", "matched:" + s["task"])]
    for m in METHODS:
        single = own[(own["task"] == m) & (own["fset"] == "single_best")]["video_auc_mean"].iloc[0]
        combo = own[(own["task"] == m) & (own["fset"] == "all") & (own["model"] == "lr")]["video_auc_mean"].iloc[0]
        assert combo > single, m                                  # complementary weak signals add up
    assert {"paired_auc_mean", "paired_video_auc_mean"} <= set(s.columns)
    lofo = pd.read_csv(rd / "lofo.csv")
    r = lofo[(lofo["task"] == "NeuralTextures") & (lofo["family"] == "resampling") & (lofo["model"] == "lr")
             & (lofo["metric"] == "frame_auc")]
    assert r["drop_without_mean"].iloc[0] > 0
    null = pd.read_csv(rd / "null_summary.csv")
    assert (null["null_mean"].between(0.3, 0.7)).all()
    assert len(pd.read_csv(rd / "importance_groups.csv")) and len(pd.read_csv(rd / "coef_families.csv"))
    sb = pd.read_csv(rd / "single_best.csv")
    assert set(sb["task"]) == set(METHODS + ["any"])
    with pytest.raises(FileExistsError):
        run(cfg(tmp_path))
    from ffpp_dip.combination_cv.plots import run_plots
    run_plots(rd, tmp_path / "vis")
    assert len(list((tmp_path / "vis").glob("*.png"))) >= 8


def test_null_at_chance_without_signal(tmp_path):
    make_tables(tmp_path / "in", signal=False)
    rd = run(cfg(tmp_path, seeds=[0], null={"fset": "all", "models": ["lr"], "n_permutations": 0}))
    s = pd.read_csv(rd / "metrics_summary.csv")
    own = s[(s["eval_set"] == np.where(s["task"] == "any", "any", "matched:" + s["task"])) & (s["fset"] == "all")]
    assert own["frame_auc_mean"].between(0.3, 0.7).all()
