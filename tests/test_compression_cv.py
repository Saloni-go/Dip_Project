"""Compression analysis with the combination_cv framework, on synthetic branch tables at c0 / c23 / c40."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ffpp_dip.combination_cv.data import attach_groups, load_split_pairs
from ffpp_dip.compression_cv import retention as ret
from ffpp_dip.compression_cv.data import assemble_levels, branch_paths
from ffpp_dip.compression_cv.evaluate import cluster_bootstrap
from ffpp_dip.compression_cv.pipeline import run

REPO = Path(__file__).resolve().parents[1]
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
LEVELS = ["c0", "c23", "c40"]
FEATS = {
    "wavelet": ["wav_R_HH_energy", "wav_G_HH_kurtosis", "wav_B_LL_mean", "wav_G_LL_const"],
    "spatial": ["sp_Y_lpyr0_energy", "sp_Y_gradmag0_p1", "sp_Y_gauss2_var"],
    "resampling": ["rs_native_min_log10_nfa", "rs_native_N_v", "rs_native_status", "rs_control_min_log10_nfa"],
    "colour": ["col_chroma_Cr_hp_kurtosis", "col_chroma_Cb_raw_mean", "col_luma_Y_raw_mean"],
}
# per method: a colour trace (fragile: gone at c40) and a spatial trace (robust: kept at every level)
COLOUR = {"Deepfakes": "col_chroma_Cb_raw_mean", "Face2Face": "col_chroma_Cr_hp_kurtosis",
          "FaceSwap": "col_luma_Y_raw_mean", "NeuralTextures": "col_chroma_Cb_raw_mean"}
SPATIAL = {"Deepfakes": "sp_Y_lpyr0_energy", "Face2Face": "sp_Y_gradmag0_p1", "FaceSwap": "sp_Y_gauss2_var",
           "NeuralTextures": "sp_Y_lpyr0_energy"}
COLOUR_GAIN = {"c0": 2.5, "c23": 1.2, "c40": 0.0}
SPATIAL_GAIN = {"c0": 2.5, "c23": 2.5, "c40": 2.5}


def make_tables(root: Path, n_pairs=10, n_frames=4, seed=0, signal=True, drop_one=False, grid16=False):
    rng = np.random.default_rng(seed)
    pairs = [tuple(p) for p in json.loads((REPO / "configs/ffpp_splits/train.json").read_text())[:n_pairs]]
    names = [f for fs in FEATS.values() for f in fs]
    rows = []
    for a, b in pairs:
        for t, s in ((a, b), (b, a)):
            scene = {f: rng.normal(0, 2) for f in names}
            for fi in range(n_frames):
                base = {f: scene[f] + rng.normal() for f in names}
                vids = [("original", None, None, base)]
                for m in METHODS:
                    v = {f: base[f] + rng.normal(0, 0.2) for f in names}
                    vids.append(("manipulated", m, s, v))
                for lv in LEVELS:
                    codec = rng.normal(0, 0.1, len(names))
                    for role, m, src, v in vids:
                        x = {f: v[f] + codec[k] for k, f in enumerate(names)}
                        if signal and m:
                            x[COLOUR[m]] += COLOUR_GAIN[lv]
                            x[SPATIAL[m]] += SPATIAL_GAIN[lv]
                        if lv == "c40":                     # codec changes the form: offset + scale on wavelet
                            x["wav_R_HH_energy"] = 0.3 * x["wav_R_HH_energy"] + 5
                        rows.append({"role": role, "method": m, "target_id": t, "source_id": src, "frame_index": fi,
                                     "compression": lv, **x})
    df = pd.DataFrame(rows)
    df["sample_id"] = [f"s{i:06d}" for i in range(len(df))]
    df["match_key"] = df["compression"] + "/" + df["target_id"] + "/" + df["frame_index"].astype(str)
    df["split"] = "train"
    df["wav_G_LL_const"] = 3.0
    df["rs_native_N_v"] = 400.0
    if drop_one:
        df = df.drop(index=df[(df["compression"] == "c40") & (df["role"] == "original")].index[:1])
    ids = ["sample_id", "match_key", "target_id", "source_id", "role", "method", "compression", "frame_index", "split"]
    for fam, cols in FEATS.items():
        d = root / (f"{fam}_grid16" if grid16 and fam == "resampling" else fam)
        d.mkdir(parents=True, exist_ok=True)
        df[ids + cols].sample(frac=1.0, random_state=7).to_parquet(d / "features.parquet")
    return df


def stats_tables(root: Path, df: pd.DataFrame):
    """Minimal II.6 outputs: colour supported at c0 and lost at c40, spatial supported everywhere."""
    eff, st = [], []
    for fam, cols in FEATS.items():
        for f in cols:
            for m in METHODS:
                for lv in LEVELS:
                    sup = (f == COLOUR[m] and COLOUR_GAIN[lv] > 0) or f == SPATIAL[m]
                    eff.append({"family": fam, "feature": f, "method": m, "compression": lv, "supported": sup,
                                "d_av_video": 1.0 if sup else 0.05, "auc_frame": 0.7 if sup else 0.5})
                    if lv != "c0":
                        s0 = f == COLOUR[m] or f == SPATIAL[m]
                        cls = ("stable_retained" if (s0 and sup) else "signal_lost" if s0 else "no_signal")
                        st.append({"family": fam, "feature": f, "method": m, "level": lv, "supported_ref": s0,
                                   "stability_class": cls})
    p = root / "evaluation/runs/compression"
    (p / "experiments/compression").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(eff).to_parquet(p / "effects.parquet")
    pd.DataFrame(st).to_csv(p / "experiments/compression/stability_classes.csv", index=False)


def cfg(tmp: Path, **kw) -> dict:
    c = {"inputs_dir": str(tmp / "in"), "branch_dirs": {}, "out_dir": str(tmp / "out"), "run_name": "t",
         "splits_dir": str(REPO / "configs/ffpp_splits"), "levels": LEVELS, "train_levels": LEVELS + ["mixed"],
         "mixed_fsets": ["single_best", "all"], "families": ["wavelet", "spatial", "colour", "resampling"],
         "exclude_patterns": None, "methods": METHODS, "tasks": METHODS + ["any"], "n_splits": 5, "seeds": [0],
         "inner_splits": 3, "lr": {"c_grid": [0.01, 1.0]},
         "gbm": {"max_iter": 30, "learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 10, "l2_regularization": 1.0},
         "importance_repeats": 1, "bootstrap": {"n_boot": 40, "seed": 1},
         "null": {"fset": "all", "models": ["lr"], "train_levels": ["c0"], "n_permutations": 3},
         "statistics": {"effects": "evaluation/runs/compression/effects.parquet",
                        "stability": "evaluation/runs/compression/experiments/compression/stability_classes.csv"},
         "n_jobs": 1}
    c.update(kw)
    return c


def test_assembly_identical_crops_and_branch_dirs(tmp_path):
    make_tables(tmp_path / "in", drop_one=True, grid16=True)
    paths = branch_paths(tmp_path / "in", ["wavelet", "spatial", "colour", "resampling"], {"resampling": "resampling_grid16"})
    assert paths["resampling"].parent.name == "resampling_grid16"
    df, cat, aud = assemble_levels(paths, LEVELS)
    assert aud["crops_not_at_all_levels"] == 2                      # the dropped c40 crop and its c0 / c23 copies
    assert df.groupby("compression").size().nunique() == 1          # same crops at every level
    assert df.groupby("xc_key")["compression"].nunique().eq(3).all()
    f = set(cat["feature"])
    assert not f & {"rs_native_N_v", "rs_native_status", "rs_control_min_log10_nfa", "wav_G_LL_const"}
    df, g = attach_groups(df, load_split_pairs(REPO / "configs/ffpp_splits"))
    assert g["n_groups"] == 10


def test_bootstrap_contrast_interval():
    rng = np.random.default_rng(0)
    n = 400
    meta = pd.DataFrame({"label": np.tile([0, 1], n // 2), "group_id": np.repeat([f"g{i}" for i in range(20)], n // 20)})
    meta["video_id"] = meta["group_id"] + "_" + meta["label"].astype(str)
    y = meta["label"].to_numpy()
    good, bad = y + rng.normal(0, 0.5, n), rng.normal(0, 1, n)
    out = pd.DataFrame(cluster_bootstrap(meta, np.arange(n), {"good": good, "bad": bad}, [("good", "bad")], 200, 0))
    d = out[(out["kind"] == "difference") & (out["unit"] == "frame")].iloc[0]
    assert d["ci_low"] > 0 and d["ci_low"] <= d["estimate"] <= d["ci_high"]
    b = out[(out["name"] == "bad") & (out["unit"] == "frame")].iloc[0]
    assert b["ci_low"] < 0.5 < b["ci_high"]


def test_end_to_end(tmp_path):
    df = make_tables(tmp_path / "in")
    stats_tables(tmp_path / "in", df)
    rd = run(cfg(tmp_path))
    aud = pd.read_csv(rd / "leakage_audit.csv")
    assert (aud[["group_overlap", "video_overlap", "target_overlap", "identity_overlap"]] == 0).all().all()
    assert set(aud["train_level"]) == set(LEVELS + ["mixed"])

    w = pd.read_csv(rd / "within_level.csv")
    get = lambda t, f, m, lv, c="frame_auc_mean": w[(w["task"] == t) & (w["fset"] == f) & (w["model"] == m)
                                                    & (w["level"] == lv)][c].iloc[0]
    for m in METHODS:
        assert get(m, "all", "lr", "c0") > get(m, "single_best", "single", "c0") - 0.02, m
        assert get(m, "colour", "lr", "c0") > get(m, "colour", "lr", "c40") + 0.1, m     # fragile family
        assert get(m, "spatial", "lr", "c40") > max(0.65, get(m, "colour", "lr", "c40") + 0.1), m   # robust family

    tr = pd.read_csv(rd / "transfer.csv")
    assert {"mixed"} <= set(tr["train_level"]) and set(tr["test_level"]) == set(LEVELS)
    assert len(tr[(tr["train_level"] == "mixed") & (tr["fset"] == "colour")]) == 0      # mixed: only mixed_fsets

    lo = pd.read_csv(rd / "lofo_by_level.csv")
    assert set(lo["level"]) == set(LEVELS)
    ig = pd.read_csv(rd / "importance_groups.csv")
    assert set(ig["level"]) == set(LEVELS)                                              # within level only

    bs = pd.read_csv(rd / "bootstrap.csv")
    assert (bs["ci_low"] <= bs["estimate"] + 1e-9).all() and (bs["estimate"] <= bs["ci_high"] + 1e-9).all()
    assert bs["name"].str.contains("from_c0:all:lr").any()

    null = pd.read_csv(rd / "null_summary.csv")
    assert set(null["test_level"]) == set(LEVELS)                                       # within + transfer null
    assert null["null_mean"].between(0.25, 0.75).all()

    cmp = pd.read_csv(rd / "retention_comparison.csv")
    assert set(cmp["level"]) == {"c23", "c40"}
    c40 = cmp[cmp["level"] == "c40"].set_index(["method", "family"])
    for m in METHODS:
        assert c40.loc[(m, "colour"), "stat_retention"] == 0
        assert c40.loc[(m, "spatial"), "stat_retention"] == 1
        assert c40.loc[(m, "spatial"), "pred_retention_alone"] > c40.loc[(m, "colour"), "pred_retention_alone"]
    assert len(pd.read_csv(rd / "retention_correlation.csv"))
    assert len(pd.read_csv(rd / "statistical_cells.csv"))

    with pytest.raises(FileExistsError):
        run(cfg(tmp_path))
    from ffpp_dip.compression_cv.plots import run_plots
    run_plots(rd, tmp_path / "vis")
    assert len(list((tmp_path / "vis").glob("*.png"))) >= 7

    import subprocess, sys
    out = tmp_path / "sec.md"
    subprocess.run([sys.executable, str(REPO / "reports/build_compression_cv_section.py"), "--run", str(rd),
                    "--figures", str(tmp_path / "vis"), "--grid16-run", str(rd), "--out", str(out)], check=True)
    md = out.read_text()
    assert "### II.18" in md and "nan" not in md.lower().replace("nanmean", "")


def test_config_base_merge(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ccv", REPO / "scripts/compression_cv.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cc = mod.load(REPO / "configs/compression_cv_grid16.yaml")
    assert cc["branch_dirs"] == {"resampling": "resampling_grid16"} and cc["run_name"] == "v1_grid16"
    assert cc["seeds"] == [0, 1, 2, 3, 4] and cc["statistics"]["keep_min"] == 0.5
    assert "evaluation_grid16" in cc["statistics"]["effects"]
    base = mod.load(REPO / "configs/compression_cv.yaml")
    assert base["branch_dirs"] == {} and base["levels"] == LEVELS
