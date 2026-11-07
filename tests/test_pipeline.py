import subprocess
import sys
from pathlib import Path

import pandas as pd

from ffpp_dip import pipeline
from ffpp_dip.config import REPO_ROOT
from ffpp_dip.sampling.sampler import uniform_indices
from ffpp_dip.synthetic import decode_index_frame
from ffpp_dip.utils.io import read_table
from ffpp_dip.video.reader import iter_manifest_frames


def _status(pairs, method, target):
    return pairs[(pairs["method"] == method) & (pairs["target_id"] == target)].iloc[0]


def test_metadata_flags_bad_pairs(synth_cfg):
    pipeline.run_inspect(synth_cfg)
    meta, pairs = pipeline.run_metadata(synth_cfg)
    assert _status(pairs, "Deepfakes", "004")["pair_status"] == "undecodable_original"
    assert _status(pairs, "Face2Face", "000")["pair_status"] == "undecodable_manipulated"
    assert _status(pairs, "FaceSwap", "002")["pair_status"] == "resolution_mismatch"
    df001 = _status(pairs, "Deepfakes", "001")
    assert df001["usable"] and "frame_count_mismatch" in df001["flags"]
    assert (df001["frame_count_diff"], df001["n_frames_common"]) == (-4, 36)
    usable = sorted(pairs.loc[pairs["usable"], "pair_id"])
    assert usable == ["c0/Deepfakes/001", "c0/Deepfakes/002", "c0/Face2Face/001", "c0/Face2Face/005",
                      "c0/FaceSwap/000", "c0/FaceSwap/001", "c0/FaceSwap/005"]


def test_manifest_alignment_and_frames(synth_cfg, synth_root):
    manifest, groups = pipeline.run_all(synth_cfg)
    assert sorted(manifest["target_id"].unique()) == ["000", "001", "002", "005"]
    # every video of a target shares exactly the same indices
    for target, g in manifest.groupby("target_id"):
        per_video = {tuple(sorted(v["frame_index"])) for _, v in g.groupby("rel_path")}
        assert len(per_video) == 1, target
    # target 001: Deepfakes fake has 36 frames -> common range 36 for original + all fakes
    t1 = manifest[manifest["target_id"] == "001"]
    assert set(t1["n_frames_common"]) == {36}
    assert sorted(t1["frame_index"].unique()) == uniform_indices(36, 8).tolist()
    assert t1["rel_path"].nunique() == 4  # original + Deepfakes + FaceSwap + Face2Face
    t0 = manifest[manifest["target_id"] == "000"]
    assert sorted(t0["frame_index"].unique()) == uniform_indices(40, 8).tolist()
    # metadata carried per sampled frame
    row = t1.iloc[0]
    assert row["timestamp_s"] == row["frame_index"] / row["fps"] and row["fps"] == 25.0
    assert {"width", "height", "codec", "method", "role"} <= set(manifest.columns)
    # decoded frames are exactly the requested frame numbers, for originals and fakes
    n = 0
    for rec, frame in iter_manifest_frames(manifest, synth_root):
        assert decode_index_frame(frame) == rec["frame_index"]
        n += 1
    assert n == len(manifest)
    # match_key links each original frame to its fakes
    counts = manifest.groupby("match_key")["role"].value_counts().unstack(fill_value=0)
    assert (counts["original"] == 1).all() and (counts["manipulated"] >= 1).all()


def test_manifest_is_reproducible(synth_cfg):
    a, _ = pipeline.run_all(synth_cfg)
    b, _ = pipeline.run_manifest(synth_cfg)
    pd.testing.assert_frame_equal(a, b)
    jit = {**synth_cfg, "sampling": {**synth_cfg["sampling"], "jitter": True}}
    c, _ = pipeline.run_manifest(jit)
    d, _ = pipeline.run_manifest(jit)
    pd.testing.assert_frame_equal(c, d)
    assert not a["frame_index"].equals(c["frame_index"])


def test_outputs_are_few_tables_no_images(synth_cfg):
    pipeline.run_all(synth_cfg)
    out = Path(synth_cfg["outputs"]["dir"])
    files = [p for p in out.rglob("*") if p.is_file()]
    assert {p.suffix for p in files} <= {".csv", ".parquet", ".json", ".jsonl"}
    assert len(files) <= 15
    assert not [p for p in files if p.name.startswith(".") and ".tmp-" in p.name]  # no leftover temp files
    pq = read_table(out / "sampling" / "frame_manifest.parquet")
    csv = read_table(out / "sampling" / "frame_manifest.csv")
    assert len(pq) == len(csv) and pq["target_id"].tolist() == csv["target_id"].tolist()


def test_metadata_restart_uses_cache(synth_cfg):
    pipeline.run_inspect(synth_cfg)
    pipeline.run_metadata(synth_cfg)
    cache = Path(synth_cfg["outputs"]["dir"]) / "metadata" / "probe_cache.jsonl"
    lines = cache.read_text().splitlines()
    # simulate a job killed mid-write: drop the last record and append a truncated line
    cache.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][: len(lines[-1]) // 2])
    meta, _ = pipeline.run_metadata(synth_cfg)
    good = [l for l in cache.read_text().splitlines() if l.endswith("}")]
    assert len(good) == len(lines)  # only the one lost video was probed again
    assert len(meta) == len(lines)


def test_cli_end_to_end(synth_root, workdir):
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "prepare_dataset.py"), "all",
           "--config", str(REPO_ROOT / "configs" / "synthetic.yaml"), "--root", str(synth_root),
           "--out", str(workdir / "out"), "--log-dir", str(workdir / "logs")]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "[step 3/3] run_manifest" in res.stdout
    assert (workdir / "out" / "sampling" / "frame_manifest.parquet").is_file()
    assert list((workdir / "logs").glob("prepare_all_*.log"))
