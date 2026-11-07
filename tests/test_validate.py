from pathlib import Path

import pandas as pd

from ffpp_dip import pipeline
from ffpp_dip.config import load_config
from ffpp_dip.dataset.validate import render_markdown, validate_download
from ffpp_dip.synthetic import make_synthetic_ffpp

SPEC = {"c0": {"original": {"010": {}, "011": {}},
               "Deepfakes": {"010_011": {}, "011_010": {}}, "Face2Face": {"010_011": {}, "011_010": {}},
               "FaceSwap": {"010_011": {}, "011_010": {}}, "NeuralTextures": {"010_011": {}, "011_010": {}}}}
CATS = ["original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def _setup(workdir):
    root = workdir / "ff"
    make_synthetic_ffpp(root, spec=SPEC, extra_files={}, n_frames=12)
    cfg = load_config(overrides={"dataset": {"root": str(root), "expected_pairs": [["010", "011"]]},
                                 "metadata": {"decode_check": "full", "workers": 1},
                                 "outputs": {"dir": str(workdir / "out")}, "logging": {"dir": str(workdir / "logs")}})
    pipeline.run_all(cfg)
    rows = []
    for c in CATS:
        for name in (["010", "011"] if c == "original" else ["010_011", "011_010"]):
            rel = (f"original_sequences/youtube/raw/videos/{name}.mp4" if c == "original"
                   else f"manipulated_sequences/{c}/raw/videos/{name}.mp4")
            rows.append(dict(compression="raw", category=c, name=name, http_status="200",
                             size_bytes=(root / rel).stat().st_size))
    return root, cfg, pd.DataFrame(rows)


def _run(root, cfg, manifest):
    P = pipeline.output_paths(cfg)
    return validate_download(root, manifest, pd.read_csv(P["meta"]), pd.read_csv(P["pairs_annotated"], dtype={"target_id": str}))


def test_complete_download_passes(workdir):
    root, cfg, manifest = _setup(workdir)
    files, s = _run(root, cfg, manifest)
    assert s["download_status"] == "PASS" and s["pairing_status"] == "COMPLETE", s
    assert (s["present_files"], s["usable_pairs"], s["expected_pairs"]) == (10, 8, 8)
    assert s["categories_complete"] and s["n_frames_range"] == [12, 12]
    assert "Download: PASS" in render_markdown(s, "t")


def test_detects_missing_size_mismatch_partial_and_extra(workdir):
    root, cfg, manifest = _setup(workdir)
    manifest.loc[manifest["name"] == "011_010", "size_bytes"] += 1          # server says different size
    manifest = pd.concat([manifest, pd.DataFrame([dict(compression="raw", category="original", name="012",
                                                       http_status="200", size_bytes=100)])])  # never downloaded
    vdir = root / "manipulated_sequences" / "FaceSwap" / "raw" / "videos"
    (vdir / "tmpab12cd34").write_bytes(b"partial")                          # interrupted official download
    (vdir / "999_998.mp4").write_bytes(b"x")                                # not requested
    files, s = _run(root, cfg, manifest)
    assert s["status"] == "FAIL"
    assert s["missing_files"] == ["original_sequences/youtube/raw/videos/012.mp4"]
    assert len(s["size_mismatches"]) == 4
    assert s["partial_downloads"] == ["manipulated_sequences/FaceSwap/raw/videos/tmpab12cd34"]
    assert s["unexpected_files"] == ["manipulated_sequences/FaceSwap/raw/videos/999_998.mp4"]
