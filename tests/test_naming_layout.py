import json

import pytest

from ffpp_dip.config import REPO_ROOT
from ffpp_dip.dataset.layout import canonical_compression, candidate_video_dirs
from ffpp_dip.dataset.naming import normalize_id, parse_video_stem
from ffpp_dip.dataset.splits import expected_sources, load_splits, split_of_ids


@pytest.mark.parametrize("name,canon", [("raw", "c0"), ("c0", "c0"), ("C23", "c23"), ("hq", "c23"), ("lq", "c40")])
def test_compression_aliases(name, canon):
    assert canonical_compression(name) == canon


def test_unknown_compression():
    with pytest.raises(ValueError):
        canonical_compression("c99")


def test_candidate_dirs(tmp_path):
    dirs = [d.relative_to(tmp_path).as_posix() for d in candidate_video_dirs(tmp_path, "original", "c0")]
    assert dirs == ["original_sequences/youtube/raw/videos", "original_sequences/youtube/c0/videos"]
    dirs = [d.relative_to(tmp_path).as_posix() for d in candidate_video_dirs(tmp_path, "Face2Face", "c40")]
    assert dirs[0] == "manipulated_sequences/Face2Face/c40/videos"


def test_parse_names():
    assert parse_video_stem("000", "original").target_id == "000"
    p = parse_video_stem("071_054", "Deepfakes")
    assert (p.valid, p.target_id, p.source_id) == (True, "071", "054")
    for bad, cat in [("0000", "original"), ("abc", "original"), ("071", "FaceSwap"), ("71_54", "FaceSwap"),
                     ("071_054_x", "FaceSwap"), ("071_054", "original")]:
        assert not parse_video_stem(bad, cat).valid
    assert normalize_id(7) == "007"
    with pytest.raises(ValueError):
        normalize_id("12a")


def test_official_splits_are_consistent():
    splits = load_splits(REPO_ROOT / "configs" / "ffpp_splits")
    assert {k: len(v) for k, v in splits.items()} == {"train": 360, "val": 70, "test": 70}
    src = expected_sources(splits)
    assert len(src) == 1000 and set(src) == {f"{i:03d}" for i in range(1000)}
    assert all(src[src[t]] == t for t in src)  # a_b <-> b_a
    assert set(split_of_ids(splits).values()) == {"train", "val", "test"}
    raw = json.loads((REPO_ROOT / "configs" / "ffpp_splits" / "test.json").read_text())
    assert raw[0] == ["953", "974"]  # unmodified official file
