from ffpp_dip.dataset.inventory import scan_dataset
from ffpp_dip.dataset.splits import expected_sources, split_of_ids
from ffpp_dip.synthetic import DEFAULT_EXPECTED_PAIRS, make_synthetic_ffpp

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
EXP = {"custom": [tuple(p) for p in DEFAULT_EXPECTED_PAIRS]}


def _scan(root, **kw):
    return scan_dataset(root, ["c0"], METHODS, expected_sources=expected_sources(EXP), split_of=split_of_ids(EXP), **kw)


def _codes(inv, code):
    return inv.issues[inv.issues["code"] == code]


def _pair(inv, method, target):
    return inv.pairs[(inv.pairs["method"] == method) & (inv.pairs["target_id"] == target)].iloc[0]


def test_lists_videos_and_unexpected_files(synth_root):
    inv = _scan(synth_root)
    f = inv.files
    orig_ok = f[(f["category"] == "original") & (f["status"] == "ok")]
    assert sorted(orig_ok["target_id"]) == ["000", "001", "002", "004", "005"]
    assert f.loc[f["filename"] == "notes.txt", "status"].item() == "unexpected_file"
    assert f.loc[f["filename"] == "abc.mp4", "status"].item() == "unexpected_name"
    assert all(not p.startswith("/") for p in f["rel_path"])  # relative paths only


def test_missing_and_orphans(synth_root):
    inv = _scan(synth_root)
    assert _codes(inv, "missing_original")["target_id"].tolist() == ["003"]
    assert _pair(inv, "Deepfakes", "003")["pair_status"] == "missing_original"
    assert _codes(inv, "orphan_manipulated")["rel_path"].str.endswith("003_002.mp4").all()
    miss = _codes(inv, "missing_manipulated")
    assert "expected 005_004.mp4" in miss[(miss["category"] == "Deepfakes")]["detail"].tolist()
    nt = _codes(inv, "missing_directory")
    assert nt["category"].tolist() == ["NeuralTextures"]
    nt_pairs = inv.pairs[inv.pairs["method"] == "NeuralTextures"].set_index("target_id")["pair_status"]
    # a missing original takes precedence over a missing manipulated video
    assert nt_pairs.to_dict() == {"000": "missing_manipulated", "001": "missing_manipulated",
                                  "002": "missing_manipulated", "003": "missing_original",
                                  "004": "missing_manipulated", "005": "missing_manipulated"}


def test_duplicate_ids(synth_root):
    inv = _scan(synth_root)
    dup = _codes(inv, "duplicate_id")
    assert dup[["category", "target_id"]].values.tolist() == [["Deepfakes", "000"]]
    assert _pair(inv, "Deepfakes", "000")["pair_status"] == "duplicate_manipulated"
    assert not _pair(inv, "Deepfakes", "000")["usable"]


def test_pairs_link_target_to_original(synth_root):
    inv = _scan(synth_root)
    p = _pair(inv, "FaceSwap", "001")
    assert p["original_rel_path"] == "original_sequences/youtube/raw/videos/001.mp4"
    assert p["manipulated_rel_path"] == "manipulated_sequences/FaceSwap/raw/videos/001_000.mp4"
    assert (p["source_id"], p["expected_source_id"], p["split"], p["pair_status"]) == ("000", "000", "custom", "ok")


def test_id_subset_and_unexpected_source(workdir):
    root = workdir / "ff"
    spec = {"c0": {"original": {"000": {}, "001": {}}, "Deepfakes": {"000_009": {}, "001_000": {}}}}
    make_synthetic_ffpp(root, spec=spec, extra_files={}, n_frames=5)
    inv = scan_dataset(root, ["c0"], ["Deepfakes"], expected_sources=expected_sources(EXP), id_subset=["000"])
    assert inv.files.loc[inv.files["target_id"] == "001", "status"].unique().tolist() == ["not_in_subset"]
    assert inv.pairs["target_id"].tolist() == ["000"]
    assert "unexpected_source" in inv.pairs.iloc[0]["flags"]
    assert len(_codes(inv, "unexpected_source")) == 1


def test_no_expectations_uses_disk(workdir):
    root = workdir / "ff"
    make_synthetic_ffpp(root, spec={"c0": {"original": {"010": {}}, "FaceSwap": {"010_011": {}}}}, extra_files={},
                        n_frames=3)
    inv = scan_dataset(root, ["c0"], ["FaceSwap"])
    assert inv.pairs["pair_status"].tolist() == ["ok"]
    assert inv.summary()["usable_pairs"] == 1
