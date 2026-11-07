import pytest

from ffpp_dip.synthetic import decode_index_frame, write_corrupt_video, write_video
from ffpp_dip.video.meta import find_ffprobe, probe_video
from ffpp_dip.video.reader import VideoReadError, iter_frames_at


def test_ffprobe_available():
    assert find_ffprobe() is not None


@pytest.mark.parametrize("check", ["first", "full"])
def test_probe_valid_video(workdir, check):
    p = write_video(workdir / "v.mp4", n_frames=40, fps=25.0, size=(160, 96))
    m = probe_video(p, decode_check=check)
    assert m["readable"] and m["decodable"] and m["ffprobe_ok"]
    assert (m["n_frames"], m["width"], m["height"]) == (40, 160, 96)
    assert m["fps"] == pytest.approx(25.0)
    assert m["duration_s"] == pytest.approx(1.6)
    assert m["codec"] == "mpeg4"
    if check == "full":
        assert m["n_frames_decoded"] == 40 and m["n_frames_source"] == "decoded"


@pytest.mark.parametrize("kind", ["random", "truncated", "empty"])
def test_probe_corrupted_video(workdir, kind):
    p = write_corrupt_video(workdir / f"{kind}.mp4", kind)
    m = probe_video(p, decode_check="first")
    assert m["readable"] is False and m["error"]


def test_probe_missing_file(workdir):
    assert probe_video(workdir / "nope.mp4")["error"] == "file not found"


def test_reader_returns_exact_frames(workdir):
    p = write_video(workdir / "v.mp4", n_frames=60)
    wanted = [0, 7, 8, 31, 59]
    got = [(i, decode_index_frame(f)) for i, f in iter_frames_at(p, [59, 7, 0, 31, 8, 7])]
    assert got == [(i, i) for i in wanted]


def test_reader_past_end_raises(workdir):
    p = write_video(workdir / "v.mp4", n_frames=10)
    with pytest.raises(VideoReadError):
        list(iter_frames_at(p, [3, 10]))


def test_reader_unopenable_raises(workdir):
    p = write_corrupt_video(workdir / "bad.mp4", "random")
    with pytest.raises(VideoReadError):
        list(iter_frames_at(p, [0]))
