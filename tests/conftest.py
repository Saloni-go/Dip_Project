"""Shared fixtures. All synthetic data lives in fresh temp dirs that are removed afterwards."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from ffpp_dip.config import load_config
from ffpp_dip.synthetic import DEFAULT_EXPECTED_PAIRS, make_synthetic_ffpp


def _tempdir(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


@pytest.fixture(scope="session")
def synth_root():
    base = _tempdir("ffpp_synth_")
    try:
        make_synthetic_ffpp(base / "FaceForensics")
        yield base / "FaceForensics"
    finally:
        shutil.rmtree(base, ignore_errors=True)
    assert not base.exists()


@pytest.fixture()
def workdir():
    base = _tempdir("ffpp_work_")
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


@pytest.fixture()
def synth_cfg(synth_root, workdir):
    return load_config(overrides={
        "dataset": {"root": str(synth_root), "compressions": ["c0"], "expected_pairs": DEFAULT_EXPECTED_PAIRS},
        "metadata": {"decode_check": "full", "workers": 1},
        "sampling": {"n_frames": 8, "seed": 2026},
        "outputs": {"dir": str(workdir / "out")},
        "logging": {"dir": str(workdir / "logs")},
    })
