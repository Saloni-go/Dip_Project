"""FaceForensics++ on-disk layout.

Verified on 2026-11-07 against the official repository
(github.com/ondyari/FaceForensics, branch master):

* dataset/README.md, "Folder structure":
      original_sequences/youtube/   <c0/raw>, <c23/hq>, <c40/lq> sequences
      manipulated_sequences/{Deepfakes,DeepFakeDetection,Face2Face,FaceSwap,NeuralTextures}/
  (FaceShifter is announced in the top-level README as an additional method.)
* dataset/extract_compressed_videos.py: videos live in
      <dataset path>/<compression>/videos/<name>.mp4
* dataset/README.md download examples use ``-c raw`` for the lossless (c0) videos,
  so the compression directory may be called ``raw`` or ``c0`` (likewise c23/hq, c40/lq).
  Both spellings are accepted; the real name is confirmed after the pilot download.
"""
from __future__ import annotations

from pathlib import Path

METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
OTHER_KNOWN_METHODS = ("FaceShifter", "DeepFakeDetection")
ORIGINAL_LABEL = "original"

ORIGINAL_SUBDIR = Path("original_sequences") / "youtube"
MANIPULATED_SUBDIR = Path("manipulated_sequences")
VIDEOS_DIRNAME = "videos"

# canonical name -> directory spellings, in order of preference
COMPRESSION_ALIASES: dict[str, tuple[str, ...]] = {
    "c0": ("raw", "c0"),
    "c23": ("c23", "hq"),
    "c40": ("c40", "lq"),
}


def canonical_compression(name: str) -> str:
    n = str(name).strip().lower()
    for canon, aliases in COMPRESSION_ALIASES.items():
        if n == canon or n in aliases:
            return canon
    raise ValueError(f"unknown compression {name!r}; expected one of {sorted(COMPRESSION_ALIASES)} or aliases")


def category_base(root: Path, category: str) -> Path:
    if category == ORIGINAL_LABEL:
        return Path(root) / ORIGINAL_SUBDIR
    return Path(root) / MANIPULATED_SUBDIR / category


def candidate_video_dirs(root: Path, category: str, compression: str) -> list[Path]:
    """All directory spellings where videos of (category, compression) may live."""
    canon = canonical_compression(compression)
    base = category_base(root, category)
    return [base / alias / VIDEOS_DIRNAME for alias in COMPRESSION_ALIASES[canon]]


def find_video_dirs(root: Path, category: str, compression: str) -> list[Path]:
    return [d for d in candidate_video_dirs(root, category, compression) if d.is_dir()]
