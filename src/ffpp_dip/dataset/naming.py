"""Filename conventions (official dataset/README.md):

* Original sequences: renamed to integers ``000``..``999`` (3 digits, zero padded,
  as used in dataset/splits/*.json).
* Manipulated sequences: ``<target sequence>_<source sequence>``. The *target*
  video provides the background, pose and timing; the *source* provides the
  identity (Deepfakes/FaceSwap) or expressions (Face2Face/NeuralTextures).
  Therefore the pixel-aligned real counterpart of ``XXX_YYY`` is original ``XXX``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .layout import ORIGINAL_LABEL

_ORIGINAL_RE = re.compile(r"^(\d{3})$")
_MANIPULATED_RE = re.compile(r"^(\d{3})_(\d{3})$")


@dataclass(frozen=True)
class ParsedName:
    valid: bool
    target_id: str | None = None
    source_id: str | None = None
    reason: str = ""


def normalize_id(value) -> str:
    s = str(value).strip()
    if not s.isdigit() or len(s) > 3:
        raise ValueError(f"invalid FF++ video id {value!r}")
    return s.zfill(3)


def parse_video_stem(stem: str, category: str) -> ParsedName:
    """Parse a filename stem (no extension) for the given category."""
    if category == ORIGINAL_LABEL:
        m = _ORIGINAL_RE.match(stem)
        if m:
            return ParsedName(True, m.group(1))
        return ParsedName(False, reason=f"original name {stem!r} is not a 3-digit id such as '000'")
    m = _MANIPULATED_RE.match(stem)
    if m:
        return ParsedName(True, m.group(1), m.group(2))
    return ParsedName(False, reason=f"manipulated name {stem!r} is not '<target>_<source>' such as '000_003'")


def manipulated_stem(target_id: str, source_id: str) -> str:
    return f"{target_id}_{source_id}"
