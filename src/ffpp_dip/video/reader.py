"""Streaming frame access - never loads a whole video into memory.

Frames are reached by sequential grab() (decode without colour conversion) and
only the requested indices are retrieve()d. This avoids CAP_PROP_POS_FRAMES
seeking, which can land on the wrong frame in H.264 streams.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np
import pandas as pd


class VideoReadError(RuntimeError):
    pass


def iter_frames_at(path: str | Path, indices: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR uint8 frame) for the sorted unique requested indices."""
    wanted = sorted({int(i) for i in indices})
    if not wanted:
        return
    if wanted[0] < 0:
        raise ValueError("frame indices must be >= 0")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise VideoReadError(f"cannot open {path}")
    try:
        targets = iter(wanted)
        target = next(targets)
        pos = 0
        while True:
            if not cap.grab():
                raise VideoReadError(f"{path}: stream ended at frame {pos}, before requested frame {target}")
            if pos == target:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    raise VideoReadError(f"{path}: could not decode frame {pos}")
                yield pos, frame
                target = next(targets, None)
                if target is None:
                    return
            pos += 1
    finally:
        cap.release()


def iter_manifest_frames(manifest: pd.DataFrame, root: str | Path) -> Iterator[tuple[dict, np.ndarray]]:
    """Yield (manifest row, frame) - each video is opened once and read front to back."""
    root = Path(root)
    for rel_path, group in manifest.groupby("rel_path", sort=False):
        by_index: dict[int, list[dict]] = {}
        for rec in group.to_dict("records"):
            by_index.setdefault(int(rec["frame_index"]), []).append(rec)
        for idx, frame in iter_frames_at(root / rel_path, by_index):
            for rec in by_index[idx]:
                yield rec, frame
