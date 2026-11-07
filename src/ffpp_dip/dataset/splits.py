"""Official FF++ split files: lists of [a, b] id pairs -> videos a_b and b_a."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

from .naming import normalize_id

SPLIT_NAMES = ("train", "val", "test")


def load_splits(splits_dir: str | Path) -> dict[str, list[tuple[str, str]]]:
    out = {}
    for name in SPLIT_NAMES:
        path = Path(splits_dir) / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing split file {path}")
        out[name] = [(normalize_id(a), normalize_id(b)) for a, b in json.loads(path.read_text())]
    return out


def expected_sources(splits: Mapping[str, Iterable[tuple[str, str]]]) -> dict[str, str]:
    """target id -> source id. A pair (a, b) yields manipulated videos a_b and b_a."""
    mapping: dict[str, str] = {}
    for pairs in splits.values():
        for a, b in pairs:
            for target, source in ((a, b), (b, a)):
                if mapping.get(target, source) != source:
                    raise ValueError(f"id {target} has two different sources in the splits")
                mapping[target] = source
    return mapping


def split_of_ids(splits: Mapping[str, Iterable[tuple[str, str]]]) -> dict[str, str]:
    return {i: name for name, pairs in splits.items() for pair in pairs for i in pair}
