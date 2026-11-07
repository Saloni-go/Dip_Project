"""Which compression copies exist on disk? (read-only scan, never downloads)

FF++ layout (dataset/layout.py): <root>/original_sequences/youtube/<comp>/videos/<id>.mp4 and
<root>/manipulated_sequences/<Method>/<comp>/videos/<target>_<source>.mp4, with <comp> spelled
raw|c0, c23|hq, c40|lq (both spellings accepted, canonical names c0/c23/c40).
Video ids and method labels are identical across compression levels (same file names), so a video
is matched across levels by (category, file stem).

availability(): one row per (category, stem) with a boolean column per compression level and the
path found; summary(): counts per (category, compression); missing(): ids present at the reference
level but absent at another, with the exact manual command that would fetch them (printed, not run).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..dataset.layout import COMPRESSION_ALIASES, METHODS, ORIGINAL_LABEL, find_video_dirs
from ..dataset.naming import parse_video_stem

LEVELS = ("c0", "c23", "c40")
DOWNLOAD_NAME = {"c0": "raw", "c23": "c23", "c40": "c40"}


def availability(root: str | Path, methods=METHODS, levels=LEVELS) -> pd.DataFrame:
    root = Path(root)
    rows: dict[tuple[str, str], dict] = {}
    for cat in (ORIGINAL_LABEL, *methods):
        for lvl in levels:
            for d in find_video_dirs(root, cat, lvl):
                for p in sorted(d.glob("*.mp4")):
                    parsed = parse_video_stem(p.stem, cat)
                    if not parsed.valid:
                        continue
                    r = rows.setdefault((cat, p.stem), {"category": cat, "stem": p.stem, "target_id": parsed.target_id,
                                                        "source_id": parsed.source_id})
                    r[lvl] = True
                    r[f"path_{lvl}"] = p.relative_to(root).as_posix()
                    r[f"bytes_{lvl}"] = p.stat().st_size
    df = pd.DataFrame(rows.values())
    for lvl in levels:
        if lvl not in df.columns:
            df[lvl] = False
        df[lvl] = df[lvl].fillna(False).astype(bool)
    return df.sort_values(["category", "stem"]).reset_index(drop=True) if len(df) else df


def summary(av: pd.DataFrame, levels=LEVELS) -> pd.DataFrame:
    if av.empty:
        return av
    out = av.groupby("category")[list(levels)].sum().astype(int)
    out["all_levels"] = av[list(levels)].all(axis=1).groupby(av["category"]).sum().astype(int)
    return out.reset_index()


def missing(av: pd.DataFrame, reference: str = "c0", levels=LEVELS) -> pd.DataFrame:
    rows = []
    for lvl in levels:
        if lvl == reference or av.empty:
            continue
        miss = av[av[reference] & ~av[lvl]]
        for cat, g in miss.groupby("category"):
            d = "original" if cat == ORIGINAL_LABEL else cat
            rows.append({"category": cat, "level": lvl, "n_missing": len(g), "stems": " ".join(g["stem"]),
                         "manual_command (not executed)": f"DATASETS={d} N=<n> COMP={DOWNLOAD_NAME[lvl]} "
                                                          f"sbatch scripts/slurm/download_ffpp.sbatch"})
    return pd.DataFrame(rows)


def present_levels(root: str | Path, levels=LEVELS) -> list[str]:
    root = Path(root)
    return [lvl for lvl in levels if find_video_dirs(root, ORIGINAL_LABEL, lvl)]


__all__ = ["availability", "summary", "missing", "present_levels", "COMPRESSION_ALIASES"]
