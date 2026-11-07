"""Scan a FaceForensics++ directory tree into three tables.

files  : one row per entry found in a ``videos/`` directory (with a status)
pairs  : one row per (compression, method, target id) linking the manipulated
         video ``<target>_<source>`` to its pixel-aligned original ``<target>``
issues : missing / duplicate / unexpected / orphan findings (severity + code)

The scan only lists directories and stats files - videos are never opened here.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd

from .layout import (MANIPULATED_SUBDIR, METHODS, ORIGINAL_LABEL, OTHER_KNOWN_METHODS,
                     canonical_compression, candidate_video_dirs, find_video_dirs)
from .naming import normalize_id, parse_video_stem

log = logging.getLogger(__name__)

FILE_COLUMNS = ["compression", "category", "target_id", "source_id", "filename", "rel_path",
                "size_bytes", "mtime_ns", "status"]
PAIR_COLUMNS = ["pair_id", "compression", "method", "target_id", "source_id", "expected_source_id",
                "original_rel_path", "manipulated_rel_path", "pair_status", "usable", "flags", "split"]
ISSUE_COLUMNS = ["severity", "code", "compression", "category", "target_id", "rel_path", "detail"]

# statuses of files that look like dataset videos (candidates for pairing)
CANDIDATE_STATUSES = ("ok", "self_pair", "empty_file", "duplicate")
# statuses worth opening with ffprobe/OpenCV in the metadata step
PROBE_STATUSES = ("ok", "self_pair", "duplicate")


@dataclass
class Inventory:
    files: pd.DataFrame
    pairs: pd.DataFrame
    issues: pd.DataFrame

    def summary(self) -> dict:
        f, p, i = self.files, self.pairs, self.issues
        ok = f[f["status"] == "ok"]
        return {
            "n_entries": int(len(f)),
            "files_by_status": {k: int(v) for k, v in f["status"].value_counts().items()},
            "videos_ok": {f"{c}/{cat}": int(n) for (c, cat), n in ok.groupby(["compression", "category"]).size().items()},
            "pairs_by_status": {k: int(v) for k, v in p["pair_status"].value_counts().items()},
            "usable_pairs": int(p["usable"].sum()) if len(p) else 0,
            "issues_by_code": {k: int(v) for k, v in i["code"].value_counts().items()},
            "n_errors": int((i["severity"] == "error").sum()),
        }


def _pick(group: pd.DataFrame | None) -> tuple[str | None, str | None]:
    """Return (rel_path, problem) for the candidate file(s) of one key."""
    if group is None or len(group) == 0:
        return None, "missing"
    if len(group) > 1 or (group["status"] == "duplicate").any():
        return None, "duplicate"
    row = group.iloc[0]
    if row["status"] == "empty_file":
        return row["rel_path"], "empty"
    return row["rel_path"], None


def scan_dataset(root: str | Path, compressions: Iterable[str], methods: Iterable[str],
                 extensions: Iterable[str] = (".mp4",),
                 expected_sources: Mapping[str, str] | None = None,
                 id_subset: Iterable | None = None,
                 split_of: Mapping[str, str] | None = None) -> Inventory:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")
    methods = list(methods)
    exts = {e.lower() for e in extensions}
    subset = {normalize_id(i) for i in id_subset} if id_subset else None
    comps = [canonical_compression(c) for c in compressions]
    issues: list[dict] = []

    def issue(severity, code, compression=None, category=None, target_id=None, rel_path=None, detail=""):
        issues.append(dict(severity=severity, code=code, compression=compression, category=category,
                           target_id=target_id, rel_path=rel_path, detail=detail))

    def rel(p) -> str:
        return Path(p).relative_to(root).as_posix()

    mroot = root / MANIPULATED_SUBDIR
    if mroot.is_dir():
        for d in sorted(p for p in mroot.iterdir() if p.is_dir()):
            if d.name not in methods:
                known = d.name in METHODS or d.name in OTHER_KNOWN_METHODS
                issue("info" if known else "warning", "ignored_directory", rel_path=rel(d),
                      detail="known FF++ method not selected in config" if known else "unknown directory")

    rows: list[dict] = []
    dir_found: set[tuple[str, str]] = set()
    for comp in comps:
        for cat in (ORIGINAL_LABEL, *methods):
            dirs = find_video_dirs(root, cat, comp)
            if not dirs:
                cands = ", ".join(rel(d) for d in candidate_video_dirs(root, cat, comp))
                issue("error", "missing_directory", comp, cat, detail=f"none of: {cands}")
                continue
            dir_found.add((comp, cat))
            if len(dirs) > 1:
                issue("warning", "multiple_compression_dirs", comp, cat, detail="; ".join(rel(d) for d in dirs))
            for d in dirs:
                with os.scandir(d) as it:
                    entries = sorted(it, key=lambda e: e.name)
                for e in entries:
                    relp = rel(e.path)
                    if e.is_dir():
                        issue("warning", "unexpected_entry", comp, cat, rel_path=relp, detail="directory inside videos/")
                        continue
                    st = e.stat()
                    row = dict(compression=comp, category=cat, target_id=None, source_id=None, filename=e.name,
                               rel_path=relp, size_bytes=st.st_size, mtime_ns=st.st_mtime_ns, status="ok")
                    suffix = Path(e.name).suffix.lower()
                    stem = e.name[: -len(suffix)] if suffix else e.name
                    parsed = parse_video_stem(stem, cat)
                    if suffix not in exts:
                        row["status"] = "unexpected_file"
                        issue("warning", "unexpected_file", comp, cat, rel_path=relp, detail=f"extension {suffix or '(none)'}")
                    elif not parsed.valid:
                        row["status"] = "unexpected_name"
                        issue("warning", "unexpected_name", comp, cat, rel_path=relp, detail=parsed.reason)
                    else:
                        row["target_id"], row["source_id"] = parsed.target_id, parsed.source_id
                        if subset is not None and parsed.target_id not in subset:
                            row["status"] = "not_in_subset"
                        elif st.st_size == 0:
                            row["status"] = "empty_file"
                            issue("error", "empty_file", comp, cat, parsed.target_id, relp, "0 bytes")
                        elif parsed.source_id is not None and parsed.source_id == parsed.target_id:
                            row["status"] = "self_pair"
                            issue("warning", "self_pair", comp, cat, parsed.target_id, relp, "target == source")
                    rows.append(row)

    files = pd.DataFrame(rows, columns=FILE_COLUMNS)

    # duplicate ids: same (compression, category, target) more than once
    cand = files[files["status"].isin(("ok", "self_pair", "empty_file"))]
    dup_idx = cand.index[cand.duplicated(["compression", "category", "target_id"], keep=False)]
    for (c, cat, t), g in files.loc[dup_idx].groupby(["compression", "category", "target_id"]):
        issue("error", "duplicate_id", c, cat, t, detail="; ".join(g["rel_path"]))
    files.loc[dup_idx, "status"] = "duplicate"

    cand_files = files[files["status"].isin(CANDIDATE_STATUSES)]
    by_key = {k: g for k, g in cand_files.groupby(["compression", "category", "target_id"])}
    observed = set(cand_files["target_id"].dropna())

    if expected_sources is not None:
        expected = set(expected_sources)
        if subset is not None:
            for t in sorted(subset - expected):
                issue("warning", "subset_id_not_expected", target_id=t, detail="id from id_subset not in expected pairs")
            expected &= subset
        for t in sorted(observed - expected):
            issue("warning", "unexpected_id", target_id=t, detail="id present on disk but not in expected pairs")
    else:
        expected = set(subset) if subset is not None else observed

    for comp in comps:
        if (comp, ORIGINAL_LABEL) in dir_found:
            for t in sorted(expected):
                if (comp, ORIGINAL_LABEL, t) not in by_key:
                    issue("error", "missing_original", comp, ORIGINAL_LABEL, t, detail=f"expected {t}.mp4")

    pair_rows = []
    for comp in comps:
        for method in methods:
            on_disk = cand_files[(cand_files["compression"] == comp) & (cand_files["category"] == method)]
            for t in sorted(expected | set(on_disk["target_id"])):
                o_path, o_prob = _pick(by_key.get((comp, ORIGINAL_LABEL, t)))
                mg = by_key.get((comp, method, t))
                m_path, m_prob = _pick(mg)
                src = mg.iloc[0]["source_id"] if mg is not None and len(mg) == 1 else None
                exp_src = expected_sources.get(t) if expected_sources else None
                flags = []
                if m_prob == "missing" and (comp, method) in dir_found:
                    issue("error", "missing_manipulated", comp, method, t,
                          detail=f"expected {t}_{exp_src}.mp4" if exp_src else "no manipulated video for this target")
                if src and exp_src and src != exp_src:
                    flags.append("unexpected_source")
                    issue("warning", "unexpected_source", comp, method, t, m_path, f"source {src}, splits say {exp_src}")
                if src and src == t:
                    flags.append("self_pair")
                if o_prob:
                    status = f"{o_prob}_original"
                    if o_prob == "missing" and m_path:
                        issue("error", "orphan_manipulated", comp, method, t, m_path, "no original target video")
                elif m_prob:
                    status = f"{m_prob}_manipulated"
                else:
                    status = "ok"
                pair_rows.append(dict(
                    pair_id=f"{comp}/{method}/{t}", compression=comp, method=method, target_id=t,
                    source_id=src, expected_source_id=exp_src, original_rel_path=o_path,
                    manipulated_rel_path=m_path, pair_status=status, usable=(status == "ok"),
                    flags=";".join(flags), split=(split_of or {}).get(t)))

    pairs = pd.DataFrame(pair_rows, columns=PAIR_COLUMNS)
    issues_df = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    return Inventory(files, pairs, issues_df)
