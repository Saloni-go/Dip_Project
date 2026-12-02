"""Validate a downloaded FF++ subset against the official server manifest.

A successful download is not taken as proof of completeness: every expected
file must exist once, match the server's Content-Length byte for byte, decode,
and form a usable original/manipulated pair. Stray files (including the
official script's `tmpXXXXXXXX` partial downloads) are reported.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

from .layout import canonical_compression, category_base, VIDEOS_DIRNAME

_PARTIAL_RE = re.compile(r"^tmp[a-z0-9_]{8}$")


def read_server_manifest(path: str | Path) -> pd.DataFrame:
    m = pd.read_csv(path, sep="\t", dtype=str)
    m["size_bytes"] = pd.to_numeric(m["size_bytes"], errors="coerce")
    return m


def validate_download(root: str | Path, server_manifest: pd.DataFrame, meta: pd.DataFrame,
                      pairs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    root = Path(root)
    mi = meta.drop_duplicates("rel_path").set_index("rel_path") if len(meta) else meta
    rows, dirs = [], set()
    for r in server_manifest.to_dict("records"):
        vdir = category_base(root, r["category"]) / r["compression"] / VIDEOS_DIRNAME
        dirs.add(vdir)
        path = vdir / f"{r['name']}.mp4"
        rel = path.relative_to(root).as_posix()
        exists = path.is_file()
        local = path.stat().st_size if exists else None
        m = mi.loc[rel] if exists and rel in mi.index else None
        rows.append(dict(
            compression=canonical_compression(r["compression"]), category=r["category"], name=r["name"],
            rel_path=rel, server_status=r["http_status"], server_size=r["size_bytes"], exists=exists,
            local_size=local, size_ok=bool(exists and local == r["size_bytes"]),
            probed=m is not None, readable=bool(m["readable"]) if m is not None else False,
            n_frames=m["n_frames"] if m is not None else None,
            n_frames_source=m["n_frames_source"] if m is not None else None,
            width=m["width"] if m is not None else None, height=m["height"] if m is not None else None,
            fps=m["fps"] if m is not None else None, codec=m["codec"] if m is not None else None,
            pix_fmt=m["pix_fmt"] if m is not None else None))
    files = pd.DataFrame(rows)

    expected_names = {Path(p).name for p in files["rel_path"]}
    partials, extras = [], []
    for d in sorted(dirs):
        if d.is_dir():
            for e in os.scandir(d):
                if _PARTIAL_RE.match(e.name):
                    partials.append(Path(e.path).relative_to(root).as_posix())
                elif e.name not in expected_names:
                    extras.append(Path(e.path).relative_to(root).as_posix())

    p = pairs.copy()
    exp_targets = set(files.loc[files["category"] == "original", "name"])
    p = p[p["target_id"].isin(exp_targets)]
    cats = files.groupby("category").agg(expected=("name", "size"), present=("exists", "sum"),
                                         size_ok=("size_ok", "sum"), readable=("readable", "sum"))
    readable = files[files["readable"]]
    flags = p["flags"].astype("string").fillna("")
    summary = {
        "expected_files": int(len(files)),
        "present_files": int(files["exists"].sum()),
        "missing_files": files.loc[~files["exists"], "rel_path"].tolist(),
        "size_mismatches": files.loc[files["exists"] & ~files["size_ok"],
                                     ["rel_path", "local_size", "server_size"]].to_dict("records"),
        "unreadable_files": files.loc[files["exists"] & ~files["readable"], "rel_path"].tolist(),
        "partial_downloads": partials,
        "unexpected_files": extras,
        "categories": {c: {k: int(v) for k, v in row.items()} for c, row in cats.iterrows()},
        "categories_complete": bool((cats["present"] == cats["expected"]).all() and len(cats) == 5),
        "expected_pairs": int(len(p)),
        "usable_pairs": int(p["usable"].astype(bool).sum()),
        "pairs_by_status": {k: int(v) for k, v in p["pair_status"].value_counts().items()},
        "pairs_with_flags": p.loc[flags != "", ["pair_id", "flags", "frame_count_diff"]]
                             .to_dict("records"),
        "bytes_local": int(files["local_size"].fillna(0).sum()),
        "bytes_server": int(files["server_size"].fillna(0).sum()),
        "frames_total": int(readable["n_frames"].sum()) if len(readable) else 0,
        "n_frames_range": [int(readable["n_frames"].min()), int(readable["n_frames"].max())] if len(readable) else None,
        "n_frames_sources": {k: int(v) for k, v in readable["n_frames_source"].value_counts().items()},
        "resolutions": {f"{int(w)}x{int(h)}": int(n) for (w, h), n in readable.groupby(["width", "height"]).size().items()},
        "fps_values": {f"{float(f):.3f}": int(n) for f, n in readable["fps"].value_counts().items()},
        "codecs": {f"{c}/{pf}": int(n) for (c, pf), n in readable.groupby(["codec", "pix_fmt"]).size().items()},
    }
    # download_status gates the pipeline: files present, byte-exact, decodable, no partials, all categories.
    summary["download_status"] = "PASS" if (not summary["missing_files"] and not summary["size_mismatches"]
                                            and not summary["unreadable_files"] and not summary["partial_downloads"]
                                            and summary["categories_complete"]) else "FAIL"
    # pairing is a property of the dataset (resolution / length / alignment); reported, excluded pairs listed
    summary["pairing_status"] = "COMPLETE" if summary["usable_pairs"] == summary["expected_pairs"] else "PARTIAL"
    summary["excluded_pairs"] = p.loc[~p["usable"].astype(bool), ["pair_id", "pair_status"]].to_dict("records")
    summary["status"] = summary["download_status"]
    return files, summary


def render_markdown(summary: dict, title: str) -> str:
    s = summary
    lines = [f"# {title}", "", f"**Download: {s['download_status']}** | **Pairing: {s['pairing_status']}** "
             f"({s['usable_pairs']}/{s['expected_pairs']} usable)", "",
             f"- Files: {s['present_files']}/{s['expected_files']} present; "
             f"{len(s['size_mismatches'])} size mismatches; {len(s['unreadable_files'])} unreadable; "
             f"{len(s['partial_downloads'])} partial downloads; {len(s['unexpected_files'])} unexpected files",
             f"- Pairs: {s['usable_pairs']}/{s['expected_pairs']} usable ({s['pairs_by_status']})",
             f"- Bytes: {s['bytes_local'] / 1e9:.3f} GB local vs {s['bytes_server'] / 1e9:.3f} GB on server",
             f"- Frames: {s['frames_total']} total, per video {s['n_frames_range']} (source {s['n_frames_sources']})",
             f"- Resolutions: {s['resolutions']}", f"- FPS: {s['fps_values']}", f"- Codec/pixel format: {s['codecs']}",
             "", "| Category | Expected | Present | Size OK | Readable |", "|---|---|---|---|---|"]
    for c, v in s["categories"].items():
        lines.append(f"| {c} | {v['expected']} | {v['present']} | {v['size_ok']} | {v['readable']} |")
    if s.get("excluded_pairs"):
        lines += ["", "Excluded pairs (not usable for paired analysis):", ""] + \
                 [f"- {x['pair_id']}: {x['pair_status']}" for x in s["excluded_pairs"]]
    if s["pairs_with_flags"]:
        lines += ["", "Pairs with flags:", ""] + [f"- {p['pair_id']}: {p['flags']} (diff {p['frame_count_diff']})"
                                                  for p in s["pairs_with_flags"]]
    for key in ("missing_files", "size_mismatches", "unreadable_files", "partial_downloads", "unexpected_files"):
        if s[key]:
            lines += ["", f"{key}:", ""] + [f"- {x}" for x in s[key]]
    return "\n".join(lines) + "\n"
