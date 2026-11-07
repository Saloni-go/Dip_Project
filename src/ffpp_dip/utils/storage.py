"""Storage monitoring: free space via statvfs and the /share1 file-count quota via `quota -s`.

/share1 on ADA has a ~3000 file limit, so every pipeline run logs both numbers.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def _num(token: str) -> float | None:
    token = token.rstrip("*")
    units = {"K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
    try:
        if token[-1:].upper() in units:
            return float(token[:-1]) * units[token[-1].upper()]
        return float(token)
    except ValueError:
        return None


def parse_quota(text: str) -> list[dict]:
    """Best-effort parser for `quota -s` (filesystem name may be on its own line)."""
    tokens = text.split()
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        if ":/" in tok or tok.startswith("/"):
            vals = []
            j = i + 1
            while j < len(tokens) and not (":/" in tokens[j] or tokens[j].startswith("/")):
                vals.append(tokens[j])
                j += 1
            if len(vals) == 6:  # blocks quota limit files quota limit (no grace columns)
                b, bq, bl, f, fq, fl = (_num(v) for v in vals)
                out.append({"filesystem": tok, "files": f, "files_quota": fq, "files_limit": fl,
                            "bytes": b, "bytes_quota": bq})
            i = j
        else:
            i += 1
    return out


def log_storage(paths, warn_fraction: float = 0.9) -> list[str]:
    lines = []
    for p in paths:
        p = Path(p)
        while not p.exists() and p != p.parent:
            p = p.parent
        du = shutil.disk_usage(p)
        lines.append(f"disk {p}: {du.free / 1e9:.1f} GB free of {du.total / 1e9:.1f} GB")
    q = shutil.which("quota")
    if q:
        try:
            res = subprocess.run([q, "-s"], capture_output=True, text=True, timeout=30)
            for entry in parse_quota(res.stdout):
                frac = (entry["files"] or 0) / entry["files_quota"] if entry["files_quota"] else 0.0
                lines.append(f"quota {entry['filesystem']}: files {entry['files']:.0f}/{entry['files_quota']:.0f} "
                             f"({frac:.0%}), space {entry['bytes'] / 1e9:.1f}/{entry['bytes_quota'] / 1e9:.1f} GB")
                if frac >= warn_fraction:
                    log.warning("file-count quota on %s at %.0f%% - avoid writing many small files", entry["filesystem"], 100 * frac)
        except Exception as exc:  # quota is informational only
            lines.append(f"quota unavailable: {exc}")
    for line in lines:
        log.info(line)
    return lines
