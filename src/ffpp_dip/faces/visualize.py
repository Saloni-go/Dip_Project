"""Visual QA sheets for the face preprocessing (a handful of PNGs, never one per frame).

crop_sheet    : per sampled match_key -> full original frame with face box (green),
                enlarged 1.3x square before boundary handling (yellow, dashed) and
                final crop window (red), followed by the 224x224 crops of the
                original and every manipulated video.
failure_sheet : full frames of failed detections with their status.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from ..video.reader import iter_frames_at  # noqa: E402
from .store import FaceCropStore  # noqa: E402

import cv2  # noqa: E402


def _frame(root: Path, rel_path: str, idx: int) -> np.ndarray:
    for _, bgr in iter_frames_at(root / rel_path, [idx]):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raise RuntimeError("frame not read")


def _boxes(ax, r):
    ax.add_patch(Rectangle((r["face_x1"], r["face_y1"]), r["face_x2"] - r["face_x1"], r["face_y2"] - r["face_y1"],
                           fill=False, ec="lime", lw=1.2))
    s = r["enl_side"]
    ax.add_patch(Rectangle((r["enl_cx"] - s / 2, r["enl_cy"] - s / 2), s, s, fill=False, ec="yellow", lw=1, ls="--"))
    ax.add_patch(Rectangle((r["crop_x0"], r["crop_y0"]), r["crop_side"], r["crop_side"], fill=False, ec="red", lw=1.2))


def crop_sheet(store: FaceCropStore, root: str | Path, out_png: str | Path, n: int = 8, seed: int = 0) -> Path:
    root, meta = Path(root), store.meta
    orig_ok = meta[(meta["role"] == "original") & (meta["status"] == "ok")]
    keys = orig_ok["match_key"].drop_duplicates()
    # spread the sample over targets, then frames
    keys = keys.sample(frac=1.0, random_state=seed).tolist()
    by_target, chosen = {}, []
    for k in keys:
        by_target.setdefault(k.split("/")[1], []).append(k)
    while len(chosen) < n and any(by_target.values()):
        for t in sorted(by_target):
            if by_target[t] and len(chosen) < n:
                chosen.append(by_target[t].pop(0))
    methods = sorted(meta.loc[meta["role"] == "manipulated", "method"].dropna().unique())
    ncol = 2 + len(methods)
    fig, axes = plt.subplots(len(chosen), ncol, figsize=(2.4 * ncol + 1.6, 2.5 * len(chosen)), squeeze=False)
    for i, k in enumerate(chosen):
        rows = meta[meta["match_key"] == k]
        o = rows[rows["role"] == "original"].iloc[0]
        ax = axes[i, 0]
        ax.imshow(_frame(root, o["rel_path"], int(o["frame_index"])))
        _boxes(ax, o)
        flags = "".join(f" {f}" for f in ("crop_shifted", "crop_shrunk", "crop_padded") if bool(o[f]))
        ax.set_title(f"{o['target_id']} f{int(o['frame_index'])} p={o['det_prob']:.3f}\n"
                     f"side {int(o['crop_side'])}px{flags}", fontsize=7)
        axes[i, 1].imshow(store.crop(o["shard"], o["shard_row"]))
        axes[i, 1].set_title("original 224", fontsize=7)
        for j, m in enumerate(methods):
            ax = axes[i, 2 + j]
            r = rows[rows["method"] == m]
            if len(r) and r.iloc[0]["status"] == "ok":
                r = r.iloc[0]
                ax.imshow(store.crop(r["shard"], r["shard_row"]))
                iou_txt = f" iou={r['self_iou_with_crop_source']:.2f}" if pd.notna(r["self_iou_with_crop_source"]) else ""
                ax.set_title(f"{m}{iou_txt}", fontsize=7)
            else:
                ax.text(0.5, 0.5, r.iloc[0]["status"] if len(r) else "not in manifest", ha="center", fontsize=7)
                ax.set_title(m, fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.suptitle("green: face box | yellow dashed: 1.3x square | red: crop window", fontsize=9, y=0.995)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def failure_sheet(store: FaceCropStore, root: str | Path, out_png: str | Path, n: int = 12) -> Path | None:
    root, meta = Path(root), store.meta
    failed = meta[(meta["status"] != "ok") & (meta["status"] != "read_error")]
    failed = failed.sort_values(["role", "target_id", "frame_index"]).drop_duplicates("rel_path", keep="first") \
        if len(failed) > n else failed
    failed = failed.head(n)
    if failed.empty:
        return None
    ncol = min(4, len(failed))
    nrow = int(np.ceil(len(failed) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow), squeeze=False)
    for ax, r in zip(axes.ravel(), failed.to_dict("records")):
        ax.imshow(_frame(root, r["rel_path"], int(r["frame_index"])))
        ax.set_title(f"{r['method']} {r['target_id']} f{int(r['frame_index'])}\n{r['status']}", fontsize=7)
    for k, ax in enumerate(axes.ravel()):
        ax.set_xticks([])
        ax.set_yticks([])
        if k >= len(failed):
            ax.axis("off")
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png
