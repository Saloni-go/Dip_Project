#!/usr/bin/env python
"""Qualitative figure for Section II.16: where in the face the frame-to-frame change happens, real vs fakes.

    python scripts/temporal_flicker_figure.py --temporal-dir <outputs/main50/temporal50> --root data/FaceForensics \
        --out reports/figures/main50/temporal_flicker.png [--target ID] [--clip K]

Selection rule (no cherry-picking): the first target id (sorted) with usable fakes for all four methods, and its
middle clip (clip n_clips // 2). For the original and each fake, using the clip's shared crop window:
  column 1  middle frame of the clip (224 crop)
  column 2  mean over the clip of |HP_Cr(t) - HP_Cr(t-1)|  (Cr texture flicker; Talib high-pass kernel)
  column 3  mean over the clip of |Y(t) - warp(Y(t-1))|     (change not explained by optical-flow motion)
Colour scales are shared within a column. Dashed squares: face core (inner) and the control ring.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.faces.geometry import CropBox, extract_crop  # noqa: E402
from ffpp_dip.temporal.features import _flow_warp, highpass, ycrcb  # noqa: E402
from ffpp_dip.video.reader import iter_frames_at  # noqa: E402
from ffpp_dip.viz.style import INK_2, LABELS, SEQUENTIAL, apply_style, save  # noqa: E402

ORDER = ["original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def clip_maps(path: Path, box: CropBox, start: int, L: int):
    crops = [None] * L
    for fi, bgr in iter_frames_at(path, range(start, start + L)):
        crops[fi - start] = extract_crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), box, 224, "auto")[0]
    ycc = [ycrcb(c) for c in crops]
    hp = np.stack([highpass(x[..., 1]) for x in ycc])
    hp_flicker = np.abs(np.diff(hp, axis=0)).mean(axis=0)
    warp = []
    for t in range(1, L):
        prev, nxt = ycc[t - 1][..., 0], ycc[t][..., 0]
        _, mp = _flow_warp(prev.astype(np.uint8), nxt.astype(np.uint8))
        warp.append(np.abs(nxt - cv2.remap(prev, mp, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)))
    return crops[L // 2], hp_flicker, np.mean(warp, axis=0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--temporal-dir", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target")
    ap.add_argument("--clip", type=int)
    ap.add_argument("--clip-length", type=int, default=8)
    a = ap.parse_args(argv)
    tdir = Path(a.temporal_dir).expanduser()
    f = pd.read_parquet(tdir / "features.parquet")
    clips = pd.read_csv(tdir / "clips.csv", dtype={"target_id": str})
    f["category"] = np.where(f["role"] == "original", "original", f["method"])
    full = f.groupby("target_id")["category"].apply(set)
    target = a.target or sorted(t for t, s in full.items() if set(ORDER) <= s)[0]
    k = a.clip if a.clip is not None else int(clips[clips["target_id"] == target]["clip"].max() + 1) // 2
    c = clips[(clips["target_id"] == target) & (clips["clip"] == k)].iloc[0]
    box = CropBox(int(c["crop_x0"]), int(c["crop_y0"]), int(c["crop_side"]), float(c["crop_side"]))
    rows = f[(f["target_id"] == target) & (f["clip"] == k)].set_index("category")
    res = {cat: clip_maps(Path(a.root) / rows.loc[cat, "rel_path"], box, int(c["clip_start"]), a.clip_length)
           for cat in ORDER if cat in rows.index}
    v2 = np.percentile(np.concatenate([r[1].ravel() for r in res.values()]), 99.5)
    v3 = np.percentile(np.concatenate([r[2].ravel() for r in res.values()]), 99.5)

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    apply_style()
    fig, axes = plt.subplots(len(res), 3, figsize=(7.2, 2.35 * len(res)), squeeze=False)
    for i, (cat, (frame, hpf, wr)) in enumerate(res.items()):
        r = rows.loc[cat]
        for j, (img, kw, title) in enumerate((
                (frame, {}, "middle frame of the clip"),
                (hpf, dict(cmap=SEQUENTIAL, vmin=0, vmax=v2), "Cr texture flicker |dHP_Cr|"),
                (wr, dict(cmap=SEQUENTIAL, vmin=0, vmax=v3), "change after motion compensation"))):
            ax = axes[i, j]
            ax.imshow(img, **kw)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if i == 0:
                ax.set_title(title, fontsize=8.5)
            if j > 0:
                for frac, ls in ((0.5, "--"), (0.6, ":"), (0.9, ":")):
                    h = 224 * frac
                    ax.add_patch(Rectangle((112 - h / 2, 112 - h / 2), h, h, fill=False, ec="white", lw=0.8, ls=ls))
        axes[i, 0].set_ylabel(LABELS[cat], fontsize=9, fontweight="bold")
        axes[i, 1].set_xlabel(f"core {r['tp_hpdiff_Cr_inner']:.2f}", fontsize=7.5, color=INK_2)
        axes[i, 2].set_xlabel(f"core {r['tp_warp_Y_inner']:.2f} / ring {r['tp_warp_Y_band']:.2f}", fontsize=7.5,
                              color=INK_2)
    fig.suptitle(f"Target {target}, clip {k} (frames {int(c['clip_start'])}-{int(c['clip_start']) + a.clip_length - 1}; "
                 "same crop window for all rows)", fontsize=8.5, color=INK_2)
    fig.tight_layout()
    save(fig, a.out)
    print(f"target {target} clip {k} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
