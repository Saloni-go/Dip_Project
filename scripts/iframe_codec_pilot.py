#!/usr/bin/env python3
"""Measure feature drift after controlled intra-only and inter-frame H.264 encoding."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.config import load_config  # noqa: E402
from ffpp_dip.dataset.alignment import check_pair  # noqa: E402
from ffpp_dip.experiments.decoding import probe_frames  # noqa: E402
from ffpp_dip.faces.detectors import build_detector  # noqa: E402
from ffpp_dip.temporal.extract import _rgb_crop, _select_box  # noqa: E402
from ffpp_dip.temporal.features import frame_stats, region_masks, ycrcb  # noqa: E402
from ffpp_dip.utils.io import atomic_write_df  # noqa: E402
from ffpp_dip.video.reader import iter_frames_at  # noqa: E402

N_FRAMES = 96
INDICES = (12, 36, 60, 84)
MODES = {"all_intra": (1, 0), "inter": (N_FRAMES + 1, 2)}
FEATURES = ("Cr_hp", "hh")
ALIGNMENT = {"max_offset": 2, "n_frames": 8, "downscale": 4, "tolerance_db": 0.5, "min_fraction": 0.8}


def encode_modes(source: Path, work: Path, qp: int) -> dict[str, Path]:
    outputs = {mode: work / f"{source.stem}_{mode}.mp4" for mode in MODES}
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-threads", "1", "-i", str(source)]
    for mode, (interval, bframes) in MODES.items():
        cmd += ["-map", "0:v:0", "-an", "-frames:v", str(N_FRAMES), "-fps_mode", "passthrough",
                "-c:v", "libx264", "-threads", "2",
                "-preset", "veryfast", "-pix_fmt", "yuv420p", "-qp", str(qp), "-g", str(interval),
                "-bf", str(bframes), "-x264-params", "scenecut=0:aq-mode=0:ipratio=1:pbratio=1",
                str(outputs[mode])]
    subprocess.run(cmd, check=True)
    frames = {mode: probe_frames(output) for mode, output in outputs.items()}
    for mode, info in frames.items():
        types = info["pict_type"]
        expected = {"I"} if mode == "all_intra" else {"P", "B"}
        if len(types) != N_FRAMES or not set(types.iloc[list(INDICES)]) <= expected:
            raise ValueError(f"Unexpected frame types or length in {outputs[mode].name}.")
    if not frames["all_intra"]["t_pts"].equals(frames["inter"]["t_pts"]):
        raise ValueError(f"Display times differ between encodes of {source.name}.")
    return outputs


def measure(target, source_id, original, fake, encodes, faces, detector) -> list[dict]:
    decoded = {role: dict(iter_frames_at(path, INDICES)) for role, path in (("real", original), ("fake", fake))}
    group = "-".join(sorted((target, source_id)))
    orig_frames = decoded["real"]
    boxes = {}
    for index in INDICES:
        if orig_frames[index].shape != decoded["fake"][index].shape:
            raise ValueError(f"Frame dimensions differ for {target} at {index}.")
        box, _ = _select_box(orig_frames, [index], faces, detector)
        if box is not None:
            boxes[index] = box
    if len(boxes) != len(INDICES):
        raise ValueError(f"Face crop available on {len(boxes)}/{len(INDICES)} frames for {target}.")

    size = int(faces["output_size"])
    inner, band = region_masks(size)
    rows = []
    for role, path in (("real", original), ("fake", fake)):
        frames = {"c0": decoded[role], **{mode: dict(iter_frames_at(output, INDICES))
                                         for mode, output in encodes[path].items()}}
        for index, box in boxes.items():
            values = {}
            for mode, video in frames.items():
                crop = _rgb_crop(video[index], box, size, faces["interpolation"])
                values[mode] = frame_stats(ycrcb(crop), inner, band)
            for feature in FEATURES:
                raw, intra, inter = (values[mode][feature] for mode in ("c0", "all_intra", "inter"))
                rows.append({"split_pair": group, "target_id": target, "role": role, "frame_index": index,
                             "feature": feature, "c0": raw, "all_intra": intra, "inter": inter,
                             "intra_abs_drift": abs(intra - raw), "inter_abs_drift": abs(inter - raw)})
    return rows


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    columns = ["c0", "all_intra", "inter", "intra_abs_drift", "inter_abs_drift"]
    targets = rows.groupby(["feature", "split_pair", "target_id", "role"])[columns].mean()
    by_role = targets.groupby(level=["feature", "split_pair", "role"]).mean()
    gaps = by_role.xs("fake", level="role") - by_role.xs("real", level="role")
    drift = by_role.groupby(level=["feature", "split_pair"])[columns[-2:]].mean()
    summary = drift.groupby(level="feature").mean()
    summary["n_split_pairs"] = drift.groupby(level="feature").size()
    summary["intra_lower_drift_pairs"] = (drift["intra_abs_drift"] < drift["inter_abs_drift"]).groupby(level="feature").sum()
    for mode in ("c0", "all_intra", "inter"):
        summary[f"{mode}_fake_minus_real"] = gaps[mode].groupby(level="feature").mean()
    return summary.reset_index()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, default=REPO / "data/FaceForensics")
    parser.add_argument("--fake-root", type=Path, default=REPO / "data/FaceForensics")
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("TARGET", "SOURCE"))
    parser.add_argument("--out", type=Path, default=REPO / "outputs/iframe_codec_pilot")
    parser.add_argument("--qp", type=int, choices=range(52), default=35, metavar="0-51")
    args = parser.parse_args()
    ids = [video for pair in args.pair for video in pair]
    if len(set(ids)) != len(ids) or any(re.fullmatch(r"\d{3}", video) is None for video in ids):
        parser.error("Each FF++ video ID must have three digits and occur in only one split pair.")
    pairs = [(t, s, args.original_root / f"original_sequences/youtube/raw/videos/{t}.mp4",
              args.fake_root / f"manipulated_sequences/Deepfakes/raw/videos/{t}_{s}.mp4")
             for a, b in args.pair for t, s in ((a, b), (b, a))]
    source_paths = [path for _, _, real, fake in pairs for path in (real, fake)]
    for target, _, real, fake in pairs:
        alignment = check_pair(real, fake, N_FRAMES, N_FRAMES, ALIGNMENT)
        if not alignment["aligned"]:
            raise ValueError(f"c0 alignment check failed for {target}: {alignment}")
    faces = load_config(REPO / "configs/main50.yaml")["faces"]
    cv2.setNumThreads(1)
    detector = build_detector(faces, threads=1)
    rows = []
    with TemporaryDirectory(prefix="ffpp-iframe-") as directory:
        with ThreadPoolExecutor(max_workers=3) as pool:
            work = Path(directory)
            for path in source_paths:
                (work / path.stem).mkdir()
            encodes = dict(zip(source_paths, pool.map(
                lambda path: encode_modes(path, work / path.stem, args.qp), source_paths)))
        total = {mode: sum(p.stat().st_size for parts in encodes.values() for m, p in parts.items() if m == mode)
                 for mode in MODES}
        for target, source, real, fake in pairs:
            rows.extend(measure(target, source, real, fake, encodes, faces, detector))
    data = pd.DataFrame(rows)
    summary = summarise(data).assign(qp=args.qp, n_targets=len(pairs), frames_per_video=len(INDICES),
                                    intra_bytes=total["all_intra"], inter_bytes=total["inter"])
    atomic_write_df(data, args.out / "frame_measurements.csv")
    atomic_write_df(summary, args.out / "summary.csv")
    print(summary.round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
