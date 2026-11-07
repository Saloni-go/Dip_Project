"""Tiny synthetic FaceForensics++-like trees for tests and demos.

Every frame carries its own index as a 10-bit block barcode in the top rows,
so a test can decode a frame and prove the reader returned exactly the
requested frame index (robust to mp4v compression).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .dataset.layout import COMPRESSION_ALIASES, ORIGINAL_LABEL, VIDEOS_DIRNAME, category_base

BAR_BITS = 10
DEFAULT_SIZE = (160, 96)  # (width, height)

# Expected pairs (like dataset/splits/*.json): (a, b) -> a_b and b_a
DEFAULT_EXPECTED_PAIRS = [["000", "001"], ["002", "003"], ["004", "005"]]

# compression -> category -> {stem: options}; options: n_frames, size, corrupt in {random, truncated, empty}
DEFAULT_SPEC = {
    "c0": {
        ORIGINAL_LABEL: {"000": {}, "001": {}, "002": {}, "004": {"corrupt": "random"}, "005": {}},  # 003 missing
        "Deepfakes": {
            "000_001": {}, "000_002": {},          # duplicate target 000
            "001_000": {"n_frames": 36},           # frame-count mismatch vs original 001 (40)
            "002_003": {}, "003_002": {},          # 003_002 is an orphan (original 003 missing)
            "004_005": {},                         # original 004 is corrupt; 005_004 missing
        },
        "FaceSwap": {"000_001": {}, "001_000": {}, "002_003": {"size": (128, 96)}, "005_004": {}},
        "Face2Face": {"000_001": {"corrupt": "truncated"}, "001_000": {}, "005_004": {}},
        # NeuralTextures directory intentionally absent
    }
}
DEFAULT_EXTRA_FILES = {"c0": {ORIGINAL_LABEL: {"notes.txt": b"not a video", "abc.mp4": b"\x00" * 64}}}


def encode_index_frame(index: int, size=DEFAULT_SIZE, tint: int = 0) -> np.ndarray:
    w, h = size
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    img = np.empty((h, w, 3), np.uint8)
    img[..., 0] = (60 + 100 * x + 0 * y).astype(np.uint8)
    img[..., 1] = (60 + 100 * y + 0 * x).astype(np.uint8)
    img[..., 2] = np.uint8((80 + tint) % 256)
    bw, bh = w // BAR_BITS, max(8, h // 6)
    for b in range(BAR_BITS):
        img[:bh, b * bw:(b + 1) * bw] = 255 if (index >> b) & 1 else 0
    return img


def decode_index_frame(frame: np.ndarray) -> int:
    h, w = frame.shape[:2]
    bw, bh = w // BAR_BITS, max(8, h // 6)
    value = 0
    for b in range(BAR_BITS):
        block = frame[bh // 4: 3 * bh // 4, b * bw + bw // 4: b * bw + 3 * bw // 4]
        value |= int(block.mean() > 127) << b
    return value


def write_video(path: str | Path, n_frames: int, fps: float = 25.0, size=DEFAULT_SIZE, tint: int = 0,
                fourcc: str = "mp4v") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter could not open {path} with fourcc {fourcc}")
    try:
        for i in range(n_frames):
            writer.write(encode_index_frame(i, size, tint))
    finally:
        writer.release()
    return path


def write_corrupt_video(path: str | Path, kind: str, n_frames: int = 40, fps: float = 25.0, size=DEFAULT_SIZE,
                        seed: int = 0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "random":
        path.write_bytes(np.random.default_rng(seed).integers(0, 256, 4096, dtype=np.uint8).tobytes())
    elif kind == "empty":
        path.write_bytes(b"")
    elif kind == "truncated":  # mp4v from OpenCV writes the moov atom last -> cutting the file breaks it
        write_video(path, n_frames, fps, size)
        data = path.read_bytes()
        path.write_bytes(data[: len(data) * 2 // 5])
    else:
        raise ValueError(kind)
    return path


SKIN_BGR = (140, 172, 224)  # drawn "face" colour (RGB 224,172,140)


def _face_track(i: int, n: int, size) -> tuple[int, int, int, int]:
    """Ellipse centre/radii; the face sweeps close to the left/right borders (exercises crop shifting)."""
    w, h = size
    return int(w * 0.5 + 0.35 * w * np.sin(2 * np.pi * i / max(n, 1))), int(h * 0.62), w // 10, h // 6


def drawn_face_frame(index: int, n_frames: int, size=(320, 240), face: bool = True, variant: int = 0) -> np.ndarray:
    img = encode_index_frame(index, size, tint=0)
    if face:
        cx, cy, rx, ry = _face_track(index, n_frames, size)
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (SKIN_BGR[0], SKIN_BGR[1] - 6 * variant, SKIN_BGR[2]), -1)
        for ex in (cx - rx // 2, cx + rx // 2):
            cv2.circle(img, (ex, cy - ry // 4), max(2, rx // 6), (40, 40, 40), -1)
    return img


_ASTRONAUT = None


def astronaut_frame(index: int, n_frames: int, size=(640, 480), face: bool = True, variant: int = 0) -> np.ndarray:
    """Real face (skimage.data.astronaut, public domain NASA photo) pasted into the barcode canvas.
    variant=1 blurs and tints the pasted face, a crude stand-in for a manipulated frame."""
    global _ASTRONAUT
    img = encode_index_frame(index, size, tint=0)
    if not face:
        return img
    if _ASTRONAUT is None:
        from skimage import data
        _ASTRONAUT = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    w, h = size
    side = int(min(w, h) * 0.6)
    patch = cv2.resize(_ASTRONAUT, (side, side), interpolation=cv2.INTER_AREA)
    if variant:
        patch = cv2.GaussianBlur(patch, (5, 5), 1.2)
        patch = cv2.add(patch, np.full_like(patch, 6))
    x0 = int((w - side) * (0.5 + 0.45 * np.sin(2 * np.pi * index / max(n_frames, 1))))
    y0 = h - side - 4
    img[y0:y0 + side, x0:x0 + side] = patch
    return img


FACE_RENDERERS = {"drawn": (drawn_face_frame, (320, 240)), "astronaut": (astronaut_frame, (640, 480))}


def write_face_video(path: str | Path, n_frames: int, kind: str = "drawn", fps: float = 25.0, size=None,
                     missing=(), variant: int = 0, fourcc: str = "mp4v") -> Path:
    render, default_size = FACE_RENDERERS[kind]
    size = tuple(size or default_size)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter could not open {path}")
    missing = set(missing)
    try:
        for i in range(n_frames):
            writer.write(render(i, n_frames, size, face=i not in missing, variant=variant))
    finally:
        writer.release()
    return path


def face_spec(kind: str = "drawn", methods=("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")) -> dict:
    """Original 000 always shows a face; original 001 has no face in frames 4-11."""
    f = {"face": kind}
    return {"c0": {ORIGINAL_LABEL: {"000": f, "001": {**f, "face_missing": list(range(4, 12))}},
                   **{m: {"000_001": f, "001_000": f} for m in methods}}}


def make_synthetic_ffpp(root: str | Path, spec: dict = DEFAULT_SPEC, extra_files: dict = DEFAULT_EXTRA_FILES,
                        n_frames: int = 40, fps: float = 25.0, size=DEFAULT_SIZE) -> list[Path]:
    """Write a synthetic FF++ tree under root (compression dir uses the first alias, e.g. 'raw')."""
    root = Path(root)
    written = []
    for comp, categories in spec.items():
        comp_dir = COMPRESSION_ALIASES[comp][0]
        for cat, videos in categories.items():
            vdir = category_base(root, cat) / comp_dir / VIDEOS_DIRNAME
            for k, (stem, opt) in enumerate(sorted(videos.items())):
                path = vdir / f"{stem}.mp4"
                if opt.get("face"):
                    written.append(write_face_video(path, opt.get("n_frames", n_frames), opt["face"], fps,
                                                    opt.get("size"), opt.get("face_missing", ()),
                                                    variant=0 if cat == ORIGINAL_LABEL else 1))
                elif opt.get("corrupt"):
                    written.append(write_corrupt_video(path, opt["corrupt"], opt.get("n_frames", n_frames), fps,
                                                       tuple(opt.get("size", size)), seed=k))
                else:
                    written.append(write_video(path, opt.get("n_frames", n_frames), fps, tuple(opt.get("size", size)),
                                               tint=17 * k + (0 if cat == ORIGINAL_LABEL else 40)))
    for comp, categories in (extra_files or {}).items():
        comp_dir = COMPRESSION_ALIASES[comp][0]
        for cat, entries in categories.items():
            vdir = category_base(root, cat) / comp_dir / VIDEOS_DIRNAME
            vdir.mkdir(parents=True, exist_ok=True)
            for name, payload in entries.items():
                (vdir / name).write_bytes(payload)
                written.append(vdir / name)
    return written
