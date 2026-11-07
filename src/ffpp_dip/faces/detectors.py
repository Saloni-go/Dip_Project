"""Face detectors behind one interface: detect(list of RGB uint8 frames) -> list of detections.

mtcnn      : facenet-pytorch MTCNN (reference detector; requires torch + facenet-pytorch)
color_blob : trivial skin-colour blob finder used ONLY for synthetic tests/demos
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels
    prob: float


class MTCNNDetector:
    name = "mtcnn"

    def __init__(self, device: str = "cpu", min_face_size: int = 20, thresholds=(0.6, 0.7, 0.7),
                 factor: float = 0.709, threads: int | None = None):
        try:
            import torch
            import facenet_pytorch
            from facenet_pytorch import MTCNN
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError("MTCNN needs torch + facenet-pytorch in the dip-ffpp env (see README)") from exc
        if threads:
            torch.set_num_threads(int(threads))
        self._mtcnn = MTCNN(keep_all=True, device=device, min_face_size=min_face_size,
                            thresholds=list(thresholds), factor=factor, post_process=False)
        self.version = f"facenet-pytorch {getattr(facenet_pytorch, '__version__', '?')}, torch {torch.__version__}"

    def detect(self, frames_rgb: list[np.ndarray]) -> list[list[Detection]]:
        if not frames_rgb:
            return []
        same_shape = len({f.shape for f in frames_rgb}) == 1
        if same_shape:
            boxes, probs = self._mtcnn.detect(np.stack(frames_rgb))
        else:
            results = [self._mtcnn.detect(f) for f in frames_rgb]
            boxes, probs = [r[0] for r in results], [r[1] for r in results]
        out = []
        for b, p in zip(boxes, probs):
            if b is None:
                out.append([])
            else:
                out.append([Detection(tuple(float(v) for v in bb), float(pp)) for bb, pp in zip(b, p)
                            if pp is not None])
        return out


class ColorBlobDetector:
    """Bounding box of skin-coloured pixels (synthetic test videos only)."""
    name = "color_blob"
    version = "test-only"

    def __init__(self, min_pixels: int = 50):
        self.min_pixels = min_pixels
        self.calls = 0

    def detect(self, frames_rgb: list[np.ndarray]) -> list[list[Detection]]:
        self.calls += 1
        out = []
        for f in frames_rgb:
            r, g, b = (f[..., i].astype(np.int16) for i in range(3))
            mask = (r > 180) & (g > 100) & (g < 200) & (b < 170)
            ys, xs = np.nonzero(mask)
            if len(xs) < self.min_pixels:
                out.append([])
            else:
                out.append([Detection((float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)), 0.99)])
        return out


def build_detector(fcfg: dict, threads: int | None = None):
    name = fcfg["detector"]
    if name == "mtcnn":
        m = fcfg["mtcnn"]
        return MTCNNDetector(fcfg.get("device", "cpu"), int(m["min_face_size"]), tuple(m["thresholds"]),
                             float(m["factor"]), threads)
    if name == "color_blob":
        return ColorBlobDetector()
    raise ValueError(f"unknown detector {name!r}")


def select_face(dets: list[Detection], min_confidence: float, select: str = "largest"):
    """Pick one face among confident detections; returns (detection or None, n_confident, n_total)."""
    good = [d for d in dets if d.prob >= min_confidence]
    if not good:
        return None, 0, len(dets)
    if select == "largest":
        key = lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1])  # noqa: E731
    elif select == "most_confident":
        key = lambda d: d.prob  # noqa: E731
    else:
        raise ValueError(f"unknown face selection {select!r}")
    return max(good, key=key), len(good), len(dets)
