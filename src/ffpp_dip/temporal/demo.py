"""Single-video inference for the quick c40 Deepfakes baseline."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..combination.data import load_wide
from ..combination.models import fit_model, score
from ..config import REPO_ROOT, load_config
from ..faces.detectors import build_detector
from ..video.meta import opencv_probe
from .extract import _self_video_crops, clip_starts
from .features import clip_features

LOW_SCORE = 0.45
HIGH_SCORE = 0.55


class VideoInputError(ValueError):
    """The submitted file could not be processed as a video."""


class VideoScorer:
    def __init__(self) -> None:
        cfg = load_config(REPO_ROOT / "configs/temporal_quick.yaml",
                          {"combination": {"families": ["tstatic"]}})
        train, families = load_wide(cfg)
        self.features = families["tstatic"]
        labels = train["role"].eq("manipulated").to_numpy()
        self.model, _ = fit_model("logreg", train[self.features].to_numpy(float), labels,
                                  train["group"].to_numpy(), cfg["combination"], cfg["combination"]["seed"])
        self.temporal = cfg["temporal"]
        self.faces = cfg["faces"]
        cv2.setNumThreads(1)
        self.detector = build_detector(self.faces, threads=1)

    def analyze(self, path: Path) -> dict:
        start = perf_counter()
        metadata = opencv_probe(path, decode_check="none")
        n_frames = metadata.get("n_frames_header_cv")
        if not metadata["cv_opened"] or not n_frames:
            raise VideoInputError("Could not read the video. Try another MP4 file.")

        length = self.temporal["clip_length"]
        starts = clip_starts(n_frames, self.temporal["n_clips"], length, self.temporal["margin_frames"])
        crops, _, _ = _self_video_crops(path, starts, length, self.faces, self.detector)
        rows = [
            clip_features(frames, self.temporal["inner_frac"], tuple(self.temporal["band"]), static_only=True)
            for frames in crops.values()
        ]
        value = None
        verdict = "Inconclusive"
        if rows:
            inputs = np.array([[row[name] for name in self.features] for row in rows])
            value = float(score(self.model, inputs).mean())
            if value >= HIGH_SCORE:
                verdict = "Manipulation signal detected"
            elif value <= LOW_SCORE:
                verdict = "Low manipulation signal"
        note = None
        if not len(starts):
            note = f"Use a video with at least {length} frames."
        elif not rows:
            note = "A face could not be scored in the sampled clips."
        elif LOW_SCORE < value < HIGH_SCORE:
            note = "The model score is near the decision threshold."
        return {"verdict": verdict, "score": value, "clips_scored": len(rows), "clips_sampled": len(starts),
                "seconds": round(perf_counter() - start, 2), "note": note}
