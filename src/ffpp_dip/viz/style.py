"""One visual system for every branch's figures.

Category colours are assigned in a fixed order and follow the entity (Real is always
blue, Deepfakes always orange, ...), never its rank. The 5-slot palette passed the
palette validator (lightness band, chroma floor, CVD separation, normal-vision floor);
three slots are below 3:1 contrast on the surface, so every multi-series figure carries
a legend and text labels. Sequential = one blue hue light->dark; diverging = blue <->
neutral grey <-> red for signed differences (fake - real).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

CATEGORY_ORDER = ["original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "DeepFakeDetection"]
CATEGORY_COLORS = {"original": "#2a78d6", "Deepfakes": "#eb6834", "Face2Face": "#1baf7a",
                   "FaceSwap": "#eda100", "NeuralTextures": "#e87ba4",
                   "DeepFakeDetection": "#7d5bc4"}
LABELS = {"original": "Real", "Deepfakes": "Deepfakes", "Face2Face": "Face2Face", "FaceSwap": "FaceSwap",
          "NeuralTextures": "NeuralTextures", "DeepFakeDetection": "DFD (Google)"}
SHORT = {"original": "Real", "Deepfakes": "DF", "Face2Face": "F2F", "FaceSwap": "FS", "NeuralTextures": "NT",
         "DeepFakeDetection": "DFD"}

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#256abf", "#86b6ef", "#f0efec", "#ec8b8a", "#e34948"])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10, "axes.titlecolor": INK, "legend.frameon": False,
        "lines.linewidth": 2.0, "savefig.dpi": 150, "image.interpolation": "nearest",
    })


def ordered_categories(present) -> list[str]:
    present = set(present)
    return [c for c in CATEGORY_ORDER if c in present]


def save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
