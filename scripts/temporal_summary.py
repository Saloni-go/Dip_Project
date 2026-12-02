#!/usr/bin/env python
"""Summary tables and figure of the temporal analysis (report Section II.16).

    python scripts/temporal_summary.py --eval <evaluation_temporal*/runs/<run>> --comb <combination_temporal*> --out <dir>

Writes key_effects.csv (d_av with CI of the key temporal features and their ring-around-the-face controls,
per method and level), supported.csv, auc.csv (temporal vs clip-mean static features) and key_effects.png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.viz.style import CATEGORY_COLORS, INK_2, MUTED, apply_style, save  # noqa: E402

KEY = [("tp_hpdiff_Cr_inner", "Cr texture flicker, face core"), ("tp_Cb_mean_dabs", "Cb colour flicker, face core"),
       ("tp_Y_mean_dabs", "brightness flicker, face core"), ("tp_warp_Y_inner", "motion-compensated change, core"),
       ("tp_diff_Cr_band", "control: Cr change, ring"), ("tp_warp_Y_band", "control: motion-comp. change, ring")]
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--comb", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    e = pd.read_parquet(Path(a.eval).expanduser() / "effects.parquet")
    sup = (e.groupby(["family", "compression", "method"], observed=True)
           .agg(features=("feature", "size"), video_pairs=("n_videos", "max"), supported=("supported", "sum"),
                by_q05=("q_by_primary", lambda x: int((x < 0.05).sum()))).reset_index())
    sup.to_csv(out / "supported.csv", index=False)
    k = e[e["feature"].isin([f for f, _ in KEY])][["compression", "method", "feature", "d_av_video", "d_av_video_ci_low",
                                                   "d_av_video_ci_high", "paired_auc_frame", "supported"]]
    k.to_csv(out / "key_effects.csv", index=False)
    m = pd.read_csv(Path(a.comb).expanduser() / "metrics.csv")
    w = m[m["within_level"] & (m["model"] == "logreg") & m["feature_set"].isin(["temporal", "tstatic", "all"])]
    w[["task", "test_level", "feature_set", "auc_frame_avgscore", "auc_frame_lo", "auc_frame_hi",
       "auc_video_avgscore"]].to_csv(out / "auc.csv", index=False)
    tr = m[(m["model"] == "logreg") & (m["feature_set"] == "temporal")]
    tr[["task", "train_level", "test_level", "auc_frame_avgscore"]].to_csv(out / "transfer.csv", index=False)

    import matplotlib.pyplot as plt
    apply_style()
    levels = sorted(k["compression"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(4.2 * len(levels) + 1.5, 3.6), sharey=True, squeeze=False)
    for j, lv in enumerate(levels):
        ax = axes[0, j]
        for i, (f, lab) in enumerate(KEY):
            for q, meth in enumerate(METHODS):
                r = k[(k["compression"] == lv) & (k["method"] == meth) & (k["feature"] == f)]
                if not len(r):
                    continue
                r = r.iloc[0]
                y = i + (q - 1.5) * 0.18
                ax.plot([r["d_av_video_ci_low"], r["d_av_video_ci_high"]], [y, y], color=CATEGORY_COLORS[meth], lw=1.4)
                ax.plot(r["d_av_video"], y, "o", ms=4, color=CATEGORY_COLORS[meth],
                        mfc=CATEGORY_COLORS[meth] if r["supported"] else "white", label=meth if (i == 0 and j == 0) else None)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.axhline(3.5, color=MUTED, lw=0.6, ls=":")
        ax.set_yticks(range(len(KEY)))
        ax.set_yticklabels([lab for _, lab in KEY])
        ax.invert_yaxis() if j == 0 else None
        ax.set_title(lv, fontweight="bold")
        ax.set_xlabel("d_av (fake - real, video level)")
        ax.grid(axis="y", visible=False)
    fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.08))
    fig.suptitle("Temporal traces in the face core vs the ring around it (95% CI; filled = supported)",
                 fontsize=9, color=INK_2)
    fig.tight_layout()
    save(fig, out / "key_effects.png")
    pd.set_option("display.width", 250)
    print(sup.to_string(index=False))
    print(k.pivot_table(index=["feature"], columns=["compression", "method"], values="d_av_video").round(2).to_string())
    print(w.pivot_table(index="task", columns=["test_level", "feature_set"], values="auc_frame_avgscore").round(3).to_string())
    print(tr.pivot_table(index=["task", "train_level"], columns="test_level", values="auc_frame_avgscore").round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
