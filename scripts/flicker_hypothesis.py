#!/usr/bin/env python3
"""Test whether matched Deepfakes flicker at c40 and whether c40 attenuates the c23 gap."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.analysis.runner import branch_dir  # noqa: E402
from ffpp_dip.combination.data import pair_groups  # noqa: E402
from ffpp_dip.config import load_config  # noqa: E402
from ffpp_dip.evaluation.inference import sign_flip_pvalue  # noqa: E402
from ffpp_dip.evaluation.multiple import holm  # noqa: E402
from ffpp_dip.utils.io import atomic_write_df  # noqa: E402

FEATURE = "tp_Y_mean_dabs"
LEVELS = ("c23", "c40")


def matched_clips(features: pd.DataFrame) -> pd.DataFrame:
    data = features[features["compression"].isin(LEVELS) &
                    features["method"].isin(["original", "Deepfakes"])].copy()
    data["group"] = pair_groups(data)
    keys = ["compression", "match_key"]
    real = data.loc[data["role"].eq("original"), [*keys, FEATURE]].rename(columns={FEATURE: "real"})
    fake = data.loc[data["role"].eq("manipulated"), [*keys, "group", "target_id", "clip_start", FEATURE]]
    pairs = fake.rename(columns={FEATURE: "fake"}).merge(real, on=keys, validate="one_to_one")
    aligned = pairs.pivot(index=["group", "target_id", "clip_start"], columns="compression",
                          values=["real", "fake"])
    required = pd.MultiIndex.from_product([["real", "fake"], LEVELS], names=aligned.columns.names)
    aligned = aligned.reindex(columns=required).dropna()
    if aligned.empty:
        raise ValueError("No complete real/fake clips shared by c23 and c40.")
    return aligned


def test_hypotheses(aligned: pd.DataFrame, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    gaps = aligned["fake"] - aligned["real"]
    targets = gaps.groupby(level=["group", "target_id"]).mean()
    groups = targets.groupby(level="group").mean().rename(columns=lambda c: f"{c}_gap")
    groups["gap_reduction"] = groups["c23_gap"] - groups["c40_gap"]
    rng = np.random.default_rng(seed)
    rows = []
    for name in ("c40_gap", "gap_reduction"):
        values = groups[name].to_numpy()
        boot = rng.choice(values, size=(5000, len(values)), replace=True).mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        p, exact = sign_flip_pvalue(values, 10000, 16, rng)
        rows.append({"hypothesis": name, "n_groups": len(values), "n_targets": len(targets),
                     "n_matched_clips_per_level": len(aligned), "positive_groups": int((values > 0).sum()),
                     "mean": float(values.mean()), "ci_low": lo, "ci_high": hi, "p": p, "exact": exact})
    summary = pd.DataFrame(rows)
    summary["p_holm"] = holm(summary["p"].to_numpy())
    return summary, groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO / "configs/flicker_holdout.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    branch = branch_dir(cfg, "temporal")
    data = pd.read_parquet(branch / "features.parquet")
    aligned = matched_clips(data)
    summary, groups = test_hypotheses(aligned)
    atomic_write_df(summary, branch / "flicker_hypothesis.csv")
    atomic_write_df(groups.reset_index(), branch / "flicker_split_pairs.csv")
    print(summary.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
