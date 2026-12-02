#!/usr/bin/env python
"""Number of independent findings behind the supported-feature counts (report Section II.15).

    python scripts/independent_findings.py --effects <run>/effects.parquet \
        --branch wavelet=<dir> --branch spatial=<dir> --branch resampling=<dir> --branch colour=<dir> \
        --out <dir> [--label main50_grid16]

Each --branch dir holds that branch's features.parquet. Writes summary.csv (per level x method: supported,
clusters at |rho| 0.5 / 0.7 / 0.8 / 0.9, M_eff), family_clusters.csv (per level x method x family, rho 0.8)
and clusters.csv (rho 0.8 clusters with representative feature and members).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.evaluation.independence import analyze_one, frame_differences, video_differences  # noqa: E402

IDS = ["sample_id", "match_key", "role", "method", "compression"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--effects", required=True)
    ap.add_argument("--branch", action="append", required=True, help="family=directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--unit", choices=["frame", "video"], default="frame",
                    help="correlate matched-frame differences (default) or per-video mean differences")
    a = ap.parse_args(argv)
    t0 = time.time()
    eff = pd.read_parquet(a.effects)
    eff = eff[eff["supported"].astype(bool)]
    family_of = dict(zip(eff["feature"], eff["family"].astype(str)))
    need = sorted(set(eff["feature"]))
    wide = None
    for spec in a.branch:
        fam, d = spec.split("=", 1)
        cols = pd.read_parquet(Path(d) / "features.parquet", columns=None).columns
        use = [c for c in need if c in cols]
        part = pd.read_parquet(Path(d) / "features.parquet", columns=(IDS if wide is None else ["sample_id"]) + use)
        wide = part if wide is None else wide.merge(part, on="sample_id", how="inner", validate="one_to_one")
        print(f"{fam}: {len(use)} supported columns from {d}")
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    summ, fam_rows, clus = [], [], []
    for (lv, m), g in eff.groupby(["compression", "method"], observed=True):
        feats = [f for f in g["feature"].unique() if f in wide.columns]
        if not feats:
            continue
        diffs = frame_differences(wide, feats, str(m), str(lv))
        if a.unit == "video":
            diffs = video_differences(diffs)
        res, cl = analyze_one(diffs, g, family_of)
        summ.append({"label": a.label, "unit": a.unit, "level": lv, "method": m, "n_rows": len(diffs), **res})
        clus.append(cl.assign(label=a.label, level=lv, method=m))
        for fam, gf in g.groupby("family", observed=True):
            ff = [f for f in gf["feature"].unique() if f in diffs.columns]
            if ff:
                r2, _ = analyze_one(diffs[ff], gf, family_of, thresholds=(0.8,))
                fam_rows.append({"label": a.label, "level": lv, "method": m, "family": fam,
                                 "n_supported": r2["n_supported"], "clusters_rho80": r2["clusters_rho80"],
                                 "meff": r2["meff"]})
        print(f"{lv} {m}: {res['n_supported']} supported -> {res['clusters_rho80']} clusters (rho 0.8), "
              f"M_eff {res['meff']:.0f}")
    s = pd.DataFrame(summ)
    s.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(out / "family_clusters.csv", index=False)
    pd.concat(clus, ignore_index=True).to_csv(out / "clusters.csv", index=False)
    tot = s.groupby("level")[["n_supported", "clusters_rho50", "clusters_rho70", "clusters_rho80", "clusters_rho90",
                              "meff"]].sum().round(0)
    print(tot.to_string())
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
