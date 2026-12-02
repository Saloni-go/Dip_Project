"""Evaluation pipeline: integrate -> descriptive -> inference -> multiple testing -> heterogeneity
-> interpretation. Results of one run live in <outputs.dir>/evaluation/runs/<run_name>/.

Restartable: inference is cached per (family, method, compression) in parts/*.parquet together with
a hash of the inference settings and of the input table; finished parts are reused.

Run directory contents:
  config.json, provenance.json      full config, git commit, package versions, sha256 of every input
  descriptive.parquet/.csv          descriptive.py (frame and video level)
  effects.parquet/.csv              one row per (family, feature, method, compression): effect sizes,
                                    CIs, raw p-values, BH/BY q-values, labels (interpret.py)
  heterogeneity_methods.csv         method heterogeneity per (family, feature, compression)
  compression_sensitivity.csv       per (family, feature, method), only with >= 2 compression levels
  feature_summary.csv               per (family, feature, compression) over methods
  shortlist.csv                     top features per family with redundancy groups
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.runner import branch_dir
from ..config import REPO_ROOT
from ..utils.io import atomic_write_df, atomic_write_json, git_state
from .descriptive import descriptive_table
from .heterogeneity import compression_sensitivity, method_heterogeneity, video_differences
from .inference import compare_family
from .integrate import eval_dir, outputs_root, paired_frames, run_integrate, wide_table
from .interpret import compression_flags, feature_summary, label_rows, redundancy_groups
from .multiple import adjust

log = logging.getLogger(__name__)
PACKAGES = ("numpy", "scipy", "pandas", "pyarrow", "statsmodels", "matplotlib", "opencv-python-headless", "opencv",
            "pywavelets", "scikit-image")


def run_dir(cfg: dict) -> Path:
    return eval_dir(cfg) / "runs" / cfg["evaluation"]["run_name"]


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def provenance(cfg: dict) -> dict:
    inputs = {}
    for fam in cfg["evaluation"]["families"]:
        p = branch_dir(cfg, fam) / "features.parquet"
        if p.is_file():
            inputs[fam] = {"path": str(p), "sha256": _sha256(p), "bytes": p.stat().st_size}
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git": git_state(REPO_ROOT), "inputs": inputs,
            "packages": versions, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename}


def _settings_hash(cfg: dict, extra: str) -> str:
    inf = cfg["evaluation"]["inference"]
    return hashlib.sha256((json.dumps(inf, sort_keys=True) + extra).encode()).hexdigest()[:16]


def run_evaluation(cfg: dict, force_integrate: bool = False) -> dict:
    ev = cfg["evaluation"]
    rd = run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cfg, rd / "config.json")
    prov = provenance(cfg)
    atomic_write_json(prov, rd / "provenance.json")
    if force_integrate or not (eval_dir(cfg) / "feature_catalog.csv").is_file():
        run_integrate(cfg)
    inf = ev["inference"]
    desc_parts, eff_parts, het_parts = [], [], []
    D_all: dict[tuple[str, str, str], pd.DataFrame] = {}
    for fam in ev["families"]:
        p = eval_dir(cfg) / "features_long" / f"{fam}.parquet"
        if not p.is_file():
            continue
        wide, feats = wide_table(cfg, fam)
        log.info("evaluation %s: %d crops, %d features", fam, len(wide), len(feats))
        desc_parts.append(descriptive_table(wide, feats, fam))
        input_hash = prov["inputs"].get(fam, {}).get("sha256", "")
        for comp in sorted(wide["compression"].dropna().unique()):
            methods = sorted(wide.loc[(wide["role"] == "manipulated") & (wide["compression"] == comp), "method"].dropna().unique())
            fam_eff = []
            for m in methods:
                paired = paired_frames(wide, feats, m, comp)
                D_all[(fam, m, comp)] = video_differences(paired, feats)
                part = rd / "parts" / f"{fam}__{m}__{comp}.parquet"
                h = _settings_hash(cfg, input_hash + m + comp)
                if part.is_file() and set(pd.read_parquet(part, columns=["settings_hash"])["settings_hash"]) == {h}:
                    eff = pd.read_parquet(part)
                else:
                    seed = int(inf["seed"]) + int(hashlib.sha256(f"{fam}{m}{comp}".encode()).hexdigest()[:6], 16)
                    t0 = time.time()
                    eff = compare_family(paired, feats, inf, seed)
                    eff.insert(0, "family", fam)
                    eff.insert(1, "method", m)
                    eff.insert(2, "compression", comp)
                    eff["settings_hash"] = h
                    atomic_write_df(eff, part)
                    log.info("inference %s / %s / %s: %d features, %d video pairs, %.1fs", fam, m, comp, len(eff),
                             int(eff["n_videos"].max()) if "n_videos" in eff else 0, time.time() - t0)
                fam_eff.append(eff)
                eff_parts.append(eff)
            if fam_eff:
                het = method_heterogeneity({m: D_all[(fam, m, comp)] for m in methods}, pd.concat(fam_eff), feats)
                het.insert(0, "family", fam)
                het.insert(1, "compression", comp)
                het_parts.append(het)
    if not eff_parts:
        raise RuntimeError("no branch features found - run the analysis branches first")
    desc = pd.concat(desc_parts, ignore_index=True)
    atomic_write_df(desc, rd / "descriptive.parquet")
    atomic_write_df(desc, rd / "descriptive.csv")

    effects = pd.concat(eff_parts, ignore_index=True)
    mt = ev["multiple_testing"]
    effects = adjust(effects, mt["p_column"], tuple(mt["methods"]), scopes=tuple(mt["scopes"]))
    catalog = pd.read_csv(eval_dir(cfg) / "feature_catalog.csv")
    effects = label_rows(effects, ev["interpretation"]).merge(catalog, on=["family", "feature"], how="left")
    atomic_write_df(effects, rd / "effects.parquet")
    atomic_write_df(effects, rd / "effects.csv")

    het = pd.concat(het_parts, ignore_index=True) if het_parts else pd.DataFrame()
    if len(het):
        sup = effects.groupby(["family", "compression", "feature"], observed=True)["supported"].sum().rename("n_methods_supported")
        het = het.merge(sup.reset_index(), on=["family", "compression", "feature"], how="left")
    atomic_write_df(het, rd / "heterogeneity_methods.csv")

    comp_parts = []
    for fam in effects["family"].unique():
        fe = effects[effects["family"] == fam]
        D = {(m, c): v for (f, m, c), v in D_all.items() if f == fam}
        ct = compression_sensitivity(D, fe, sorted(fe["feature"].unique()))
        if len(ct):
            ct.insert(0, "family", fam)
            comp_parts.append(ct)
    comp_t = compression_flags(pd.concat(comp_parts, ignore_index=True), float(ev["interpretation"]["attenuation_flag"])) \
        if comp_parts else pd.DataFrame()
    atomic_write_df(comp_t, rd / "compression_sensitivity.csv")

    summ = feature_summary(effects)
    atomic_write_df(summ, rd / "feature_summary.csv")
    atomic_write_df(shortlist(cfg, summ), rd / "shortlist.csv")
    result = {"run_dir": str(rd), "n_tests": int(len(effects)),
              "n_supported": int(effects["supported"].sum()),
              "evidence_classes": effects["evidence_class"].value_counts().to_dict()}
    atomic_write_json({**result, "provenance": prov}, rd / "run_summary.json")
    log.info("evaluation run %s: %s", ev["run_name"], result)
    return result


def shortlist(cfg: dict, summary: pd.DataFrame) -> pd.DataFrame:
    """Top features per (family, compression) by max |d_av| with redundancy groups among them
    (Spearman |rho| on real frames >= evaluation.interpretation.redundancy_rho)."""
    k = int(cfg["evaluation"]["interpretation"]["shortlist_k"])
    rho = float(cfg["evaluation"]["interpretation"]["redundancy_rho"])
    parts = []
    for (fam, comp), g in summary.groupby(["family", "compression"], observed=True):
        top = g.sort_values("max_abs_d_av", ascending=False).head(k).copy()
        wide, _ = wide_table(cfg, fam)
        real = wide[(wide["role"] == "original") & (wide["compression"] == comp)][top["feature"].tolist()]
        if len(real) > 2 and len(top) > 1:
            top = top.join(redundancy_groups(real, rho), on="feature")
        top["rank"] = np.arange(1, len(top) + 1)
        parts.append(top)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
