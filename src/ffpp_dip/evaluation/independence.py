"""How many independent findings are behind the counts of supported features?

Features within a family (and some across families) are strongly correlated, so 1,742 supported
real-vs-fake differences are far fewer independent findings. For every (compression, method), the
supported features' matched-frame differences (fake frame - its own original frame) are correlated
(Spearman), and two summaries are computed:

  clusters   average-linkage hierarchical clustering on 1 - |rho|, cut so that features within a cluster
             have on average |rho| >= threshold (0.8 primary; 0.5 / 0.7 / 0.9 as sensitivity). One
             representative per cluster: the member with the largest |d_av|.
  M_eff      effective number of independent tests from the eigenvalues l of the correlation matrix,
             Galwey (2009, Genet. Epidemiol. 33): (sum sqrt(l))^2 / sum l - equal to M for M independent
             features and 1 for one feature repeated; it changes smoothly with the eigenvalues (the Li-Ji
             formula jumps at integer eigenvalues: l = 3.98 counts 1.98, l = 4.00 counts 1).

Unit: matched-frame differences (primary) or per-video mean differences. Frame-to-frame noise lowers the
correlations, so frame-level counts are upper bounds; video means remove that noise but rest on 32-50 video
pairs (M_eff is then capped by the number of pairs, clusters are not).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

THRESHOLDS = (0.5, 0.7, 0.8, 0.9)


def spearman(diffs: pd.DataFrame) -> np.ndarray:
    """Spearman rho between columns; NaN filled by the column median, constant columns -> rho 0."""
    x = diffs.apply(lambda c: c.fillna(c.median())).rank().to_numpy(float)
    x = x - x.mean(axis=0)
    sd = np.sqrt((x ** 2).sum(axis=0))
    ok = sd > 0
    z = np.zeros_like(x)
    z[:, ok] = x[:, ok] / sd[ok]
    r = z.T @ z
    np.fill_diagonal(r, 1.0)
    return np.clip(r, -1.0, 1.0)


def spearman_abs(diffs: pd.DataFrame) -> np.ndarray:
    """|Spearman rho| (for clustering; the eigenvalues for M_eff need the signed matrix)."""
    return np.abs(spearman(diffs))


def meff_galwey(corr: np.ndarray) -> float:
    if corr.shape[0] == 0:
        return 0.0
    lam = np.clip(np.linalg.eigvalsh(corr), 0.0, None)
    return float(np.sqrt(lam).sum() ** 2 / lam.sum())


def cluster_labels(abs_corr: np.ndarray, threshold: float) -> np.ndarray:
    n = abs_corr.shape[0]
    if n <= 1:
        return np.ones(n, dtype=int)
    d = squareform(1.0 - abs_corr, checks=False)
    return fcluster(linkage(d, method="average"), t=1.0 - threshold, criterion="distance")


def analyze_one(diffs: pd.DataFrame, effects: pd.DataFrame, family_of: dict[str, str],
                thresholds=THRESHOLDS, primary: float = 0.8) -> tuple[dict, pd.DataFrame]:
    """diffs: frames x supported features. effects: rows of those features (feature, d_av_video)."""
    feats = list(diffs.columns)
    signed = spearman(diffs)
    r = np.abs(signed)
    out = {"n_supported": len(feats), "meff": meff_galwey(signed)}
    if len(feats) > 1:
        iu = np.triu_indices(len(feats), 1)
        out["median_abs_rho"] = float(np.median(r[iu]))
    labels = {}
    for t in thresholds:
        labels[t] = cluster_labels(r, t)
        out[f"clusters_rho{int(t * 100)}"] = int(len(set(labels[t])))
    lab = labels[primary]
    d = effects.set_index("feature")["d_av_video"].reindex(feats)
    rows = []
    for c in sorted(set(lab)):
        members = [f for f, k in zip(feats, lab) if k == c]
        rep = max(members, key=lambda f: abs(d.get(f, 0.0)) if pd.notna(d.get(f)) else -1)
        fams = sorted({family_of.get(f, "?") for f in members})
        rows.append({"cluster": int(c), "n_features": len(members), "families": "+".join(fams),
                     "representative": rep, "representative_d_av": float(d.get(rep, np.nan)),
                     "members": ";".join(members)})
    clusters = pd.DataFrame(rows).sort_values("representative_d_av", key=lambda s: -s.abs()).reset_index(drop=True)
    out["clusters_multi_family"] = int((clusters["families"].str.contains(r"\+")).sum()) if len(clusters) else 0
    return out, clusters


def frame_differences(wide: pd.DataFrame, features: list[str], method: str, compression: str) -> pd.DataFrame:
    """fake - real for every matched frame (match_key) of one method and level."""
    w = wide[wide["compression"] == compression]
    real = w[w["role"] == "original"].drop_duplicates("match_key").set_index("match_key")[features]
    fake = w[(w["role"] != "original") & (w["method"] == method)].drop_duplicates("match_key").set_index("match_key")[features]
    idx = fake.index.intersection(real.index)
    return fake.loc[idx] - real.loc[idx]


def video_differences(frame_diffs: pd.DataFrame) -> pd.DataFrame:
    """Mean of the matched-frame differences per target video (match_key = <level>/<target>/<frame>)."""
    target = frame_diffs.index.to_series().str.rsplit("/", n=1).str[0]
    return frame_diffs.groupby(target.to_numpy()).mean()
