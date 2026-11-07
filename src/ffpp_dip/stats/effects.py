"""Effect sizes, distribution distances and tests for real-vs-manipulated comparisons.

Conventions: `real` and `fake` are aligned arrays (row i of both = one matched pair);
differences are fake - real, so a positive effect means "larger in manipulated frames".

  d_z            paired standardized mean difference  mean(d) / sd(d)
  cohens_d       unpaired, pooled sd                   (mean_f - mean_r) / s_pooled
  cliffs_delta   P(fake > real) - P(fake < real) over all cross pairs, in [-1, 1]
  wasserstein    1-D Wasserstein-1 (earth mover's) distance between the two samples
  wasserstein_norm  wasserstein / sd(real), scale free
  p_wilcoxon     Wilcoxon signed-rank test on d (paired, non-parametric)
  p_ttest_paired one-sample t-test of d against 0
  p_ks           two-sample Kolmogorov-Smirnov (distribution shape, unpaired)
  p_mannwhitney  Mann-Whitney U (unpaired location)
  q_*            Benjamini-Hochberg FDR-adjusted p-values within each group
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

MIN_N = 3
NAN = float("nan")


def _finite(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a[np.isfinite(a)]


def cohens_d(fake, real) -> float:
    x, y = _finite(fake), _finite(real)
    if len(x) < 2 or len(y) < 2:
        return NAN
    sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    return float((x.mean() - y.mean()) / sp) if sp > 0 else NAN


def paired_dz(diff) -> float:
    d = _finite(diff)
    if len(d) < 2:
        return NAN
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else NAN


def cliffs_delta(fake, real) -> float:
    x, y = _finite(fake), _finite(real)
    if not len(x) or not len(y):
        return NAN
    u1 = stats.mannwhitneyu(x, y, alternative="two-sided").statistic  # U statistic of x (ties count 1/2)
    return float(2.0 * u1 / (len(x) * len(y)) - 1.0)


def wasserstein(fake, real) -> float:
    x, y = _finite(fake), _finite(real)
    return float(stats.wasserstein_distance(x, y)) if len(x) and len(y) else NAN


def bh_fdr(pvalues) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN entries are ignored and stay NaN)."""
    p = np.asarray(pvalues, dtype=np.float64)
    q = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    pv = p[mask]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0.0, 1.0)
    q[mask] = adj
    return q


def compare_feature(real, fake) -> dict:
    r = np.asarray(real, dtype=np.float64)
    f = np.asarray(fake, dtype=np.float64)
    keep = np.isfinite(r) & np.isfinite(f)
    r, f = r[keep], f[keep]
    d = f - r
    n = len(d)
    out = {"n": n, "mean_real": NAN, "mean_fake": NAN, "std_real": NAN, "std_fake": NAN, "median_real": NAN,
           "median_fake": NAN, "mean_diff": NAN, "median_diff": NAN, "rel_mean_diff": NAN,
           "frac_fake_greater": NAN, "d_z": NAN, "cohens_d": NAN, "cliffs_delta": NAN, "wasserstein": NAN,
           "wasserstein_norm": NAN, "p_wilcoxon": NAN, "p_ttest_paired": NAN, "p_ks": NAN, "p_mannwhitney": NAN}
    if n == 0:
        return out
    sd_r = r.std(ddof=1) if n > 1 else NAN
    out.update(mean_real=r.mean(), mean_fake=f.mean(), std_real=sd_r, std_fake=f.std(ddof=1) if n > 1 else NAN,
               median_real=np.median(r), median_fake=np.median(f), mean_diff=d.mean(), median_diff=np.median(d),
               rel_mean_diff=d.mean() / abs(r.mean()) if r.mean() != 0 else NAN,
               frac_fake_greater=float((d > 0).mean()), d_z=paired_dz(d), cohens_d=cohens_d(f, r),
               cliffs_delta=cliffs_delta(f, r), wasserstein=wasserstein(f, r))
    out["wasserstein_norm"] = out["wasserstein"] / sd_r if sd_r and np.isfinite(sd_r) and sd_r > 0 else NAN
    if n >= MIN_N:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if np.allclose(d, 0):
                out["p_wilcoxon"] = out["p_ttest_paired"] = 1.0
            else:
                out["p_wilcoxon"] = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
                out["p_ttest_paired"] = float(stats.ttest_1samp(d, 0.0).pvalue)
            out["p_ks"] = float(stats.ks_2samp(f, r).pvalue)
            out["p_mannwhitney"] = float(stats.mannwhitneyu(f, r, alternative="two-sided").pvalue)
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def compare_table(paired: pd.DataFrame, features: list[str], group_cols=("method",),
                  fdr_alpha: float = 0.05) -> pd.DataFrame:
    """One row per (group, feature); BH-FDR applied over all features within each group."""
    group_cols = list(group_cols)
    rows = []
    for keys, g in paired.groupby(group_cols, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for feat in features:
            res = compare_feature(g[f"{feat}__real"], g[f"{feat}__fake"])
            rows.append({**dict(zip(group_cols, keys)), "feature": feat, **res})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for p in ("p_wilcoxon", "p_ks"):
        df["q" + p[1:]] = df.groupby(group_cols)[p].transform(lambda s: bh_fdr(s.to_numpy()))
    df["significant"] = df["q_wilcoxon"] < fdr_alpha
    df["abs_d_z"] = df["d_z"].abs()
    df = df.sort_values(group_cols + ["abs_d_z"], ascending=[True] * len(group_cols) + [False])
    df["rank_in_group"] = df.groupby(group_cols).cumcount() + 1
    return df.reset_index(drop=True)
