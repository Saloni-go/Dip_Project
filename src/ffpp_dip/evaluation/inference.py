"""Real-vs-manipulated inference that respects the sampling structure.

Design. For a method m and compression c, every manipulated video (target t) is paired with the
original video t; inside a pair, frames are matched by frame index (same crop window). Frames of a
video are NOT independent, so the unit of inference is the video pair:

  d_tj      = x_fake(t, frame j) - x_real(t, frame j)       frame-level paired differences
  D_t       = mean_j d_tj                                   video-level paired difference (n_videos values)

Primary test (exact, assumption-light): sign-flip permutation test of mean(D_t) = 0. Under H0 the
labels real/fake are exchangeable within each video pair, so every sign pattern of D_t is equally
likely; exact enumeration of all 2^n patterns for n <= exact_max (default 16), otherwise
n_permutations random patterns (p = (1 + #{|T*| >= |T|}) / (1 + B)). Two-sided.
Also reported (video level): Wilcoxon signed-rank (scipy, exact for small n without ties) and paired t.
For reference only: frame-level Wilcoxon that ignores clustering (column p_wilcoxon_frame_naive).

Effect sizes:
  mean_diff_video  mean D_t                        (original units)
  d_z_video        mean D / sd D                   paired standardized mean difference over videos
  g_z_video        d_z * J, J = 1 - 3 / (4 (n-1) - 1)   small-sample (Hedges) correction
  d_av_video       mean D / sqrt((sd_real_v^2 + sd_fake_v^2) / 2)   difference in units of the
                   between-video spread (comparable across features; primary magnitude measure)
  d_z_frame, cohens_d_frame, cliffs_delta_frame    frame-level, descriptive
  auc_frame        P(fake > real) + 0.5 P(=) over all real x fake frame pairs = (cliff + 1) / 2
  paired_auc_frame share of matched frames with fake > real (+0.5 ties)
  wasserstein_frame / _video, *_norm               W1 between the two samples; norm = / sd(real)
  ovl_frame        overlap coefficient of the two frame distributions: sum_k min(p_k, q_k) over a
                   common 50-bin histogram of the pooled range (1 = identical, 0 = disjoint)
  sign_consistency share of videos whose D_t has the sign of mean D
Uncertainty: cluster (video) bootstrap - resample video pairs with replacement, recompute
mean_diff_video, d_av_video and paired_auc_frame; percentile 95% CIs (seeded, n_bootstrap).
Clustering diagnostics: ICC of the frame differences d_tj (one-way ANOVA estimator, videos as
groups), design effect deff = 1 + (m_bar - 1) ICC, effective sample size n_frames / deff.
Optional hierarchical model (inference.mixed_model): d_tj = b0 + u_t + e_tj, u_t ~ N(0, s_u^2)
(statsmodels MixedLM, REML); reports b0, its SE, Wald p and convergence. With few videos the Wald
p-value is anti-conservative - reported as a secondary check only.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ..stats.effects import cliffs_delta, cohens_d

NAN = float("nan")


# --------------------------------------------------------------------------- building blocks
def sign_flip_pvalue(D: np.ndarray, n_perm: int, exact_max: int, rng: np.random.Generator) -> tuple[float, bool]:
    D = np.asarray(D, dtype=np.float64)
    n = len(D)
    if n == 0 or np.allclose(D, 0):
        return 1.0, True
    t_obs = abs(D.mean())
    if n <= exact_max:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
        t = np.abs(signs @ D) / n
        return float(np.mean(t >= t_obs - 1e-12)), True
    signs = rng.choice((-1.0, 1.0), size=(n_perm, n))
    t = np.abs(signs @ D) / n
    return float((1 + np.sum(t >= t_obs - 1e-12)) / (1 + n_perm)), False


def min_achievable_p(n: int) -> float:
    """Smallest two-sided exact sign-flip p-value with n video pairs."""
    return 2.0 / 2 ** n if n > 0 else 1.0


def icc_oneway(values: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """ICC(1) from one-way ANOVA and the mean cluster size (unbalanced: n0 adjustment)."""
    df = pd.DataFrame({"v": values, "g": groups}).dropna()
    k = df["g"].nunique()
    N = len(df)
    if k < 2 or N <= k:
        return NAN, NAN
    gm = df.groupby("g")["v"].agg(["mean", "size"])
    grand = df["v"].mean()
    msb = (gm["size"] * (gm["mean"] - grand) ** 2).sum() / (k - 1)
    msw = ((df["v"] - df["g"].map(gm["mean"])) ** 2).sum() / (N - k)
    n0 = (N - (gm["size"] ** 2).sum() / N) / (k - 1)
    denom = msb + (n0 - 1) * msw
    icc = (msb - msw) / denom if denom > 0 else NAN
    return float(icc), float(gm["size"].mean())


def overlap_coefficient(a: np.ndarray, b: np.ndarray, bins: int = 50) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return NAN
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if hi <= lo:
        return 1.0
    edges = np.linspace(lo, hi, bins + 1)
    p = np.histogram(a, edges)[0] / len(a)
    q = np.histogram(b, edges)[0] / len(b)
    return float(np.minimum(p, q).sum())


def mixed_model(d: np.ndarray, groups: np.ndarray) -> dict:
    try:
        import statsmodels.api as sm
        from statsmodels.regression.mixed_linear_model import MixedLM
    except ImportError:
        return {"mlm_b0": NAN, "mlm_se": NAN, "mlm_p": NAN, "mlm_converged": False}
    keep = np.isfinite(d)
    d, groups = d[keep], groups[keep]
    if len(np.unique(groups)) < 3:
        return {"mlm_b0": NAN, "mlm_se": NAN, "mlm_p": NAN, "mlm_converged": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = MixedLM(d, np.ones((len(d), 1)), groups=groups).fit(reml=True, method="lbfgs")
            return {"mlm_b0": float(res.fe_params[0]), "mlm_se": float(res.bse_fe[0]),
                    "mlm_p": float(res.pvalues[0]), "mlm_converged": bool(res.converged)}
        except Exception:
            return {"mlm_b0": NAN, "mlm_se": NAN, "mlm_p": NAN, "mlm_converged": False}


# --------------------------------------------------------------------------- one feature
def compare_one(real: np.ndarray, fake: np.ndarray, video: np.ndarray, cfg: dict, rng: np.random.Generator,
                boot_idx: dict) -> dict:
    """real, fake: matched frame values; video: video-pair label per frame."""
    keep = np.isfinite(real) & np.isfinite(fake)
    real, fake, video = real[keep], fake[keep], video[keep]
    d = fake - real
    out: dict = {"n_frames": int(len(d))}
    if len(d) < 2:
        return out
    vids, inv = np.unique(video, return_inverse=True)
    n_v = len(vids)
    cnt = np.bincount(inv)
    Rv = np.bincount(inv, real) / cnt
    Fv = np.bincount(inv, fake) / cnt
    D = Fv - Rv
    pos = np.bincount(inv, (d > 0).astype(float))
    ties = np.bincount(inv, (d == 0).astype(float))
    out.update(n_videos=int(n_v), frames_per_video_median=float(np.median(cnt)),
               mean_real=float(real.mean()), mean_fake=float(fake.mean()),
               median_real=float(np.median(real)), median_fake=float(np.median(fake)),
               sd_real_frame=float(real.std(ddof=1)), sd_fake_frame=float(fake.std(ddof=1)),
               mean_diff_frame=float(d.mean()), median_diff_frame=float(np.median(d)))
    sd_d = d.std(ddof=1)
    out["d_z_frame"] = float(d.mean() / sd_d) if sd_d > 0 else NAN
    out["cohens_d_frame"] = cohens_d(fake, real)
    out["cliffs_delta_frame"] = cliffs_delta(fake, real)
    out["auc_frame"] = (out["cliffs_delta_frame"] + 1) / 2 if np.isfinite(out["cliffs_delta_frame"]) else NAN
    out["paired_auc_frame"] = float(((d > 0).sum() + 0.5 * (d == 0).sum()) / len(d))
    sd_r = real.std(ddof=1)
    out["wasserstein_frame"] = float(stats.wasserstein_distance(fake, real))
    out["wasserstein_frame_norm"] = out["wasserstein_frame"] / sd_r if sd_r > 0 else NAN
    out["ovl_frame"] = overlap_coefficient(real, fake, int(cfg["ovl_bins"]))
    # video level
    out["mean_diff_video"] = float(D.mean())
    sd_D = D.std(ddof=1) if n_v > 1 else NAN
    out["sd_diff_video"] = float(sd_D)
    out["d_z_video"] = float(D.mean() / sd_D) if n_v > 1 and sd_D > 0 else NAN
    J = 1 - 3 / (4 * (n_v - 1) - 1) if n_v > 2 else NAN
    out["g_z_video"] = out["d_z_video"] * J
    s_av = np.sqrt((Rv.var(ddof=1) + Fv.var(ddof=1)) / 2) if n_v > 1 else NAN
    out["d_av_video"] = float(D.mean() / s_av) if n_v > 1 and s_av > 0 else NAN
    sd_rv = Rv.std(ddof=1) if n_v > 1 else NAN
    out["wasserstein_video"] = float(stats.wasserstein_distance(Fv, Rv))
    out["wasserstein_video_norm"] = out["wasserstein_video"] / sd_rv if n_v > 1 and sd_rv > 0 else NAN
    out["sign_consistency"] = float(np.mean(np.sign(D) == np.sign(D.mean()))) if D.mean() != 0 else NAN
    # tests
    p_sf, exact = sign_flip_pvalue(D, int(cfg["n_permutations"]), int(cfg["exact_max"]), rng)
    out.update(p_signflip_video=p_sf, signflip_exact=exact, min_achievable_p=min_achievable_p(n_v))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if n_v >= 2 and not np.allclose(D, 0):
            out["p_wilcoxon_video"] = float(stats.wilcoxon(D).pvalue) if n_v >= 3 else NAN
            out["p_ttest_video"] = float(stats.ttest_1samp(D, 0.0).pvalue)
        else:
            out["p_wilcoxon_video"] = out["p_ttest_video"] = 1.0
        out["p_wilcoxon_frame_naive"] = float(stats.wilcoxon(d).pvalue) if not np.allclose(d, 0) else 1.0
    # clustering diagnostics
    icc, m_bar = icc_oneway(d, inv)
    out["icc_diff"] = icc
    out["design_effect"] = 1 + (m_bar - 1) * max(icc, 0.0) if np.isfinite(icc) else NAN
    out["n_eff_frames"] = len(d) / out["design_effect"] if np.isfinite(out["design_effect"]) else NAN
    # cluster bootstrap
    B = boot_idx.get(n_v)
    if B is None:
        B = rng.integers(0, n_v, size=(int(cfg["n_bootstrap"]), n_v))
        boot_idx[n_v] = B
    bD = D[B].mean(axis=1)
    bR, bF = Rv[B], Fv[B]
    with np.errstate(invalid="ignore", divide="ignore"):
        bS = np.sqrt((bR.var(axis=1, ddof=1) + bF.var(axis=1, ddof=1)) / 2)
        bdav = np.where(bS > 0, bD / bS, np.nan)
        bauc = (pos[B].sum(1) + 0.5 * ties[B].sum(1)) / cnt[B].sum(1)
    a = float(cfg["ci_level"])
    lo, hi = 100 * (1 - a) / 2, 100 * (1 + a) / 2
    for name, arr in (("mean_diff_video", bD), ("d_av_video", bdav), ("paired_auc_frame", bauc)):
        out[f"{name}_ci_low"], out[f"{name}_ci_high"] = (float(np.nanpercentile(arr, lo)), float(np.nanpercentile(arr, hi))) \
            if np.isfinite(arr).any() else (NAN, NAN)
    if cfg.get("mixed_model", False):
        out.update(mixed_model(d, inv))
    return out


def compare_family(paired: pd.DataFrame, features: list[str], cfg: dict, seed: int) -> pd.DataFrame:
    """paired: output of integrate.paired_frames for one (method, compression)."""
    rng = np.random.default_rng(seed)
    boot_idx: dict = {}
    video = paired["pair_video"].to_numpy()
    rows = []
    for f in features:
        r = paired[f"{f}__real"].to_numpy(dtype=np.float64)
        k = paired[f"{f}__fake"].to_numpy(dtype=np.float64)
        rows.append({"feature": f, **compare_one(r, k, video, cfg, rng, boot_idx)})
    return pd.DataFrame(rows)
