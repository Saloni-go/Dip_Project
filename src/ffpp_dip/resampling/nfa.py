"""Local correlation maxima, Number of False Alarms and JPEG-distance handling (paper Sec. III-A, III-C).

variant="paper" (default) - paper Eq. 16-20 and Alg. 1:
    Tested distances  C = [[r+1, N1-r-1]]                               (Sec. III-A)
    k(d) = #{ i : rho(P_i, d) = max N_r(P_i, d) },  N_r(P_i, d) = {rho(P_i, d') : d' in [[d-r, d+r]]}   (Eq. 16)
           (a tie with a neighbour counts as a maximum, as "=" in Eq. 16 / Alg. 1 line 13)
    H0: k(d) ~ Binomial(#P, 1/(2r+1))                                  (Eq. 19)
    NFA(d) = #C * B(k(d), #P, 1/(2r+1)),  B(k, n, p) = sum_{i=k}^{n} C(n,i) p^i (1-p)^(n-i)   (Eq. 20)
    NFA(d) for d outside the tested set is reported as #C (never significant).
    With JPEG handling (Sec. III-C), E = JPEG distances {k N1 / 8, k = 1..7} are removed from C and
    from the validation windows; the window of d is then the r nearest non-excluded distances on
    each side (so its size stays 2r+1 and p = 1/(2r+1) remains exact), and #C counts the
    remaining tested distances. Afterwards distances within +-3 of k N1/8 are suppressed
    ("we empirically suppress the distances ... no further than 3 components"): their NFA is set
    to #C. (The paper applies this to distances already below epsilon; setting it for all of them
    gives identical detections for every epsilon.) For non-integer k N1/8, E holds the integer
    distances with |d - k N1/8| <= 0.5 (paper does not say; documented ambiguity).

variant="official_code" - behaviour of the reference implementation (src/ird.py), offered for
cross-checking only:
    maxima must be strictly larger than the r valid neighbours on each side; tail P(X > k)
    (scipy binom.sf(k, ...)); NFA multiplier = number of computed distances; JPEG distances are the
    multiples of N1/16 and are removed per patch by nullifying the 3 local-minimum-bounded
    segments of the correlation curve around them.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def binomial_tail(k, n: int, p: float) -> np.ndarray:
    """B(k, n, p) = P(X >= k), X ~ Bin(n, p) (paper Eq. 20)."""
    k = np.asarray(k)
    return stats.binom.sf(k - 1, n, p)


def jpeg_distances(n1: int, block: int = 8) -> np.ndarray:
    """Real-valued JPEG distances {k N1 / block, k = 1..block-1}."""
    return np.arange(1, block) * n1 / block


def excluded_integer_distances(n1: int, block: int = 8) -> np.ndarray:
    out = set()
    for x in jpeg_distances(n1, block):
        out.update(int(d) for d in range(int(np.floor(x - 0.5)), int(np.ceil(x + 0.5)) + 1) if abs(d - x) <= 0.5)
    return np.array(sorted(d for d in out if 0 < d < n1), dtype=np.int64)


def count_maxima_paper(rho: np.ndarray, r: int, excluded=()) -> tuple[np.ndarray, np.ndarray]:
    """k(d) for every distance (rows of rho = distances 0..N1-1).

    Returns (counts [N1], tested mask [N1]). Windows skip excluded distances (see module doc).
    """
    n1, n_patches = rho.shape
    excluded = set(int(e) for e in excluded)
    valid = np.array([d for d in range(1, n1) if d not in excluded], dtype=np.int64)  # d = 0 never in a window
    counts = np.zeros(n1, dtype=np.int64)
    tested = np.zeros(n1, dtype=bool)
    if len(valid) < 2 * r + 1:
        return counts, tested
    vals = rho[valid]                                   # [V, #P]
    for j in range(r, len(valid) - r):
        d = valid[j]
        if d < r + 1 or d > n1 - r - 1:                 # C = [[r+1, N1-r-1]]
            continue
        window = vals[j - r:j + r + 1]
        counts[d] = int((vals[j] >= window.max(axis=0)).sum())
        tested[d] = True
    return counts, tested


def nfa_paper(rho: np.ndarray, r: int, jpeg: bool = False, block: int = 8, post_suppress: int = 3) -> dict:
    n1, n_patches = rho.shape
    excl = excluded_integer_distances(n1, block) if jpeg else np.array([], dtype=np.int64)
    counts, tested = count_maxima_paper(rho, r, excl)
    n_tests = int(tested.sum())
    p = 1.0 / (2 * r + 1)
    nfa = np.full(n1, float(max(n_tests, 1)))
    nfa[tested] = n_tests * binomial_tail(counts[tested], n_patches, p)
    suppressed = np.zeros(n1, dtype=bool)
    if jpeg and post_suppress > 0:
        for x in jpeg_distances(n1, block):
            lo, hi = int(np.ceil(x - post_suppress)), int(np.floor(x + post_suppress))
            suppressed[max(lo, 0):min(hi, n1 - 1) + 1] = True
        nfa[suppressed] = float(max(n_tests, 1))
    return {"nfa": nfa, "counts": counts, "tested": tested, "n_tests": n_tests, "n_patches": n_patches,
            "p": p, "excluded": excl, "suppressed": suppressed}


def _count_maxima_code(rho: np.ndarray, r: int, excluded_real) -> np.ndarray:
    """Peak counting of the reference code (count_peaks_with_exclusion)."""
    n_dist, n_win = rho.shape
    peak = np.zeros((n_dist, n_win), dtype=bool)
    for w in range(n_win):
        c = rho[:, w]
        valid = np.ones(n_dist, dtype=bool)
        minima = np.where((c < np.roll(c, 1)) & (c < np.roll(c, -1)))[0]
        for i_min in range(1, len(minima) - 2):
            left, right = minima[i_min], minima[i_min + 1]
            if any(left <= e <= right for e in excluded_real):
                for j in range(i_min - 1, i_min + 2):
                    valid[minima[j]:minima[j + 1] + 1] = False
        cv = c[valid]
        pv = np.zeros(len(cv), dtype=bool)
        for k in range(r, len(cv) - r):
            if cv[k] > cv[k - r:k].max() and cv[k] > cv[k + 1:k + 1 + r].max():
                pv[k] = True
        peak[valid, w] = pv
    return peak.sum(axis=1)


def nfa_official_code(rho: np.ndarray, r: int, jpeg: bool = False) -> dict:
    n1, n_patches = rho.shape
    excl = np.arange(1, int(np.floor((n1 - 1) / (n1 / 16))) + 1) * (n1 / 16) if jpeg else np.array([])
    counts = _count_maxima_code(rho, r, excl)
    p = 1.0 / (2 * r + 1)
    nfa = n1 * stats.binom.sf(counts, n_patches, p)
    tested = np.zeros(n1, dtype=bool)
    tested[r + 1:n1 - r] = True
    return {"nfa": nfa, "counts": counts, "tested": tested, "n_tests": n1, "n_patches": n_patches, "p": p,
            "excluded": excl, "suppressed": np.zeros(n1, dtype=bool)}


def compute_nfa(rho: np.ndarray, r: int, variant: str = "paper", jpeg: bool = False, block: int = 8,
                post_suppress: int = 3) -> dict:
    if variant == "paper":
        return nfa_paper(rho, r, jpeg, block, post_suppress)
    if variant == "official_code":
        return nfa_official_code(rho, r, jpeg)
    raise ValueError(f"unknown variant {variant!r} (paper | official_code)")
