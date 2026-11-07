"""DFT, non-overlapping spectral patches and their Pearson correlations (paper Sec. III-A).

Detection along the first axis (rows, length N1). The second axis is handled by transposing.

DFT (paper Eq. 1): v~ = DFT2(residual). The reference code uses numpy's orthonormal FFT; the
scale of the DFT does not matter because the correlation of Eq. 15 is scale invariant.

Patches (paper Sec. III-A): the spectrum domain is divided into non-overlapping patches
    I_i = [[n1_i, n1_i + l1 - 1]] x [[n2_i, n2_i + l2 - 1]],   P_i = (v~_{n1,n2})_{(n1,n2) in I_i}
The paper only requires l1 << N1, l2 << N2; the reference code uses l_j = round(0.10 N_j)
(WINDOW_RATIO = 0.10) and keeps only complete patches starting at multiples of l_j, i.e.
#P = floor(N1/l1) * floor(N2/l2).
The compared patch Q_i(d) = (v~_{n1+d, n2})_{(n1,n2) in I_i}, with n1 + d taken modulo N1
(the spectrum is N1-periodic).

Pearson correlation of complex patches (paper Eq. 15):
    corr(x, y) = <x - m(x), y - m(y)> / (||x - m(x)||_2 ||y - m(y)||_2),   <x, y> = sum_i x_i conj(y_i)
computed as in App. F Eq. S68:  (sum x_i conj(y_i) - (1/n) sum x_i conj(sum y_i)) / (||x - m(x)|| ||y - m(y)||).
corr is complex. The paper compares correlations by their maximum (Eq. 16) without saying how
complex values are ordered; the reference code uses the modulus |corr| -> rho(P_i, d) = |corr(P_i, Q_i(d))|.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-17  # as in the reference code (corr_helper.py)


def spectrum(residual: np.ndarray) -> np.ndarray:
    return np.fft.fft2(np.asarray(residual, dtype=np.float64), norm="ortho")


def patch_grid(n1: int, n2: int, patch_ratio: float = 0.10) -> tuple[int, int, int, int]:
    """(l1, l2, number of patch rows, number of patch columns)."""
    l1, l2 = max(1, int(round(patch_ratio * n1))), max(1, int(round(patch_ratio * n2)))
    return l1, l2, n1 // l1, n2 // l2


def _patch_reduce(a: np.ndarray, l1: int, l2: int, r1: int, r2: int) -> np.ndarray:
    """Sum a [r1*l1, r2*l2] array over each l1 x l2 patch -> flat [r1*r2]."""
    return a.reshape(r1, l1, r2, l2).sum(axis=(1, 3)).ravel()


def correlations_all_distances(spec: np.ndarray, patch_ratio: float = 0.10, distances=None) -> np.ndarray:
    """rho[d, i] = |corr(P_i, Q_i(d))| for every distance d and patch i - FFT implementation.

    Same quantities as correlations_all_distances_naive (Eq. 15 / S68), computed in O(N^2 log N):
      sum_{k, col} P[r l1 + k, col] conj(v~[(r l1 + k + d) mod N1, col])
        = conj( IFFT_d( phase_r * sum_{col in block} conj(FFT(P_r)[:, col]) * FFT(v~)[:, col] ) )
    with P_r the l1 rows of patch row r zero-padded to N1 and phase_r = exp(2 pi i f r l1 / N1) (the
    shift theorem, as in the authors' corr_helper.py); patch sums and norms of the shifted patches are
    circular moving sums along the rows.
    """
    n1, n2 = spec.shape
    l1, l2, r1, r2 = patch_grid(n1, n2, patch_ratio)
    if r1 < 1 or r2 < 1:
        raise ValueError(f"spectrum {spec.shape} too small for patch ratio {patch_ratio}")
    h, w = r1 * l1, r2 * l2
    n = l1 * l2
    distances = np.arange(n1) if distances is None else np.asarray(distances, dtype=np.int64) % n1
    spec = np.asarray(spec, dtype=np.complex128)
    P = spec[:h, :w]
    p_sum = _patch_reduce(P, l1, l2, r1, r2)
    p_norm = np.sqrt(np.maximum(_patch_reduce(np.abs(P) ** 2, l1, l2, r1, r2) - np.abs(p_sum) ** 2 / n, 0.0))

    # circular moving sums over l1 rows of column-block sums: M[j, c] = sum_{k<l1} S[(j + k) mod N1, c]
    def moving(x):  # x: [N1, w] -> [N1, r2]
        S = x.reshape(n1, r2, l2).sum(axis=2)
        ext = np.concatenate([S, S[:l1 - 1]], axis=0) if l1 > 1 else S
        cs = np.concatenate([np.zeros((1, r2), dtype=ext.dtype), np.cumsum(ext, axis=0)], axis=0)
        return cs[l1:l1 + n1] - cs[:n1]

    M = moving(spec[:, :w])
    M2 = moving(np.abs(spec[:, :w]) ** 2)
    start = (np.arange(r1)[None, :] * l1 + distances[:, None]) % n1          # [D, r1]
    q_sum = M[start]                                                        # [D, r1, r2]
    q_norm = np.sqrt(np.maximum(M2[start].real - np.abs(q_sum) ** 2 / n, 0.0))

    Y = np.fft.fft(spec[:, :w], axis=0)                                     # [N1, w]
    freqs = np.arange(n1)
    inner = np.empty((len(distances), r1, r2), dtype=np.complex128)
    for r in range(r1):
        block = np.zeros((n1, w), dtype=np.complex128)
        block[:l1] = spec[r * l1:(r + 1) * l1, :w]
        X = np.fft.fft(block, axis=0)
        prod = (np.conj(X) * Y).reshape(n1, r2, l2).sum(axis=2)            # [N1, r2]
        prod *= np.exp(2j * np.pi * freqs * (r * l1) / n1)[:, None]
        inner[:, r, :] = np.conj(np.fft.ifft(prod, axis=0))[distances]
    p_sum2 = p_sum.reshape(r1, r2)[None]
    p_norm2 = p_norm.reshape(r1, r2)[None]
    rho = np.abs((inner - p_sum2 * np.conj(q_sum) / n) / (p_norm2 + EPS) / (q_norm + EPS))
    return rho.reshape(len(distances), r1 * r2)


def correlations_all_distances_naive(spec: np.ndarray, patch_ratio: float = 0.10, distances=None) -> np.ndarray:
    """rho[d, i] = |corr(P_i, Q_i(d))| for d in `distances` (default 0..N1-1) and every patch i.

    Returns float64 [len(distances), #P]. rho[0, :] = 1 by definition.
    """
    n1, n2 = spec.shape
    l1, l2, r1, r2 = patch_grid(n1, n2, patch_ratio)
    if r1 < 1 or r2 < 1:
        raise ValueError(f"spectrum {spec.shape} too small for patch ratio {patch_ratio}")
    h, w = r1 * l1, r2 * l2
    n = l1 * l2
    P = spec[:h, :w]
    p_sum = _patch_reduce(P, l1, l2, r1, r2)
    p_norm = np.sqrt(np.maximum(_patch_reduce(np.abs(P) ** 2, l1, l2, r1, r2) - np.abs(p_sum) ** 2 / n, 0.0))
    distances = np.arange(n1) if distances is None else np.asarray(distances, dtype=np.int64)
    out = np.empty((len(distances), r1 * r2), dtype=np.float64)
    for j, d in enumerate(distances):
        Q = np.roll(spec, -int(d), axis=0)[:h, :w]          # Q_i(d)[n1, n2] = v~[(n1 + d) mod N1, n2]
        q_sum = _patch_reduce(Q, l1, l2, r1, r2)
        q_norm = np.sqrt(np.maximum(_patch_reduce(np.abs(Q) ** 2, l1, l2, r1, r2) - np.abs(q_sum) ** 2 / n, 0.0))
        inner = _patch_reduce(P * np.conj(Q), l1, l2, r1, r2)
        out[j] = np.abs((inner - p_sum * np.conj(q_sum) / n) / (p_norm + EPS) / (q_norm + EPS))
    return out
