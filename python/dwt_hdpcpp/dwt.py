"""Separable s-band 2D-DWT written as explicit (sparse) analysis operators.

One analysis stage of a length-n signal x with a filter f of length L and
stride s is

    y[k] = sum_{t=0}^{L-1} f[t] x_ext[s k + t - off],     off = (L - s) / 2,

so the window of output k is centred at s k + (s - 1)/2, the centre of the
s x s block of HR pixels that LR pixel k covers (pixel-centre alignment, the
alignment of bicubic and box down-sampling).  ``x_ext`` is the half-sample
symmetric extension (x[-1] = x[0], x[n] = x[n-1]); the non-symmetric Daub-8
baseline uses the periodic extension.  Collecting the coefficients in a sparse
``(n/s) x n`` matrix ``A_f``:

    band (i, j) = A_{f_i} X A_{f_j}^T          (i: column-wise / vertical filter,
                                                j: row-wise / horizontal filter)
    synthesis   X = sum_{i,j} A_{f_i}^T B_{ij} A_{f_j}

For s = 2 and the bank (h, g): LL = (0,0), LH = (1,0) (high-pass column-wise,
low-pass row-wise: horizontal edges), HL = (0,1), HH = (1,1), the naming of
the article.  Synthesis is the transpose of analysis; with Haar (symmetric
mode) or an orthonormal filter (periodic mode) the pair is a perfect
reconstruction transform.  With the learned filters it is the interpolation
operator the training stage optimises.

Wavelet zero padding (the LL path alone) generalises to

    WZP_s(X; h) = A_h^T (s X) A_h ,

with sum h = sqrt(s): the LR image is the level-0 LL sub-band, LL_0 = s X.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from .filters import FilterSpec, modulated_bank

BAND_NAMES_X2 = {(0, 1): "HL", (1, 0): "LH", (1, 1): "HH"}


def extend_index(idx: np.ndarray, n: int, mode: str) -> np.ndarray:
    """Map (possibly out-of-range) indices into 0..n-1."""
    if mode == "symmetric":           # half-sample symmetric, period 2n
        idx = np.mod(idx, 2 * n)
        return np.where(idx >= n, 2 * n - 1 - idx, idx)
    if mode == "periodic":
        return np.mod(idx, n)
    raise ValueError(f"unknown extension mode {mode!r}")


@lru_cache(maxsize=512)
def _operator_cached(f_bytes: bytes, n: int, stride: int, off: int, mode: str) -> sp.csr_matrix:
    f = np.frombuffer(f_bytes, dtype=np.float64)
    L = f.size
    K = n // stride
    k = np.arange(K)[:, None]
    t = np.arange(L)[None, :]
    idx = extend_index(stride * k + t - off, n, mode)
    rows = np.broadcast_to(k, idx.shape).ravel()
    vals = np.broadcast_to(f[None, :], idx.shape).ravel()
    A = sp.csr_matrix((vals, (rows, idx.ravel())), shape=(K, n))
    A.sum_duplicates()
    return A


def analysis_matrix(f, n: int, stride: int = 2, offset: int | None = None,
                    mode: str = "symmetric") -> sp.csr_matrix:
    """Sparse ``(n/stride) x n`` analysis operator of filter f (see module docstring)."""
    f = np.ascontiguousarray(f, dtype=np.float64)
    if n % stride:
        raise ValueError(f"signal length {n} is not a multiple of the stride {stride}")
    off = (f.size - stride) // 2 if offset is None else int(offset)
    return _operator_cached(f.tobytes(), int(n), int(stride), int(off), mode)


def _left(A: sp.csr_matrix, X: np.ndarray) -> np.ndarray:
    return np.asarray(A @ X)


def _right(X: np.ndarray, A: sp.csr_matrix) -> np.ndarray:
    """X @ A^T for sparse A."""
    return np.asarray(A @ X.T).T


def _right_t(X: np.ndarray, A: sp.csr_matrix) -> np.ndarray:
    """X @ A for sparse A."""
    return np.asarray(A.T @ X.T).T


def dwt2(X: np.ndarray, bank, scale: int, mode: str = "symmetric") -> dict:
    """One-level s-band 2D-DWT -> {(i, j): band}; (0, 0) is LL."""
    X = np.asarray(X, dtype=np.float64)
    R, C = X.shape
    rows = [_right(X, analysis_matrix(f, C, scale, mode=mode)) for f in bank]     # row-wise filtering
    out = {}
    for j, Xj in enumerate(rows):
        for i, f in enumerate(bank):
            out[(i, j)] = _left(analysis_matrix(f, R, scale, mode=mode), Xj)
    return out


def idwt2(bands: dict, bank, scale: int, shape: tuple[int, int], mode: str = "symmetric") -> np.ndarray:
    """Transpose of :func:`dwt2`; missing bands are zero."""
    R, C = shape
    cols = {}
    for (i, j), B in bands.items():
        if B is None:
            continue
        Ai = analysis_matrix(bank[i], R, scale, mode=mode)
        part = np.asarray(Ai.T @ B)
        cols[j] = cols.get(j, 0.0) + part
    out = np.zeros((R, C))
    for j, P in cols.items():
        out += _right_t(P, analysis_matrix(bank[j], C, scale, mode=mode))
    return out


def wzp(X: np.ndarray, h, scale: int = 2, mode: str = "symmetric") -> np.ndarray:
    """Wavelet zero padding: synthesis of (LL = s X, zero details)."""
    X = np.asarray(X, dtype=np.float64)
    R, C = scale * X.shape[0], scale * X.shape[1]
    Ar = analysis_matrix(h, R, scale, mode=mode)
    Ac = analysis_matrix(h, C, scale, mode=mode)
    return _right_t(np.asarray(Ar.T @ (scale * X)), Ac)


def detail_synthesis(details: dict, bank, scale: int, shape, mode: str = "symmetric") -> np.ndarray:
    """Synthesis of the detail bands only (LL = 0)."""
    return idwt2({k: v for k, v in details.items() if k != (0, 0)}, bank, scale, shape, mode)


def detail_analysis(R: np.ndarray, bank, scale: int, mode: str = "symmetric") -> dict:
    """Detail bands of an HR image (the LL band dropped)."""
    out = dwt2(R, bank, scale, mode)
    out.pop((0, 0))
    return out


def wavedec2(X: np.ndarray, bank, scale: int, levels: int = 2, mode: str = "symmetric") -> dict:
    """Multi-level decomposition: {"LL": LL_J, 1: {(i,j): band}, 2: {...}, ...}; level 1 is finest."""
    out = {}
    A = np.asarray(X, dtype=np.float64)
    for lev in range(1, levels + 1):
        b = dwt2(A, bank, scale, mode)
        A = b.pop((0, 0))
        out[lev] = b
    out["LL"] = A
    return out


def waverec2(coeffs: dict, bank, scale: int, mode: str = "symmetric") -> np.ndarray:
    levels = max(k for k in coeffs if isinstance(k, int))
    A = coeffs["LL"]
    for lev in range(levels, 0, -1):
        bands = dict(coeffs[lev])
        bands[(0, 0)] = A
        A = idwt2(bands, bank, scale, (scale * A.shape[0], scale * A.shape[1]), mode)
    return A


def undecimated(X: np.ndarray, bank, mode: str = "symmetric") -> dict:
    """Undecimated (stride 1) filtering of X with the bank -> {(i, j): band at X's size}.

    "Filtering the input image column-wise and row-wise with the extracted LPF
    and HPF" (Fig. 2, end stage).  For an even-length filter the output k is
    centred at k + 1/2, for an odd-length filter at k.
    """
    X = np.asarray(X, dtype=np.float64)
    R, C = X.shape
    rows = [_right(X, analysis_matrix(f, C, 1, offset=(len(f) - 1) // 2, mode=mode)) for f in bank]
    out = {}
    for j, Xj in enumerate(rows):
        for i, f in enumerate(bank):
            if i == 0 and j == 0:
                continue
            out[(i, j)] = _left(analysis_matrix(f, R, 1, offset=(len(f) - 1) // 2, mode=mode), Xj)
    return out


def filter_bank(h, scale: int) -> list[np.ndarray]:
    """Analysis bank of a scaling filter (modulated bank; (h, qmf(h)) for x2)."""
    return modulated_bank(h, scale)


@lru_cache(maxsize=64)
def _tight_cached(filters: tuple, scale: int, size: int, tol: float) -> tuple:
    bank = np.array([np.frombuffer(f, dtype=np.float64) for f in filters])
    L, n = bank.shape[1], scale * size
    F = np.fft.fft(np.pad(bank, ((0, 0), (0, n - L))), axis=1)                              # (bands, n) responses
    M = F.reshape(len(bank), scale, size).transpose(2, 0, 1)                               # M[w, b, k] = F_b(w + 2 pi k / s)
    U, sv, V = np.linalg.svd(M, full_matrices=False)
    if sv.min() <= 1e-4 * sv.max():
        raise ValueError("the bank loses a frequency: no tight frame is close to it")
    T = np.sqrt(scale) * (U @ V)                                                           # the polar factor of M / sqrt(s)
    f = np.real(np.fft.ifft(T.transpose(1, 2, 0).reshape(len(bank), n), axis=1))
    f = np.roll(f, (n - L) // 2, axis=1)                                                   # the old filter starts at (n - L) / 2
    size_ = np.abs(f).max(axis=0)
    R = (n - L) // 2 - int(np.flatnonzero(size_ > tol * size_.max())[0])
    return tuple(f[:, (n - L) // 2 - R:(n - L) // 2 + L + R])


def tight_bank(bank, scale: int, size: int = 2048, tol: float = 1e-6) -> list[np.ndarray]:
    """The tight frame closest to a filter bank with ``scale`` filters (docs/11, Proposition 20).

    Synthesis after analysis is the identity for a tight frame.  For the learned bank it is not: the up-scaling
    filter restores what the down-sampling has weakened, so A^T A has gains up to 1.8 (x2) and 3.2 (x3).  A denoiser
    that subtracts the synthesis of the coefficients it removed would then subtract the noise more than once.

    At every frequency the responses F_b(w + 2 pi k / s) / sqrt(s) form an s x s matrix; the bank is a tight frame when
    all of them are unitary, and the closest unitary matrix is the polar factor.  For s = 2 this divides both filters
    by sqrt(P), P(w) = (|H(w)|^2 + |H(w + pi)|^2) / 2.  The new filters keep the centre and the symmetries of the old
    ones and are longer; they are cut where they fall below ``tol`` times their largest value.
    """
    return [f.copy() for f in _tight_cached(tuple(np.ascontiguousarray(f, dtype=np.float64).tobytes() for f in bank), scale, size, tol)]


def band_name(key, scale: int) -> str:
    if scale == 2 and key in BAND_NAMES_X2:
        return BAND_NAMES_X2[key]
    return f"B{key[0]}{key[1]}"


def detail_keys(scale: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(scale) for j in range(scale) if (i, j) != (0, 0)]


def subband_mosaic(coeffs: dict, scale: int = 2, normalise: bool = True) -> np.ndarray:
    """Square layout of a dyadic decomposition (LH top-right, HL bottom-left, HH bottom-right)."""
    if scale != 2:
        raise ValueError("mosaic layout is drawn for the dyadic case")
    levels = max(k for k in coeffs if isinstance(k, int))
    A = coeffs["LL"].copy()
    if normalise:
        A = (A - A.min()) / max(np.ptp(A), 1e-12)

    def nz(B):
        if not normalise:
            return B
        s = np.percentile(np.abs(B), 99.5) + 1e-12
        return np.clip(np.abs(B) / s, 0, 1)

    for lev in range(levels, 0, -1):
        b = coeffs[lev]
        top = np.hstack([A, nz(b[(1, 0)])])
        bot = np.hstack([nz(b[(0, 1)]), nz(b[(1, 1)])])
        A = np.vstack([top, bot])
    return A


def spec_bank(spec: FilterSpec, c) -> list[np.ndarray]:
    return filter_bank(spec.half_to_full(c), spec.scale)
