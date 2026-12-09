"""Symmetric s-band scaling filters described by their frequency-domain coefficients.

Representation used by every stage of the method
------------------------------------------------
For an up-scaling factor ``s`` the LR pixel ``k`` covers the HR pixels
``s k .. s k + s - 1``; its centre is ``s k + (s - 1) / 2``.  The scaling
(low-pass) filter ``h`` is symmetric about that centre:

* even ``s`` (x2, x4): even length ``L = 2M`` (type-II linear phase), tap
  offsets ``+-(m + 1/2)``, ``m = 0..M-1``;
* odd ``s`` (x3): odd length ``L = 2M - 1`` (type-I linear phase), tap offsets
  ``0, +-1, .., +-(M-1)``.

The filter is fully described by its *half filter* ``c = (c_0, .., c_{M-1})``
(centre outwards) or, equivalently, by ``M`` samples of its real amplitude

    A(w) = sum_m  w_m c_m cos(w o_m),      A_k = A(pi k / M),   k = 0..M-1,

with offsets ``o_m = m + 1/2`` (even s) or ``o_m = m`` (odd s) and weights
``w_m = 2`` (``w_0 = 1`` for odd s).  These samples are the *frequency-domain
wavelet coefficients* of the article: for x2 and the Daub-8 start they are the
16-point grid of Fig. 3c (DC at position 9) folded about DC.  The map
``A = D c`` is invertible, so a filter is designed by choosing its amplitude
samples.

Fixed samples (not learned)
---------------------------
* ``A_0 = sqrt(s)``: the normalised s-band scaling filter (sum h = sqrt(s)), so
  that the LR image is a valid LL sub-band, ``LL_0 = s X``.
* ``A(2 pi j / s) = 0`` for ``j = 1..floor(s/2)``: the alias frequencies of the
  s-fold up-sampler.  Together with ``A_0`` they make every polyphase component
  of ``h`` sum to ``1/sqrt(s)``, so a flat LR image is reproduced exactly.  For
  even s and ``j = s/2`` the zero at ``pi`` is automatic (type II).

All other samples are the free coefficients of the HDP-CPP model.

The 2-band filter bank of the article (x2) uses the quadrature mirror
``g[n] = (-1)^n h[L-1-n]``.  For general s the analysis bank is the
modulated bank of :func:`modulated_bank`, which reduces to ``(h, g)`` for s = 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import comb

import numpy as np

SQRT2 = float(np.sqrt(2.0))

#: default number of half coefficients per scale (x2: 16 taps = Daub-8 support)
DEFAULT_M = {2: 8, 3: 12, 4: 16}


# --------------------------------------------------------------------------- Daubechies
def daubechies_magnitude(omega, N: int = 8) -> np.ndarray:
    """|H(w)| of the Daubechies scaling filter with N vanishing moments (2N taps).

    Closed form (Daubechies 1988)::

        |H(w)|^2 = 2 cos^{2N}(w/2) sum_{k=0}^{N-1} C(N-1+k, k) sin^{2k}(w/2),

    normalised so that |H(0)| = sqrt(2).  ``N = 8`` is the article's Daub-8.
    """
    omega = np.asarray(omega, dtype=np.float64)
    y = np.sin(omega / 2.0) ** 2
    P = np.zeros_like(y)
    for k in range(N):
        P = P + comb(N - 1 + k, k) * y ** k
    H2 = 2.0 * np.cos(omega / 2.0) ** (2 * N) * P
    return np.sqrt(np.maximum(H2, 0.0))


def daubechies_filter(N: int = 8) -> np.ndarray:
    """Time-domain extremal-phase Daubechies scaling filter (2N taps, sum sqrt(2)).

    Spectral factorisation of the closed-form product filter (roots of P(y)
    mapped through y = (2 - z - 1/z) / 4, root inside the unit circle kept).
    Used only by the non-symmetrised Daub-8 baseline of the ablation study.
    """
    coeffs = np.array([comb(N - 1 + k, k) for k in range(N)], dtype=np.float64)
    y_roots = np.roots(coeffs[::-1])
    poly = np.array([1.0 + 0j])
    for _ in range(N):
        poly = np.convolve(poly, [1.0, 1.0])
    for y in y_roots:
        b = 2.0 - 4.0 * y
        disc = np.sqrt(b * b - 4.0 + 0j)
        z1, z2 = (b + disc) / 2.0, (b - disc) / 2.0
        poly = np.convolve(poly, [1.0, -(z1 if abs(z1) < 1.0 else z2)])
    h = np.real(poly)
    return h * SQRT2 / h.sum()


# ----------------------------------------------------------------- filter specification
@dataclass(frozen=True)
class FilterSpec:
    """Geometry of the symmetric s-band scaling filter for one up-scaling factor."""

    scale: int = 2
    M: int = 8

    @classmethod
    def for_scale(cls, scale: int, M: int | None = None) -> "FilterSpec":
        if scale < 2:
            raise ValueError("scale must be >= 2")
        return cls(int(scale), int(M if M is not None else DEFAULT_M.get(scale, 4 * scale)))

    @property
    def odd(self) -> bool:
        return self.scale % 2 == 1

    @property
    def length(self) -> int:
        return 2 * self.M - 1 if self.odd else 2 * self.M

    @property
    def offset(self) -> int:
        """Index shift that centres the window of LR sample k at s k + (s - 1) / 2."""
        return (self.length - self.scale) // 2

    @cached_property
    def tap_offsets(self) -> np.ndarray:
        return np.arange(self.M) + (0.0 if self.odd else 0.5)

    @cached_property
    def weights(self) -> np.ndarray:
        w = np.full(self.M, 2.0)
        if self.odd:
            w[0] = 1.0
        return w

    @cached_property
    def grid(self) -> np.ndarray:
        """Frequencies of the amplitude samples, w_k = pi k / M."""
        return np.pi * np.arange(self.M) / self.M

    @cached_property
    def D(self) -> np.ndarray:
        """Design matrix: amplitude samples A = D c."""
        return self.weights[None, :] * np.cos(np.outer(self.grid, self.tap_offsets))

    @cached_property
    def Dinv(self) -> np.ndarray:
        return np.linalg.inv(self.D)

    @cached_property
    def fixed(self) -> dict:
        """Fixed amplitude samples {bin: value}: DC and the alias zeros on the grid."""
        out = {0: float(np.sqrt(self.scale))}
        for j in range(1, self.scale // 2 + 1):
            num = 2 * j * self.M
            if num % self.scale == 0 and num // self.scale < self.M:
                out[num // self.scale] = 0.0
        return out

    @cached_property
    def free(self) -> np.ndarray:
        """Indices of the learned amplitude samples (the HDP-CPP sequence)."""
        return np.array([k for k in range(self.M) if k not in self.fixed], dtype=np.int64)

    # ---------------------------------------------------------------- conversions
    def half_to_amplitude(self, c) -> np.ndarray:
        return self.D @ np.asarray(c, dtype=np.float64)

    def amplitude_to_half(self, A) -> np.ndarray:
        return self.Dinv @ np.asarray(A, dtype=np.float64)

    def half_to_full(self, c) -> np.ndarray:
        c = np.asarray(c, dtype=np.float64)
        return np.concatenate([c[::-1], c[1:]]) if self.odd else np.concatenate([c[::-1], c])

    def full_to_half(self, h) -> np.ndarray:
        """Symmetrising projection of any filter of the right length."""
        h = np.asarray(h, dtype=np.float64)
        M = self.M
        if self.odd:
            return 0.5 * (h[M - 1:] + h[M - 1::-1])
        return 0.5 * (h[M:] + h[M - 1::-1])

    def complete(self, a_free) -> np.ndarray:
        """Full amplitude vector (length M) from the free *normalised* samples a = A / sqrt(s)."""
        A = np.empty(self.M)
        for k, v in self.fixed.items():
            A[k] = v
        A[self.free] = np.asarray(a_free, dtype=np.float64) * np.sqrt(self.scale)
        return A

    def normalised(self, c) -> np.ndarray:
        """Normalised amplitude samples a_k = A_k / sqrt(s) of a half filter."""
        return self.half_to_amplitude(c) / np.sqrt(self.scale)

    def from_normalised(self, a_full) -> np.ndarray:
        """Half filter from the full normalised amplitude vector (fixed bins enforced)."""
        A = np.asarray(a_full, dtype=np.float64) * np.sqrt(self.scale)
        for k, v in self.fixed.items():
            A[k] = v
        return self.amplitude_to_half(A)

    def amplitude(self, c, omega) -> np.ndarray:
        """Continuous amplitude A(w) of the half filter c."""
        omega = np.asarray(omega, dtype=np.float64)
        return np.cos(np.multiply.outer(omega, self.tap_offsets)) @ (self.weights * np.asarray(c))


# ------------------------------------------------------------------------- start filters
def daub8_start(spec: FilterSpec, N: int = 8) -> np.ndarray:
    """Half filter whose amplitude samples follow the Daub-8 magnitude.

    "The algorithm initiates with normalized Daubechies-8 wavelet coefficients
    in the frequency domain" (Sect. 2).  For x2 the M samples
    ``A_k = |H_db8(pi k / M)|`` are imposed exactly (the symmetrised Daub-8).
    For s != 2 the Daub-8 transition is moved from pi/2 to pi/s by the
    frequency warp ``w -> w s / 2``:  A(w) = sqrt(s/2) |H_db8(w s / 2)| for
    w s / 2 <= pi and 0 beyond, which keeps the DC gain sqrt(s), the alias zero
    at 2 pi / s and the Daub-8 roll-off.
    """
    w = spec.grid * spec.scale / 2.0
    A = np.where(w <= np.pi, np.sqrt(spec.scale / 2.0) * daubechies_magnitude(np.minimum(w, np.pi), N), 0.0)
    for k, v in spec.fixed.items():
        A[k] = v
    return spec.amplitude_to_half(A)


def paper_grid_amplitude(spec: FilterSpec, c) -> tuple[np.ndarray, np.ndarray]:
    """(positions 1..2M, amplitude) on the article's 2M-point grid (DC at M + 1).

    Position q corresponds to w = 2 pi (q - 1 - M) / (2M); for x2 this is the
    16-point grid of Fig. 3c.
    """
    A = spec.half_to_amplitude(c)
    M = spec.M
    full = np.zeros(2 * M)
    full[M:] = A
    full[1:M] = A[1:][::-1]
    full[0] = 0.0 if not spec.odd else float(spec.amplitude(c, np.pi))
    return np.arange(1, 2 * M + 1), full


def seed_positions(spec: FilterSpec) -> np.ndarray:
    """Position of every grid bin on the Daub-8 16-point grid (DC at 9).

    Bin k of an s-band filter is mapped to the Daub-8 frequency w s / 2, i.e. to
    position q = 9 + k (s / 2) (8 / M); for x2 (M = 8) and x3 (M = 12) this is
    q = 9 + k.
    """
    return 9.0 + np.arange(spec.M) * (spec.scale / 2.0) * (8.0 / spec.M)


def two_state_seed(spec: FilterSpec, blue=(9.0, 8.0), red=(9.0, 21.0),
                   p_blue: float = 0.5) -> np.ndarray:
    """Two-state (blue / red) seed of every grid bin by Bayes' rule, Eq. (2).

    "G0: the initially assigned value of G set for Daub-8 is N_RED(9, 21) and
    N_BLUE(9, 8)" (Sect. 2).  The two normal laws are read as (mean, variance)
    on the 16-point grid: a bin is blue (central, large coefficient) when

        P(blue) N(q; 9, 8) > P(red) N(q; 9, 21),

    i.e. for |q - 9| < 3.53.  The values of Fig. 2, (9, 10) and (9, 17), give the
    crossover 3.59 and the same partition.  Returns 0 = blue, 1 = red per bin.
    """
    q = seed_positions(spec)
    def lognorm(x, mv):
        m, v = mv
        return -0.5 * np.log(2.0 * np.pi * v) - (x - m) ** 2 / (2.0 * v)
    lb = np.log(p_blue) + lognorm(q, blue)
    lr = np.log(1.0 - p_blue) + lognorm(q, red)
    return np.where(lb > lr, 0, 1).astype(np.int64)


# ----------------------------------------------------------------------- filter banks
def qmf(h) -> np.ndarray:
    """Quadrature-mirror high-pass g[n] = (-1)^n h[L-1-n] (antisymmetric for symmetric h)."""
    h = np.asarray(h, dtype=np.float64)
    n = np.arange(h.size)
    return ((-1.0) ** n) * h[::-1]


def modulated_bank(h, scale: int) -> list[np.ndarray]:
    """Analysis bank ``[h, g_1, .., g_{s-1}]`` obtained by modulating the scaling filter.

    With n_c = (L - 1) / 2 the centre of h,

        g_m^cos[n] = sqrt(2) h[n] cos(2 pi m (n - n_c) / s),
        g_m^sin[n] = sqrt(2) h[n] sin(2 pi m (n - n_c) / s),     m = 1..floor((s-1)/2),

    and for even s the Nyquist channel g[n] = h[n] sin(pi (n - n_c)), which is
    the quadrature mirror filter: for s = 2 the bank is exactly (h, qmf(h)).
    The squared responses add up to |A(w)|^2 + sum_m |A(w -+ 2 pi m / s)|^2,
    so the bank is a (near-)tight frame whenever h is a good s-band filter.
    """
    h = np.asarray(h, dtype=np.float64)
    L = h.size
    n = np.arange(L) - (L - 1) / 2.0
    bank = [h]
    for m in range(1, (scale - 1) // 2 + 1):
        ang = 2.0 * np.pi * m * n / scale
        bank.append(SQRT2 * h * np.cos(ang))
        bank.append(SQRT2 * h * np.sin(ang))
    if scale % 2 == 0:
        if scale == 2:
            bank.append(qmf(h))
        else:
            bank.append(h * np.sin(np.pi * n))
    return bank


def frequency_response(h, n_points: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Complex frequency response H(w) on [0, pi]."""
    h = np.asarray(h, dtype=np.float64)
    w = np.linspace(0.0, np.pi, n_points)
    return w, np.exp(-1j * np.outer(w, np.arange(h.size))) @ h


def haar() -> np.ndarray:
    return np.array([1.0, 1.0]) / SQRT2
