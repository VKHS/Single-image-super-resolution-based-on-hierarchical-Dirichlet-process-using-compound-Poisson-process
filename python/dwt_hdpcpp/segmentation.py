"""Segment any one-dimensional signal with the sampler of the method: where it changes, to which level, and how surely.

    from dwt_hdpcpp import segment

    s = segment(y)                     # y: (T,) or (rows, T), repeated measurements of the same segments
    s.changes()                        # [(position, probability), ...]
    s.mean, s.sd                       # posterior mean and standard deviation of the level at every position
    s.probability                      # P(a new segment starts at t | data)
    s.segments                         # number of segments of every posterior draw

The filter learning of the article ties the coefficients of a filter to a few levels that hold over random lengths, and
nothing in the sampler knows that they are filter coefficients.  The model (docs/03): levels from a hierarchical
Dirichlet process, so their number is learned and a level can come back; Gaussian noise of about the same variance at
every level; segment lengths 1 + Poisson (the article), geometric (a hidden Markov model) or negative binomial with a
learned shape, the default.  The learned shape matters: with few, long segments the other two laws also explain noise by
short segments (docs/12, E5).  The sampler draws whole segmentations, so the probabilities take into account that
neighbouring positions compete for the same change.  A sweep costs O(T^2): 200 values take seconds, 2000 many minutes;
average neighbouring values of longer signals, or cut them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import native
from .hdpcpp import HDPCPP, HDPCPPConfig, NodeStats, path_from_segments

STEPS = {"poisson": {"duration": "poisson"}, "geometric": {"duration": "geometric"},
         "learned": {"duration": "negbin", "nb_learn_shape": True}}


@dataclass
class Segmentation:
    mean: np.ndarray                 # posterior mean of the level at every position
    sd: np.ndarray                   # posterior standard deviation of the level
    probability: np.ndarray          # P(a new segment starts at t | data); 0 at t = 0
    segments: np.ndarray             # number of segments, one value per kept draw
    levels: np.ndarray               # number of different levels, one value per kept draw (a Dirichlet process
    #                                  opens a few levels more than needed)

    def changes(self, threshold: float = 0.5, window: int = 2) -> list[tuple[int, float]]:
        """[(t, p)]: a new segment starts at t, or at most ``window`` positions from it, with probability p > threshold."""
        p, out = self.probability.copy(), []
        while p.max(initial=0.0) > 0:
            t = int(np.argmax(p))
            part = slice(max(t - window, 0), t + window + 1)
            mass = min(float(p[part].sum()), 1.0)
            if mass > threshold:
                out.append((t, mass))
            p[part] = 0.0
        return sorted(out)


def noise_level(Y: np.ndarray) -> float:
    """Standard deviation of the noise from the differences of neighbours; a few jumps do not disturb the median."""
    return float(1.4826 * np.median(np.abs(np.diff(Y, axis=1))) / np.sqrt(2.0)) if Y.shape[1] > 1 else 0.0


def segment(y, steps: str = "learned", length: float | None = None, noise: float | None = None, levels: int = 12,
            sweeps: int = 3000, burn: int = 1000, seed: int = 0, engine: str = "auto") -> Segmentation:
    """Posterior of a piecewise constant signal in noise.

    steps    law of the segment lengths: ``learned`` (negative binomial), ``poisson`` or ``geometric``
    length   how long a segment is expected to be (prior mean; default: a tenth of the signal)
    noise    standard deviation of the noise (prior mean; default: from the differences of neighbours)
    levels   largest number of different levels
    engine   ``native`` (C kernel), ``python``, or ``auto``: the kernel if there is a C compiler
    """
    Y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    if Y.ndim != 2 or Y.shape[1] < 2 or not np.isfinite(Y).all():
        raise ValueError("y is one sequence (T,) or repeated sequences (rows, T) of finite numbers, T > 1")
    if steps not in STEPS:
        raise ValueError(f"steps is one of {', '.join(STEPS)}")
    if engine not in ("auto", "native", "python"):
        raise ValueError("engine is 'auto', 'native' or 'python'")
    if not 0 <= burn < sweeps:
        raise ValueError("burn is smaller than sweeps")
    T, spread = Y.shape[1], float(Y.std()) or 1.0
    s = max(noise_level(Y) if noise is None else float(noise), 1e-3 * spread)
    length = max(T / 10.0, 2.0) if length is None else float(length)
    if length <= 1:
        raise ValueError("a segment is expected to be longer than one position")
    cfg = HDPCPPConfig(K=levels, m0=float(Y.mean()), k0=(s / max(spread, s)) ** 2, a0=10.0, b0=9.0 * s * s,
                       a_lam=4.0, b_lam=4.0 / (length - 1.0), **STEPS[steps])
    stats, model = NodeStats.from_data(Y), HDPCPP(cfg, np.random.default_rng(seed))
    model.init_from_path(stats, np.zeros(T, dtype=np.int64))
    if engine == "native" or engine == "auto" and native.available():
        thin = max(1, (sweeps - burn) // 2000)
        r = native.run(model, stats, sweeps, burn, thin)
        p = np.array(r["boundary"])
        p[0] = 0.0
        return Segmentation(r["mean"], r["sd"], p, r["scalars"]["n_segments"].astype(int),
                            np.array([np.unique(z).size for z in r["paths"]]))
    m1, m2, p, n, k = np.zeros(T), np.zeros(T), np.zeros(T), [], []
    for it in range(sweeps):
        segs = model.sweep(stats)
        if it >= burn:
            z = path_from_segments(segs, T)
            v = model.state.mu[z]
            m1 += v
            m2 += v * v
            p[[t for t, *_ in segs[1:]]] += 1.0
            n.append(len(segs))
            k.append(np.unique(z).size)
    q = sweeps - burn
    return Segmentation(m1 / q, np.sqrt(np.maximum(m2 / q - (m1 / q) ** 2, 0.0)), p / q, np.array(n), np.array(k))
