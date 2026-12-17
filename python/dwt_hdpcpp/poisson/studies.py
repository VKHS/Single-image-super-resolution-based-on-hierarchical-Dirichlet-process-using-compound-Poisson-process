"""The two studies that carry the Poisson family back into the method (docs/10, Sects. 10.12-10.13).

Duration study   the steps of the HDP-CPP segmentation are a discrete renewal
                 process (S10); four step laws - Poisson (the article), negative
                 binomial with r = 4, negative binomial with r learned per cluster,
                 geometric (the HDP-HMM) - are fitted (i) to synthetic noisy
                 piecewise-constant sequences whose true steps follow each law, and
                 (ii) to the filter coefficients of the 28 training pairs.
Noise study      the six noise models of ``imaging`` on the LR image; the up-scaling
                 without denoising, with the method's denoiser under the Poisson
                 assumption (GAT, a = 1) and with the transform matched to the model.
"""

from __future__ import annotations

import time

import numpy as np

from ..baselines import upscale as baseline_upscale
from ..degradation import quantize
from ..denoise import denoise_vst
from ..hdpcpp import HDPCPP, HDPCPPConfig, NodeStats, path_from_segments
from ..metrics import psnr, ssim
from . import renewal
from .imaging import GAT

DURATIONS = [
    ("poisson", "Poisson steps (HDP-CPP)", {"duration": "poisson"}),
    ("negbin4", "negative-binomial steps, r = 4", {"duration": "negbin", "nb_shape": 4.0}),
    ("negbin_learned", "negative-binomial steps, r learned", {"duration": "negbin", "nb_learn_shape": True}),
    ("geometric", "geometric steps (HDP-HMM)", {"duration": "geometric"}),
]


# ----------------------------------------------------------------------- synthetic
def hsmm_data(truth: str, T: int, rng: np.random.Generator, lam: float = 7.0, r: float = 4.0,
              levels=(-1.0, 0.0, 1.0), noise: float = 0.6, rows: int = 2):
    """Noisy piecewise-constant rows whose segment lengths follow the step law ``truth``.

    Returns (Y (rows, T), true state path, true boundary indicator of bins 1..T-1).
    """
    p = renewal.step_pmf(truth, lam, 6 * T, r)
    starts = renewal.sample_segments(p, T, rng)
    states = [int(rng.integers(len(levels)))]
    for _ in starts[1:]:
        states.append(int(rng.choice([j for j in range(len(levels)) if j != states[-1]])))
    z = np.empty(T, dtype=np.int64)
    for s, e, k in zip(starts, list(starts[1:]) + [T], states):
        z[s:e] = k
    bnd = np.zeros(T, dtype=bool)
    bnd[starts[1:]] = True
    Y = np.asarray(levels)[z][None, :] + noise * rng.standard_normal((rows, T))
    return Y, z, bnd[1:]


def synthetic_config(opts: dict, K: int = 10, noise: float = 0.6) -> HDPCPPConfig:
    """Hyper-parameters for unit-scale data: NIG prior around 0, noise variance about noise^2."""
    cfg = HDPCPPConfig(K=K, m0=0.0, k0=0.1, a0=2.0, b0=noise * noise)
    for k, v in opts.items():
        setattr(cfg, k, v)
    return cfg


def fit_segmentation(Y: np.ndarray, opts: dict, sweeps: int, burn: int, rng: np.random.Generator,
                     K: int = 10, noise: float = 0.6) -> dict:
    """Blocked Gibbs sampling of the segmentation -> boundary probabilities and traces."""
    st = NodeStats.from_data(Y)
    T = st.T
    model = HDPCPP(synthetic_config(opts, K, noise), rng)
    model.init_from_path(st, np.zeros(T, dtype=np.int64))
    b = np.zeros(T - 1)
    nseg, rs = [], []
    t0 = time.perf_counter()
    for it in range(sweeps):
        segs = model.sweep(st)
        if it >= burn:
            for (t, _d, _k, _c) in segs[1:]:
                b[t - 1] += 1.0
            nseg.append(len(segs))
            occ = np.unique(path_from_segments(segs, T))
            rs.append(float(np.mean(model.state.r[occ])))
    n = sweeps - burn
    return {"boundary": b / n, "n_segments": np.array(nseg), "r": np.array(rs),
            "seconds": time.perf_counter() - t0}


def segmentation_scores(boundary: np.ndarray, truth: np.ndarray, n_true: int, n_seg: np.ndarray) -> dict:
    """Brier score of the boundary probabilities, F1 of the boundaries with P > 1/2 (±1 bin), count error."""
    brier = float(np.mean((boundary - truth) ** 2))
    est = np.flatnonzero(boundary > 0.5)
    tru = np.flatnonzero(truth)
    hit_e = sum(1 for e in est if np.any(np.abs(tru - e) <= 1))
    hit_t = sum(1 for t in tru if np.any(np.abs(est - t) <= 1))
    prec = hit_e / est.size if est.size else 0.0
    rec = hit_t / tru.size if tru.size else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {"brier": brier, "f1": f1, "count_error": float(np.mean(n_seg) - n_true)}


# ----------------------------------------------------------------------- noise study
def noise_methods(model, nm) -> dict:
    """The up-scalings of a noisy LR image compared by the noise study.

    For noise correlated across pixels (``nm.noise_kernel()``) a fifth method keeps
    the matched variance but assumes white noise in the sub-bands.
    """
    s = model.scale
    poi, mat, ker = GAT(1.0, 0.0), nm.matched_vst(), nm.noise_kernel()
    out = {
        "bicubic": lambda Xn: baseline_upscale(Xn, s, "bicubic"),
        "HDP-CPP, no denoising": lambda Xn: model.upscale(Xn),
        "HDP-CPP + Poisson denoising (GAT, a = 1)":
            lambda Xn: model.upscale(denoise_vst(Xn, model.bank, s, poi.forward, poi.inverse)),
        "HDP-CPP + matched denoising":
            lambda Xn: model.upscale(denoise_vst(Xn, model.bank, s, mat.forward, mat.inverse, noise_kernel=ker)),
    }
    if ker is not None:
        out["HDP-CPP + matched variance, white-noise sub-band power"] = \
            lambda Xn: model.upscale(denoise_vst(Xn, model.bank, s, mat.forward, mat.inverse))
    return out


def noise_study_image(model, X: np.ndarray, Y: np.ndarray, nm, rng: np.random.Generator) -> list[dict]:
    s = model.scale
    Xn = nm.sample(X, rng)
    rows = []
    for mname, fn in noise_methods(model, nm).items():
        t0 = time.perf_counter()
        out = quantize(fn(Xn))
        rows.append({"noise": nm.key, "method": mname, "psnr": psnr(Y, out, s), "ssim": ssim(Y, out, s),
                     "lr_psnr": psnr(X, Xn), "seconds": time.perf_counter() - t0})
    return rows
