"""The experiments on synthetic data (docs/12, Sects. 12.4-12.14): one function per table of results/synthetic.

Every study is a list of independent *tasks* and a function that turns one task into table rows; the script
``python/scripts/run_synthetic.py`` maps the tasks over the processor cores and writes the rows with their data
tag, the tests run a few small tasks of every study.  ``size`` scales the number of repetitions (1 = the tables of
the repository).

    e00  covariance of the random fields                       (Sect. 12.2, all families)
    e01  compound Poisson laws: limit, decompounding, tails, normal limit, Haar coefficients   (Theorems 1-5, 7)
    e02  matched variance stabilisation                        (Theorem 6)
    e03  the sampler against the prior (chain and independent restarts) and the exact posterior   (Theorems 10, 11)
    e04  detection of a boundary; the prior against its Gaussian twin                          (Theorems 8, 12)
    e05  step laws: information, marginal prior, identification                                (Theorem 9)
    e06  exact risk against measured error; optimal filters    (Theorems 13, 14)
    e07  learning curves of the filter                         (Theorem 15)
    e08  edges against Gaussian fields with the same spectrum  (Theorem 16)
    e09  blind noise estimation and blind up-scaling           (Proposition 17)
    e10  synthetic benchmark; models trained on synthetic images only
    e11  self-validation across scales                         (Theorem 19)
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy import stats

from .. import native
from ..baselines import upscale as baseline_upscale
from ..datasets import REPO_ROOT, benchmark, gallery as t91_gallery, lr_hr
from ..degradation import degrade, quantize
from ..denoise import denoise, denoise_vst
from ..dwt import wzp
from ..filter_learning import FilterLearningConfig, learn_filter
from ..filters import FilterSpec, daub8_start
from ..hdpcpp import HDPCPP, HDPCPPConfig, NodeStats, path_from_segments
from ..metrics import psnr, ssim
from ..model import Model, ModelConfig
from ..poisson import compound as cp
from ..poisson import renewal
from ..poisson.studies import DURATIONS, hsmm_data, segmentation_scores, synthetic_config
from ..theory import detect, exact, laws, noise as noise_theory, prior as prior_theory, risk, scales
from ..theory.stabilise import CompoundNoise, MatchedVST, matched_offset
from . import dataset
from .fields import Field, twin
from .tags import REAL, REAL_NOISE, SYNTHETIC

SEED = 20261224
MODELS = REPO_ROOT / "models"


def _n(size: float, full: int, least: int = 2) -> int:
    return max(int(round(full * size)), least)


@lru_cache(maxsize=8)
def bundled(degradation: str, scale: int, train: str = "") -> Model:
    return Model.load(MODELS / f"hdpcpp_{train}{degradation}_x{scale}.npz")


def study_fields() -> dict:
    """The random fields of the experiments (float images; the Gaussian twins at full variance)."""
    f = dataset.families()
    out = {k: f[k] for k in ("lines", "grid", "leaves", "boolean", "shot", "cluster")}
    out["power"] = Field("power", {"beta": 3.0, "w0": 0.06})
    for k in ("lines", "grid", "leaves", "boolean"):
        out[f"gauss-{k}"] = twin(f[k])
    return out


def class_covariance(name: str, shape, s: int) -> risk.ClassCovariance:
    from .fields import power_spectrum
    f = study_fields()[name]
    if f.family == "power":
        return risk.ClassCovariance.diagonal(f.sd ** 2 * power_spectrum(shape, f.params["beta"], f.params["w0"]), s)
    return risk.ClassCovariance.stationary(f.covariance, shape, s)


# ===================================================================================== e00
LAGS = ((0, 0), (0, 1), (1, 0), (2, 2), (0, 4), (6, 3), (0, 12), (12, 12), (24, 0))


def e00_tasks(size=1.0):
    return [(k, _n(size, 400, 8)) for k in study_fields() if k != "power"]


def e00_covariance(task):
    name, reps = task
    f, n = study_fields()[name], 96
    rng = np.random.default_rng([SEED, 0, list(study_fields()).index(name)])
    acc = np.empty((reps, len(LAGS)))
    for r in range(reps):
        z = f.sample((n, n), rng) - f.mean
        acc[r] = [np.mean(z[:n - dy, :n - dx] * z[dy:, dx:]) for dy, dx in LAGS]
    out = []
    for (dy, dx), c in zip(LAGS, acc.T):
        se = float(c.std(ddof=1) / np.sqrt(reps))
        ex = float(f.covariance(dx, dy))
        z = (float(c.mean()) - ex) / se if se > 1e-6 * f.sd ** 2 else 0.0       # two-valued fields: exact variance
        out.append(dict(field=name, dy=dy, dx=dx, measured=float(c.mean()), closed_form=ex, se=se, z=z, images=reps))
    return out


# ===================================================================================== e01
def e01_limit_tasks(size=1.0):
    lam = 5.0
    out = [("equal", [p] * int(round(lam / p))) for p in (0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005)]
    rng = np.random.default_rng([SEED, 1])
    for top in (0.6, 0.2, 0.05):
        p = rng.uniform(0, top, 4000)
        out.append((f"uniform(0, {top:g})", p[:np.searchsorted(np.cumsum(p), lam)].tolist()))
    return out


def e01_limit(task):
    kind, p = task
    return [dict(probabilities=kind, terms=len(p), p_max=float(np.max(p)), **laws.poisson_limit(np.array(p)))]


_MARKS = {"geometric(0.5)": lambda: cp.geometric(0.5).pmf(), "logarithmic(0.5)": lambda: cp.logarithmic(0.5).pmf(),
          "Borel(0.3)": lambda: CompoundNoise("borel", {"n": 0.3}).lattice_pmf(80)}


def e01_decompound_tasks(size=1.0):
    return [(m, lam, n, _n(size, 400, 10)) for m in _MARKS for lam in (0.5, 1.0, 2.0, 4.0) for n in (10000, 100000)]


def e01_decompound(task):
    mark, lam, n, reps = task
    f = _MARKS[mark]()
    smax = 6
    g = cp.panjer(lam, f, 400)
    sd_lam, sd_h = laws.decompound_sd(g[:smax + 1], n)
    rng = np.random.default_rng([SEED, 2, list(_MARKS).index(mark), int(10 * lam), n])
    est = np.full((reps, smax + 1), np.nan)
    for r in range(reps):
        cnt = rng.multinomial(n, g / g.sum())[:smax + 1] / n
        if cnt[0] > 0:
            la, h = laws.decompound(cnt)
            est[r] = np.concatenate([[la], h[1:]])
    truth = np.concatenate([[lam], lam * f[1:smax + 1]])
    theory = np.concatenate([[sd_lam], sd_h[1:]])
    return [dict(marks=mark, lam=lam, n=n, quantity="rate" if s == 0 else f"h_{s}", truth=truth[s],
                 mean=float(np.nanmean(est[:, s])), sd_measured=float(np.nanstd(est[:, s], ddof=1)), sd_theory=theory[s],
                 repetitions=reps) for s in range(smax + 1)]


def e01_tail_tasks(size=1.0):
    return [(m, lam, k, _n(size, 40000, 500)) for m in ("poisson", "geometric(0.5)", "Borel(0.3)") for lam in (2.0, 10.0)
            for k in (2, 4, 6, 8)]


def e01_tail(task):
    mark, lam, k, draws = task
    f = np.array([0.0, 1.0]) if mark == "poisson" else _MARKS[mark]()
    d = np.arange(f.size)
    y = int(np.ceil(lam * (f @ d) + k * np.sqrt(lam * (f @ d ** 2))))
    r = laws.tail(lam, f, y, draws, np.random.default_rng([SEED, 3, int(lam), k, len(mark)]))
    return [dict(marks=mark, lam=lam, standard_deviations=k, draws=draws, **r)]


def e01_normal_tasks(size=1.0):
    return [(name, 2.0 ** e) for name in ("N(1, 0.5²)", "Exp(1)", "N(0, 1)") for e in range(2, 13)]


def e01_normal(task):
    """sup |F - Phi| of the standardised CPP against |kappa_3| / (6 kappa_2^1.5 sqrt(2 pi))."""
    name, lam = task
    mark = {"N(1, 0.5²)": cp.gaussian(1.0, 0.5), "Exp(1)": cp.gamma(1.0, 1.0), "N(0, 1)": cp.gaussian(0.0, 1.0)}[name]
    k = cp.cumulants(lam, mark)
    n = np.arange(max(1, int(lam - 12 * np.sqrt(lam) - 10)), int(lam + 12 * np.sqrt(lam) + 30))
    w = stats.poisson.pmf(n, lam)
    t = np.linspace(-6, 6, 2401)
    y = k[0] + np.sqrt(k[1]) * t
    if name == "Exp(1)":
        F = w @ stats.gamma.cdf(y[None, :], n[:, None])
        jump = 0.0
    else:
        m, s = mark.params["mu"], mark.params["sd"]
        F = w @ stats.norm.cdf((y[None, :] - n[:, None] * m) / (s * np.sqrt(n[:, None])))
        jump = 0.0
    F = F + np.exp(-lam) * (y >= jump)
    k4 = lam * mark.raw_moment(4)
    return [dict(marks=name, lam=lam, sup_distance=float(np.abs(F - stats.norm.cdf(t)).max()),
                 first_order=laws.normal_error(k[1], k[2]), skewness=float(k[2] / k[1] ** 1.5),
                 excess_kurtosis=float(k4 / k[1] ** 2))]


def e01_haar_tasks(size=1.0):
    return [("CPP path", j, _n(size, 400000, 4000)) for j in range(1, 7)] + \
           [("line mosaic", j, _n(size, 300, 6)) for j in range(1, 6)]


def e01_haar(task):
    kind, j, reps = task
    L, rng = 2 ** j, np.random.default_rng([SEED, 4, j, len(kind)])
    if kind == "CPP path":
        lam = 1.0 / 16.0
        P = prior_theory.haar_profile(j)
        ex = prior_theory.haar_cpp(lam, (1.0 / 3.0, 1.0 / 5.0), j)                    # marks uniform on [-1, 1]
        N = rng.poisson(lam, (reps, L - 1))
        d = np.zeros(reps)
        for m in range(L - 1):                                   # sum of N uniform marks at gap m
            top = int(N[:, m].max())
            for q in range(1, top + 1):
                d -= P[m] * np.where(N[:, m] >= q, rng.uniform(-1, 1, reps), 0.0)
        z = N.sum(axis=1) == 0
        k = float(np.mean(d ** 4) / np.mean(d * d) ** 2 - 3.0)
        se_atom = math.sqrt(ex["atom"] * (1 - ex["atom"]) / reps)
        return [dict(kind=kind, level=j, block=L, atom_measured=float(z.mean()), atom=ex["atom"], atom_se=se_atom,
                     variance_measured=float(np.mean(d * d)), variance=ex["variance"], excess_kurtosis_measured=k,
                     excess_kurtosis=ex["excess_kurtosis"], samples=reps)]
    f, n = study_fields()["lines"], 96
    share = np.empty(reps)
    for r in range(reps):
        z = f.sample((n, n), rng)[:n // L * L, :n // L * L].reshape(n // L, L, n // L, L)
        share[r] = np.mean(z.max(axis=(1, 3)) == z.min(axis=(1, 3)))
    ex = prior_theory.mosaic_block_constant(f.params["tau"], j)
    return [dict(kind=kind, level=j, block=L, atom_measured=float(share.mean()), atom=ex,
                 atom_se=float(share.std(ddof=1) / math.sqrt(reps)), variance_measured="", variance="",
                 excess_kurtosis_measured="", excess_kurtosis="", samples=reps * (n // L) ** 2)]


# ===================================================================================== e02
def offset_laws() -> dict:
    return {"poisson": CompoundNoise("poisson"), "emccd": CompoundNoise("exponential", {"g": 1.0}),
            "gaussian": CompoundNoise("gaussian", {"alpha": 1.0, "sd": 0.5}),
            "borel0.3": CompoundNoise("borel", {"n": 0.3}), "borel0.5": CompoundNoise("borel", {"n": 0.5}),
            "geometric": CompoundNoise("geometric", {"theta": 0.4}),
            "emccd-read": CompoundNoise("exponential", {"g": 1.0}, 1.5)}


def e02_variance_tasks(size=1.0):
    return [(k, c, _n(size, 400000, 4000)) for k in offset_laws() for c in ("gat", "matched")]


def e02_variance(task):
    key, off, draws = task
    law = offset_laws()[key]
    a, a3, a4 = law.ratios
    T = MatchedVST(law, c="gat" if off == "gat" else None)
    x = np.unique(np.concatenate([np.geomspace(0.25, 256.0, 41), [2.0, 5.0, 20.0]]))
    m, v = T.moments(x)
    rng = np.random.default_rng([SEED, 5, list(offset_laws()).index(key), len(off)])
    out = []
    for xi, mi, vi in zip(x, m, v):
        row = dict(law=key, label=law.label, offset=off, c=T.offset, a=a, a3=a3, x=float(xi), mean=float(mi), variance=float(vi),
                   variance_simulated="", se="")
        if xi in (2.0, 5.0, 20.0):
            f = T.forward(law.sample(np.full(draws, xi), rng))
            row["variance_simulated"] = float(f.var(ddof=1))
            row["se"] = float(np.sqrt(max(np.mean((f - f.mean()) ** 4) - f.var() ** 2, 0.0) / draws))
        out.append(row)
    return out


def e02_flat_tasks(size=1.0):
    return [(k, x, _n(size, 200, 5)) for k in ("poisson", "emccd", "gaussian", "borel0.3", "geometric") for x in (5.0, 20.0)]


def e02_flat(task):
    """The matched offset from the first three cumulants of a flat field, without knowing the marks."""
    key, x, reps = task
    law, n = offset_laws()[key], 512 * 512
    a, a3, _ = law.ratios
    rng = np.random.default_rng([SEED, 6, list(offset_laws()).index(key), int(x)])
    c = []
    for _ in range(reps):
        y = law.sample(np.full(n, x), rng)
        k1, d = y.mean(), y - y.mean()
        c.append(laws.cumulant_offset(float(k1), float(np.mean(d * d)), float(np.mean(d ** 3))))
    return [dict(law=key, label=law.label, x=x, pixels=n, repetitions=reps, c_matched=matched_offset(a, a3), c_gat=0.375 * a,
                 c_mean=float(np.mean(c)), c_sd=float(np.std(c, ddof=1)))]


PEAKS = (4.0, 8.0, 16.0, 32.0, 64.0, 128.0)


def e02_denoise_tasks(size=1.0):
    names = [n for n, _ in dataset.load("test")]
    names = names if size >= 1 else names[::max(1, int(1 / size))][:4]
    return [(n, k) for n in names for k in ("poisson", "emccd", "borel0.3", "borel0.5")]


def e02_denoise(task):
    """Low-count denoising of the LR images: generalised Anscombe transform against the matched offset."""
    name, key = task
    img = dict(dataset.load("test"))[name]
    X = degrade(img, 2, "ideal", rounding=False)
    X = np.clip(X, 0, 255) / 255.0
    m, law = bundled("ideal", 2), offset_laws()[key]
    a = law.ratios[0]
    out = []
    for peak in PEAKS:
        x = peak * X
        y = law.sample(x, np.random.default_rng([SEED, 7, list(offset_laws()).index(key), int(peak), sum(map(ord, name))]))
        g, c = MatchedVST(law, c="gat", xmax=2.0 * peak + 8 * a), MatchedVST(law, xmax=2.0 * peak + 8 * a)
        est = {"noisy": y, "3a/8, closed-form inverse": denoise(y, m.bank, 2, a, law.sigma),
               "3a/8, exact inverse": denoise_vst(y, m.bank, 2, g.forward, g.inverse),
               "matched offset, exact inverse": denoise_vst(y, m.bank, 2, c.forward, c.inverse)}
        for meth, e in est.items():
            out.append(dict(image=name, family=name.split("_")[1], law=key, label=law.label, peak=peak, method=meth,
                            psnr=float(10 * np.log10(peak ** 2 / np.mean((e - x) ** 2))),
                            ssim=ssim(255.0 * X, np.clip(255.0 * e / peak, 0, 255)), bias=float(np.mean(e - x))))
    return out


# ===================================================================================== e03
TEST_CFG = HDPCPPConfig(K=4, m0=0.0, k0=0.5, a0=3.0, b0=1.0)
STATISTICS = ("alpha", "alpha^2", "gamma", "gamma^2", "segments", "states", "log(1 + lambda(1))", "tanh mu(1)", "log sigma2(1)")


def _statistics(r: dict) -> np.ndarray:
    s = r["scalars"]
    return np.stack([s["alpha"], s["alpha"] ** 2, s["gamma"], s["gamma"] ** 2, s["n_segments"], s["n_states"],
                     np.log1p(r["lam"][:, 0]), np.tanh(r["mu"][:, 0]), np.log(r["sig2"][:, 0])], axis=1)


def e03_geweke_tasks(size=1.0):
    return [(d, u, _n(size, 2000000, 4000)) for d in ("poisson", "geometric", "negbin") for u in ("exact", "release 1.0")]


def e03_geweke(task):
    dur, upd, iters = task
    cfg = replace(TEST_CFG, duration=dur, nb_learn_shape=dur == "negbin", exact_hyper=upd == "exact")
    G = _statistics(native.geweke(cfg, np.full(10, 2.0), iters, 10, seed=SEED % 1000))
    P = _statistics(native.prior(cfg, 10, G.shape[0], seed=SEED % 1000 + 1))
    B = 100
    b = G[:G.shape[0] // B * B].reshape(B, -1, G.shape[1]).mean(axis=1)
    out = []
    for i, name in enumerate(STATISTICS):
        se = math.hypot(b[:, i].std(ddof=1) / math.sqrt(B), P[:, i].std(ddof=1) / math.sqrt(P.shape[0]))
        out.append(dict(duration=dur, update=upd, statistic=name, prior=float(P[:, i].mean()), sampler=float(G[:, i].mean()),
                        se=se, z=float((G[:, i].mean() - P[:, i].mean()) / se), iterations=iters))
    return out


def e03_exact_tasks(size=1.0):
    return [(i, _n(size, 60000, 2000), _n(size, 3000, 200)) for i in range(_n(size, 45, 3))]


def e03_exact(task):
    """Samplers against the posterior by enumeration on a random problem with 7 bins and 3 states."""
    i, sweeps, py_sweeps = task
    rng = np.random.default_rng([SEED, 8, i])
    dur = ("poisson", "geometric", "negbin")[i % 3]
    cfg = HDPCPPConfig(K=3, m0=0.0, k0=0.2, a0=2.5, b0=0.2, duration=dur)
    lv, z = rng.normal(size=3), native.prior(cfg, 7, 1, int(rng.integers(1 << 30)))["paths"][0]
    st = NodeStats.from_data(lv[z][None, :] + 0.35 * rng.standard_normal((2, 7)))
    ref = exact.posterior(cfg, st, 24, 16)
    out = []
    for name in ("exact, C kernel", "exact, Python", "release 1.0, C kernel"):
        c = replace(cfg, exact_hyper=not name.startswith("release"))
        chains = []
        for ch in range(8 if "C kernel" in name else 4):
            m = HDPCPP(c, np.random.default_rng([SEED, 9, i, ch]))
            m.init_from_path(st, np.zeros(7, dtype=np.int64))
            if "C kernel" in name:
                r = native.run(m, st, sweeps, 500, 20)
                chains.append((r["boundary"], r["coassign"], r["mean"], r["scalars"]["alpha"].mean(), r["scalars"]["gamma"].mean()))
            else:
                b, co, mu, al, ga, n = np.zeros(7), np.zeros((7, 7)), np.zeros(7), 0.0, 0.0, 0
                for it in range(py_sweeps):
                    segs = m.sweep(st)
                    if it >= 200 or py_sweeps <= 200:
                        zz = path_from_segments(segs, 7)
                        b[[s[0] for s in segs[1:]]] += 1
                        co += zz[:, None] == zz[None, :]
                        mu += m.state.mu[zz]
                        al, ga, n = al + m.state.alpha, ga + m.state.gamma, n + 1
                chains.append((b / n, co / n, mu / n, al / n, ga / n))
        mean = [np.mean([c_[q] for c_ in chains], axis=0) for q in range(5)]
        se = np.std([c_[0] for c_ in chains], axis=0, ddof=1) / math.sqrt(len(chains))
        k = int(np.argmax(np.abs(mean[0] - ref["boundary"])))
        out.append(dict(problem=i, duration=dur, sampler=name, error_boundary=float(np.abs(mean[0] - ref["boundary"]).max()),
                        se_boundary=float(se[k]), error_coassignment=float(np.abs(mean[1] - ref["coassign"]).max()),
                        error_mean=float(np.abs(mean[2] - ref["mean"]).max()), error_alpha=float(mean[3] - ref["alpha"]),
                        error_gamma=float(mean[4] - ref["gamma"]), exact_alpha=ref["alpha"], exact_gamma=ref["gamma"],
                        paths=ref["paths"], sweeps=len(chains) * (sweeps if "C kernel" in name else py_sweeps)))
    return out


def e03_restart_tasks(size=1.0):
    n = _n(size, 4, 1)
    return [(d, u, b, _n(size, 25000, 1000)) for d in ("poisson", "geometric", "negbin") for u in ("exact", "release 1.0")
            for b in range(n)]


def e03_restart(task):
    """Independent runs from the truth: every parameter must keep its prior law.

    Parameters, path and data are drawn from the model and 50 sweeps are run from the true values.  Each
    parameter goes through its prior distribution function; with an invariant sweep the results are independent
    uniform numbers, so the test has exact p-values whatever the autocorrelation of the chain.
    """
    dur, upd, block, reps = task
    cfg = replace(TEST_CFG, duration=dur, nb_learn_shape=dur == "negbin", exact_hyper=upd == "exact")
    r = native.restart(cfg, np.full(10, 2.0), reps, 50, seed=SEED % 1000 + 17 * block + 1000 * ("poisson", "geometric", "negbin").index(dur))
    lam, sh = r["lam"][:, 0], r["r"][:, 0]
    u = {"alpha": stats.gamma.cdf(r["scalars"]["alpha"], cfg.a_alpha, scale=1 / cfg.b_alpha),
         "gamma": stats.gamma.cdf(r["scalars"]["gamma"], cfg.a_gamma, scale=1 / cfg.b_gamma),
         "lambda(1)": stats.gamma.cdf(lam, cfg.a_lam, scale=1 / cfg.b_lam) if dur == "poisson" else
         lam / (lam + (sh if dur == "negbin" else 1.0)),
         "mu(1)": stats.t.cdf(r["mu"][:, 0], 2 * cfg.a0, cfg.m0, math.sqrt(cfg.b0 / (cfg.a0 * cfg.k0))),
         "sigma2(1)": stats.invgamma.cdf(r["sig2"][:, 0], cfg.a0, scale=cfg.b0)}
    return [dict(duration=dur, update=upd, statistic=k, block=block, runs=reps, sweeps=50, mean=float(v.mean()),
                 ks=float(stats.kstest(v, "uniform").statistic),
                 counts=" ".join(str(c) for c in np.histogram(v, bins=20, range=(0.0, 1.0))[0])) for k, v in u.items()]


def e03_speed_tasks(size=1.0):
    return [(T, K, _n(size, 300, 10)) for T, K in ((7, 12), (10, 12), (24, 8), (100, 10))]


def e03_speed(task):
    T, K, n = task
    rng = np.random.default_rng([SEED, 11])
    st = NodeStats.from_data(np.repeat(rng.normal(size=T // 4 + 1), 4)[None, :T] + 0.3 * rng.standard_normal((4, T)))
    out = []
    for name in ("Python", "C kernel"):
        m = HDPCPP(HDPCPPConfig(K=K, m0=0.0, k0=0.1, b0=0.1), np.random.default_rng(1))
        m.init_from_path(st, np.zeros(T, dtype=np.int64))
        t0 = time.perf_counter()
        if name == "Python":
            for _ in range(n):
                m.sweep(st)
            dt = (time.perf_counter() - t0) / n
        else:
            native.library()
            t0 = time.perf_counter()
            native.run(m, st, 40 * n)
            dt = (time.perf_counter() - t0) / (40 * n)
        out.append(dict(bins=T, states=K, engine=name, microseconds_per_sweep=1e6 * dt))
    return out


def e03_filters_tasks(size=1.0):
    return [(s, d, u, seed, _n(size, 8000, 50)) for s in (2, 3) for d in ("ideal", "bicubic")
            for u in ("exact", "release 1.0") for seed in (1, 2, 3)]


@lru_cache(maxsize=4)
def _t91(scale: int, degradation: str, J: int = 28):
    spec = FilterSpec.for_scale(scale)
    pairs = t91_gallery(scale, degradation, J)
    st = sum((risk.pair_statistics(X, Y, spec) for X, Y in pairs[1:]), risk.pair_statistics(*pairs[0], spec))
    return pairs, st, risk.least_squares_filter(st, spec)


def e03_filters(task):
    """The filters of the T91 gallery (real data) under both concentration updates."""
    s, deg, upd, seed, sweeps = task
    spec = FilterSpec.for_scale(s)
    pairs, st, (a_ls, sse, _) = _t91(s, deg)
    cfg = FilterLearningConfig(sweeps_per_pair=sweeps, engine="native")
    cfg.hdp.exact_hyper = upd == "exact"
    r = learn_filter(pairs, spec, cfg, np.random.default_rng(seed))
    a = spec.normalised(r.c)
    test = [lr_hr(Y, s, deg) for _n_, Y in benchmark("Set5") + benchmark("Set14")]
    h = spec.half_to_full(r.c)
    return [dict(scale=s, degradation=deg, update=upd, seed=seed, sweeps_per_pair=sweeps,
                 psnr=float(np.mean([psnr(Y, quantize(wzp(X, h, s)), s) for X, Y in test])), sse_ratio=st.sse(a) / sse,
                 alpha=float(np.mean(r.alpha_trace[-sweeps // 2:])), gamma=float(np.mean(r.gamma_trace[-sweeps // 2:])),
                 segments=float(np.mean(r.n_segments_trace[-sweeps // 2:])), seconds=r.seconds,
                 amplitude=" ".join(f"{v:.5f}" for v in a), boundary=" ".join(f"{v:.4f}" for v in r.boundary_prob))]


def e03_truncation_tasks(size=1.0):
    return [(n, g, K, _n(size, 200000, 4000)) for n in (5, 10, 20) for g in (1.0, 3.3) for K in (6, 12, 24, 48, 96)]


def e03_truncation(task):
    """Weak limit with K atoms against the Dirichlet process: exact distance, first order, simulation.

    The distance is the difference of the probabilities of the event {P_K > P_infinity}; both are simulated.
    """
    n, g, K, draws = task
    r = prior_theory.truncation(n, g, K)
    rng = np.random.default_rng([SEED, 24, n, int(10 * g), K])
    more = {b for b, v in r["ratio"].items() if v > 1.0}
    hit = np.empty(2)
    for q in range(2):
        if q == 0:                                               # labels from Dir(gamma / K): Polya urn on K atoms
            lab = np.empty((draws, n), dtype=np.int64)
            cnt = np.zeros((draws, K))
            for i in range(n):
                w = np.cumsum(cnt + g / K, axis=1)
                lab[:, i] = (rng.random(draws)[:, None] * w[:, -1:] > w).sum(axis=1)
                cnt[np.arange(draws), lab[:, i]] += 1
        else:                                                    # Chinese restaurant: copy an earlier label or open one
            lab = np.empty((draws, n), dtype=np.int64)
            for i in range(n):
                new = rng.random(draws) < g / (g + i)
                src = rng.integers(0, max(i, 1), draws)
                lab[:, i] = np.where(new, i, lab[np.arange(draws), src] if i else 0)
        cnt = np.zeros((draws, max(K, n)), dtype=np.int64)
        np.add.at(cnt, (np.repeat(np.arange(draws), n), lab.ravel()), 1)
        types, c = np.unique(-np.sort(-cnt, axis=1)[:, :n], axis=0, return_counts=True)
        hit[q] = sum(int(k) for t, k in zip(types, c) if tuple(int(v) for v in t if v) in more) / draws
    se = math.sqrt((hit[0] * (1 - hit[0]) + hit[1] * (1 - hit[1])) / draws)
    return [dict(labels=n, gamma=g, K=K, tv=r["tv"], first_order=r["first_order"], simulated=float(hit[0] - hit[1]), se=se, draws=draws)]


def e03_atoms_tasks(size=1.0):
    return [(s, d, K, _n(size, 8000, 50)) for s in (2, 3) for d in ("ideal", "bicubic") for K in (4, 6, 8, 12, 24, 48)]


def e03_atoms(task):
    """The filters of the T91 gallery (real data) with K atoms."""
    s, deg, K, sweeps = task
    spec = FilterSpec.for_scale(s)
    pairs, st, (_a, sse, _) = _t91(s, deg)
    cfg = FilterLearningConfig(sweeps_per_pair=sweeps, engine="native")
    cfg.hdp.K = K
    r = learn_filter(pairs, spec, cfg, np.random.default_rng(1))
    a = spec.normalised(r.c)
    test = [lr_hr(Y, s, deg) for _n_, Y in benchmark("Set5") + benchmark("Set14")]
    h = spec.half_to_full(r.c)
    return [dict(scale=s, degradation=deg, K=K, sweeps_per_pair=sweeps, psnr=float(np.mean([psnr(Y, quantize(wzp(X, h, s)), s) for X, Y in test])),
                 sse_ratio=st.sse(a) / sse, segments=float(np.mean(r.n_segments_trace[-sweeps // 2:])),
                 gamma=float(np.mean(r.gamma_trace[-sweeps // 2:])), amplitude=" ".join(f"{v:.5f}" for v in a))]


# ===================================================================================== e04
def e04_detection_tasks(size=1.0):
    return [(N, k0, _n(size, 20000, 200)) for N in (1, 2, 4, 8, 16, 32, 64) for k0 in (1e-3, 0.1)]


def e04_detection(task):
    N, k0, reps = task
    rng = np.random.default_rng([SEED, 12, N, int(1e4 * k0)])
    half = float(detect.smallest_detectable(N, N, k0))
    out = []
    for t in (0.0, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0):
        d = t * half
        dh = d + rng.standard_normal(reps) * math.sqrt(2.0 / N)
        keep = float(np.mean(detect.log_bayes_factor(dh, N, N, 1.0, k0) > 0))
        p = float(detect.detection_probability(d, N, N, k0))
        out.append(dict(observations_per_side=N, k0=k0, delta_over_sigma=d, relative_to_threshold=t, threshold=half,
                        price=float(detect.price(N, N, k0)), detected=keep, closed_form=p,
                        se=math.sqrt(max(p * (1 - p), 1e-12) / reps), repetitions=reps))
    return out


def e04_posterior_tasks(size=1.0):
    return [(J, _n(size, 120, 4)) for J in (1, 2, 4, 8, 16, 28)]


def e04_posterior(task):
    """The boundary of the full model (method's hyper-parameters, unknown variances): exact posterior, 4 + 4 bins."""
    J, reps = task
    cfg = HDPCPPConfig(K=3, resample_hyper=False)
    sig = math.sqrt(cfg.b0 / (cfg.a0 - 1.0))
    none = NodeStats(np.zeros(8), np.zeros(8), np.zeros(8), np.zeros(8), np.zeros(8))
    pr = exact.posterior(cfg, none, 24)
    w, Z = pr["weights"], pr["z"]
    split = int(np.flatnonzero((Z == [0, 0, 0, 0, 1, 1, 1, 1]).all(axis=1))[0])
    flat = int(np.flatnonzero((Z == 0).all(axis=1))[0])
    odds = float(np.log(w[split] / w[flat]))
    N = 4 * J
    extra = float(detect.variance_price(N, N, sig, cfg.a0, cfg.b0))
    half = float(detect.smallest_detectable(N, N, cfg.k0, odds - extra))
    rng = np.random.default_rng([SEED, 13, J])
    out = []
    for t in (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        p = np.empty(reps)
        for r in range(reps):
            y = 1.0 + sig * rng.standard_normal((J, 8))
            y[:, 4:] += t * half * sig
            p[r] = exact.posterior(cfg, NodeStats.from_data(y), 12)["boundary"][4]
        out.append(dict(pairs=J, observations_per_side=N, delta_over_sigma=t * half, relative_to_threshold=t,
                        prior_log_odds=odds, price_mean=float(detect.price(N, N, cfg.k0)), price_variance=extra,
                        threshold=half, posterior_boundary=float(p.mean()),
                        detected=float(np.mean(p > 0.5)), se=float(np.std(p > 0.5, ddof=1) / math.sqrt(reps)),
                        closed_form=float(detect.detection_probability(t * half, N, N, cfg.k0, odds - extra)), repetitions=reps))
    return out


def e04_filters_tasks(size=1.0):
    return [(s, d) for s in (2, 3) for d in ("ideal", "bicubic")]


def e04_filters(task):
    """Evidence for every possible boundary of the learned filters (real data): split or merge at bin t."""
    from ..hdp import nig_log_evidence
    s, deg = task
    d = np.load(MODELS / f"filter_learning_{deg}_x{s}.npz")
    spec, cfg = FilterSpec.for_scale(s), HDPCPPConfig()
    free = spec.free
    Y, var = d["pair_amplitudes"][:, free], d["pair_variances"]
    st = NodeStats.from_data(Y, np.median(var) / var)
    z = d["final_path"].astype(int)

    def ev(bins):
        return float(nig_log_evidence(st.n[bins].sum(), st.sw[bins].sum(), st.swy[bins].sum(), st.swyy[bins].sum(),
                                      st.slogw[bins].sum(), cfg.m0, cfg.k0, cfg.a0, cfg.b0))
    out = []
    for t in range(1, free.size):
        a = t
        while a > 0 and z[a - 1] == z[t - 1]:
            a -= 1
        b = t
        while b < free.size and z[b] == z[t]:
            b += 1
        left, right = np.arange(a, t), np.arange(t, b)
        m1, m2 = (st.swy[q].sum() / st.sw[q].sum() for q in (left, right))
        out.append(dict(scale=s, degradation=deg, boundary_between=f"{free[t - 1]}-{free[t]}", left_bins=len(left),
                        right_bins=len(right), left_mean=float(m1), right_mean=float(m2),
                        log_bayes_factor=ev(left) + ev(right) - ev(np.concatenate([left, right])),
                        posterior_boundary=float(d["boundary_prob"][t])))
    return out


def e04_twin_tasks(size=1.0):
    return [(sig, b, _n(size, 15, 2), _n(size, 3000, 200)) for sig in (0.1, 0.2, 0.4, 0.8, 1.6) for b in range(_n(size, 8, 1))]


def e04_twin(task):
    """Denoising a compound Poisson path of 24 bins: the CPP prior against the linear estimate with its covariance."""
    sig, block, reps, sweeps = task
    T, K, lam = 24, 6, 4.0
    p = renewal.step_pmf("poisson", lam, 6 * T)
    C = prior_theory.same_state_probability(p, T, K)
    G = C @ np.linalg.inv(C + sig ** 2 * np.eye(T))
    rng = np.random.default_rng([SEED, 14, int(100 * sig), block])
    out = []
    for r in range(reps):
        lv = rng.standard_normal(K)
        starts = renewal.sample_segments(p, T, rng)
        z = np.empty(T, dtype=np.int64)
        k = int(rng.integers(K))
        for a, b in zip(starts, list(starts[1:]) + [T]):
            z[a:b] = k
            k = int(rng.choice([q for q in range(K) if q != k]))
        x = lv[z]
        y = x + sig * rng.standard_normal(T)
        row = dict(noise_sd=sig, replicate=block * reps + r, segments=len(starts), mse_data=float(np.mean((y - x) ** 2)),
                   mse_linear=float(np.mean((G @ y - x) ** 2)), mse_linear_theory=float(np.trace(C - G @ C) / T))
        for name, dur in (("cpp", "poisson"), ("hmm", "geometric")):
            cfg = HDPCPPConfig(K=10, m0=0.0, k0=sig ** 2, a0=3.0, b0=2.0 * sig ** 2, duration=dur, a_lam=1.0, b_lam=0.25)
            st = NodeStats.from_data(y[None, :])
            m = HDPCPP(cfg, np.random.default_rng([SEED, 15, block, r]))
            m.init_from_path(st, np.zeros(T, dtype=np.int64))
            row[f"mse_{name}"] = float(np.mean((native.run(m, st, sweeps, sweeps // 5)["mean"] - x) ** 2))
        out.append(row)
    return out


# ===================================================================================== e05
def e05_durations_tasks(size=1.0):
    return [(t, r, _n(size, 1500, 100)) for t in ("poisson", "negbin", "geometric") for r in range(_n(size, 60, 2))]


def e05_durations(task):
    """The step-law study of docs/10, Sect. 10.12, with the exact sampler (C kernel) and more data sets."""
    truth, rep, sweeps = task
    Y, _z, bnd = hsmm_data(truth, 100, np.random.default_rng(500 + rep))
    ntrue, st, out = int(bnd.sum()) + 1, NodeStats.from_data(Y), []
    for key, _lab, opts in DURATIONS:
        m = HDPCPP(synthetic_config(opts), np.random.default_rng(900 + rep))
        m.init_from_path(st, np.zeros(st.T, dtype=np.int64))
        t0 = time.perf_counter()
        r = native.run(m, st, sweeps, sweeps // 3, 1)
        n_seg = r["scalars"]["n_segments"]
        occ = np.mean([np.mean(rr[np.unique(z, return_index=True)[1]]) for rr, z in zip(r["r"][::10], r["paths"][::10])])
        sc = segmentation_scores(r["boundary"][1:], bnd, ntrue, n_seg)
        out.append(dict(truth=truth, rep=rep, fit=key, true_segments=ntrue, mean_segments=float(n_seg.mean()), **sc,
                        mean_r=float(occ), seconds=time.perf_counter() - t0))
    return out


def e05_information_tasks(size=1.0):
    return [(t, lam, _n(size, 200000, 2000)) for t in ("poisson", "negbin", "geometric") for lam in (1.0, 2.0, 4.0, 8.0, 16.0)]


def e05_information(task):
    """Kullback-Leibler divergence per observed step from the true law to the closest member of the other families."""
    truth, lam, n = task
    dmax = int(lam * 40 + 80)
    p = renewal.step_pmf(truth, lam, dmax)
    rng = np.random.default_rng([SEED, 16, int(lam), len(truth)])
    d = rng.choice(p.size, size=n, p=p / p.sum())
    out = []
    for fam in ("poisson", "negbin", "geometric"):
        if fam == truth:
            continue
        lq, kl = prior_theory.closest_step(p, fam)
        q = renewal.step_pmf(fam, lq, dmax)
        lr = np.log(p[d]) - np.log(np.maximum(q[d], 1e-300))
        out.append(dict(truth=truth, lam=lam, model=fam, closest_lam=lq, kl_per_step=kl, mean_log_ratio=float(lr.mean()),
                        se=float(lr.std(ddof=1) / math.sqrt(n)), steps_for_3_nats=3.0 / kl, steps=n))
    return out


def e05_marginal_tasks(size=1.0):
    return [(a, b, _n(size, 400000, 4000)) for a, b in ((1.0, 0.5), (1.0, 0.25), (4.0, 1.0))]


def e05_marginal(task):
    """Length of the first segment under the prior: 1 + NB(a, b / (1 + b)), geometric for a = 1."""
    a, b, draws = task
    T, top = 60, 12
    cfg = replace(TEST_CFG, a_lam=a, b_lam=b)
    z = native.prior(cfg, T, draws, SEED % 997)["paths"]
    first = np.where((z != z[:, :1]).any(axis=1), (z != z[:, :1]).argmax(axis=1), T)
    p = prior_theory.marginal_step(a, b, T)
    return [dict(a_lam=a, b_lam=b, d=d, measured=float(np.mean(first == d)), closed_form=float(p[d]),
                 se=math.sqrt(p[d] * (1 - p[d]) / draws), draws=draws) for d in range(1, top + 1)]


# ===================================================================================== e06
METHODS = ("bicubic", "lanczos3", "ideal", "start", "hdpcpp_ll")


def e06_risk_tasks(size=1.0):
    return [(f, s, _n(size, 200, 4)) for f in study_fields() for s in (2, 3)]


def e06_risk(task):
    name, s, reps = task
    f, n = study_fields()[name], 96
    cc = class_covariance(name, (n, n), s)
    rng = np.random.default_rng([SEED, 17, list(study_fields()).index(name), s])
    Y = [f.sample((n, n), rng) for _ in range(reps)]
    out = []
    for deg in ("ideal", "bicubic"):
        X = [degrade(y, s, deg, rounding=False) for y in Y]
        m = bundled(deg, s)
        best = risk.optimal_filter(cc, m.spec, deg)[1]
        lm = risk.lmmse_risk(cc, deg)
        for meth in METHODS:
            e = np.array([np.mean((y - (wzp(x, m.h, s) if meth == "hdpcpp_ll" else baseline_upscale(x, s, meth))) ** 2)
                          for x, y in zip(X, Y)])
            r = risk.risk(cc, (m.spec, m.c) if meth == "hdpcpp_ll" else meth, deg)
            se = float(e.std(ddof=1) / math.sqrt(reps))
            out.append(dict(field=name, scale=s, degradation=deg, method=meth, exact_risk=r, measured=float(e.mean()), se=se,
                            z=float((e.mean() - r) / se), psnr_exact=risk.psnr_of(r), best_filter_risk=best, lmmse_risk=lm,
                            images=reps))
    return out


def e06_filters_tasks(size=1.0):
    return [(s, d, k) for s in (2, 3) for d in ("ideal", "bicubic")
            for k in ("start", "learned", "T91 least squares", "lines", "leaves", "boolean", "grid", "power 1/w^2",
                      "power 1/w^3", "power 1/w^4")]


def e06_filters(task):
    """The filter that a field asks for (no image used), next to what the method learns from T91."""
    from .fields import power_spectrum
    s, deg, kind = task
    spec = FilterSpec.for_scale(s)
    _, st, (a_ls, sse, _) = _t91(s, deg)
    tag = SYNTHETIC
    if kind == "start":
        a = spec.normalised(daub8_start(spec))
    elif kind == "learned":
        a, tag = spec.normalised(bundled(deg, s).c), REAL
    elif kind == "T91 least squares":
        a, tag = a_ls, REAL
    elif kind.startswith("power"):
        cc = risk.ClassCovariance.diagonal(power_spectrum((96, 96), float(kind[-1]), 0.06), s)
        a = risk.optimal_filter(cc, spec, deg)[0]
    else:
        a = risk.optimal_filter(class_covariance(kind, (96, 96), s), spec, deg)[0]
    r = st.sse(a) / st.pixels
    return [dict(scale=s, degradation=deg, filter=kind, source=tag, sse_ratio_t91=st.sse(a) / sse, mse_t91=r,
                 loss_db_t91=float(10 * np.log10(st.sse(a) / sse)), amplitude=" ".join(f"{v:.5f}" for v in a))]


def e06_spectrum_tasks(size=1.0):
    return [28]


def e06_spectrum(task):
    """Radially averaged power spectrum of the T91 training images (real data) and its local slope."""
    from scipy.fft import dctn
    from ..datasets import gallery_files
    from ..imageio_utils import load_y
    edges = np.geomspace(0.06, np.pi, 13)
    num, cnt = np.zeros(12), np.zeros(12)
    for f in gallery_files(task):
        Y = np.asarray(load_y(f), dtype=np.float64)
        S = dctn(Y - Y.mean(), norm="ortho") ** 2
        w = np.hypot(np.pi * np.arange(Y.shape[0])[:, None] / Y.shape[0], np.pi * np.arange(Y.shape[1])[None, :] / Y.shape[1])
        k = np.digitize(w, edges) - 1
        ok = (k >= 0) & (k < 12)
        num += np.bincount(k[ok], S[ok], 12)
        cnt += np.bincount(k[ok], minlength=12)
    P, mid = num / cnt, np.sqrt(edges[1:] * edges[:-1])
    fit = lambda m: float(np.polyfit(np.log(mid[m]), np.log(P[m]), 1)[0])
    low, high = fit(mid < np.pi / 4), fit(mid > np.pi / 4)
    return [dict(images=task, frequency=float(m), power=float(q), slope_below_quarter=low, slope_above_quarter=high) for m, q in zip(mid, P)]


# ===================================================================================== e07
def e07_tasks(size=1.0):
    return [(f, 48, v, b, _n(size, 10, 1)) for f in ("gauss-lines", "lines", "leaves") for v in (0.0, 100.0)
            for b in range(_n(size, 10, 1))]


JS = (1, 2, 4, 8, 16, 32, 64)


def _hdp_filter(A: np.ndarray, V: np.ndarray, spec: FilterSpec, rng, sweeps: int = 2000) -> np.ndarray:
    """Posterior mean of the HDP-CPP given the per-pair amplitudes A (J, T) and Laplace variances V."""
    from ..filters import two_state_seed
    seen = np.isfinite(V)
    if not seen.any():                                           # no image with an edge: the start
        return spec.normalised(daub8_start(spec))[spec.free]
    st = NodeStats.from_data(A, np.median(V[seen]) / V)
    m = HDPCPP(HDPCPPConfig(), rng)
    m.init_from_path(st, two_state_seed(spec)[spec.free])
    return native.run(m, st, sweeps, sweeps // 4)["mean"]


def e07_learning(task):
    """Excess risk of the filter learned from J pairs of n x n pixels, measured with the exact risk.

    "own": the Laplace precision of a pair with its own residual variance (the method); "common": one residual
    variance for all pairs, the weights of the pooled least-squares filter to first order.
    """
    name, n, v, block, reps = task
    spec, s, deg = FilterSpec.for_scale(2), 2, "ideal"
    f = study_fields()[name]
    cc = class_covariance(name, (n, n), s)
    pop = risk.population_statistics(cc, spec, deg, v)
    R = risk.optimal_filter(cc, spec, deg, v)[1]
    rng = np.random.default_rng([SEED, 18, list(study_fields()).index(name), n, int(v), block])
    free = spec.free
    full = lambda af: risk._fixed_amplitude(spec, af)
    start = pop.sse(spec.normalised(daub8_start(spec))) / pop.pixels - R
    out = []
    for r in range(reps):
        sts, A, V, C = [], [], [], []
        for _ in range(max(JS)):
            Y = f.sample((n, n), rng) - f.mean
            X = degrade(Y, s, deg, rounding=False)
            if v > 0:
                X = X + math.sqrt(v) * rng.standard_normal(X.shape)
            q = risk.pair_statistics(X, Y, spec)
            a, sse, cov = risk.least_squares_filter(q, spec)
            sts.append(q)
            A.append(a[free])
            V.append(np.maximum(np.diag(cov), 1e-300))            # infinite for an image without an edge
            C.append(V[-1] / max(sse / (q.pixels - free.size), 1e-300))
        A, V, C, tot, done = np.array(A), np.array(V), np.array(C), None, 0
        first = spec.normalised(daub8_start(spec))[free]
        mean = lambda W, J: full((A[:J] / W[:J]).sum(0) / (1.0 / W[:J]).sum(0) if np.isfinite(W[:J]).any() else first)
        for J in JS:
            for q in sts[done:J]:
                tot = q if tot is None else tot + q
            done = J
            est = {"least squares": risk.least_squares_filter(tot, spec)[0],
                   "weighted mean, own": mean(V, J), "weighted mean, common": mean(C, J),
                   "HDP-CPP, own": full(_hdp_filter(A[:J], V[:J], spec, rng)),
                   "HDP-CPP, common": full(_hdp_filter(A[:J], C[:J], spec, rng))}
            for e, a in est.items():
                out.append(dict(field=name, pixels=n, noise_variance=v, J=J, estimator=e, replicate=block * reps + r,
                                excess=pop.sse(a) / pop.pixels - R, best_risk=R, start_excess=start))
    return out


def e07_theory_tasks(size=1.0):
    return [(f, 48, v, _n(size, 3000, 60)) for f in ("gauss-lines", "lines", "leaves") for v in (0.0, 100.0)]


def e07_theory(task):
    """tr(H^-1 V) / (2 J): V for the Gaussian field in closed form, and V measured on images of the field itself."""
    name, n, v, reps = task
    spec = FilterSpec.for_scale(2)
    f, cc = study_fields()[name], class_covariance(name, (n, n), 2)
    L = risk.excess_risk_rate(cc, spec, "ideal", v)
    rng = np.random.default_rng([SEED, 19, list(study_fields()).index(name), n, int(v)])
    g, over, flat = np.empty((reps, spec.free.size)), np.empty(reps), np.empty(reps)
    for r in range(reps):
        Y = f.sample((n, n), rng) - f.mean
        X = degrade(Y, 2, "ideal", rounding=False)
        if v > 0:
            X = X + math.sqrt(v) * rng.standard_normal(X.shape)
        q = risk.pair_statistics(X, Y, spec)
        g[r] = q.gradient(L["a"])[spec.free]
        flat[r] = np.ptp(Y) == 0                                 # an image without an edge
        over[r] = 1.0 if flat[r] else q.sse(L["a"]) / max(risk.least_squares_filter(q, spec)[1], 1e-300)
    Hi = np.linalg.inv(L["H"])
    V = np.cov(g.T)
    per = np.einsum("ri,ij,rj->r", g - g.mean(0), Hi, g - g.mean(0)) / (2.0 * n * n)
    return [dict(field=name, pixels=n, noise_variance=v, best_risk=L["risk"], rate_gaussian=L["rate"],
                 rate_field=float(np.trace(Hi @ V)) / (2.0 * n * n), rate_field_se=float(per.std(ddof=1) / math.sqrt(reps)),
                 images=reps, share_without_edge=float(np.mean(flat)), best_own_fit=float(over.max()))]


def e07_gallery_tasks(size=1.0):
    return [(s, d, J, _n(size, 1000, 20)) for s in (2, 3) for d in ("ideal", "bicubic") for J in (1, 2, 4, 8, 16, 28, 64)]


def e07_gallery(task):
    """Learning curves on T91 (real data): the population is the empirical law of the 91 images.

    J pairs are drawn with replacement; the pooled least-squares filter and the filter with the highest mean PSNR are
    judged on all 91 images, by the pooled error and by the mean PSNR, and compared with the sandwich formula

        R(a_J) - R(a*) ~ [R(a+) - R(a*)] + tr(H G^-1 V G^-1) / (2 J),

    a+ the limit of the estimator, G and V the mean Hessian and the covariance of the gradient of its own criterion
    (Theorem 15; for least squares a+ = a*, G = H).
    """
    s, deg, J, reps = task
    spec, n91 = FilterSpec.for_scale(s), 91
    sts = [risk.pair_statistics(X, Y, spec) for X, Y in t91_gallery(s, deg, n91)]
    tot, free = sum(sts[1:], sts[0]), spec.free
    ix = np.ix_(free, free)
    ls, mp = risk.least_squares_filter(tot, spec)[0], risk.mean_psnr_filter(sts, spec)
    sse, H = tot.sse(ls), tot.hessian(ls)[ix] / n91
    rate, bias = {}, {"least squares": 0.0, "mean-PSNR filter": tot.sse(mp) / sse - 1.0}
    V = np.cov(np.array([q.gradient(ls)[free] for q in sts]).T, bias=True)
    rate["least squares"] = float(np.trace(np.linalg.inv(H) @ V)) / 2.0
    g, G = [], 0.0
    for q in sts:                                                                  # n log SSE: gradient and Hessian
        E, d = q.sse(mp), q.gradient(mp)[free]
        g.append(q.pixels * d / E)
        G = G + q.pixels * (q.hessian(mp)[ix] / E - np.outer(d, d) / E ** 2) / n91
    Gi = np.linalg.inv(G)
    rate["mean-PSNR filter"] = float(np.trace(H @ Gi @ np.cov(np.array(g).T, bias=True) @ Gi)) / 2.0
    top, start = risk.mean_psnr(sts, mp), tot.sse(spec.normalised(daub8_start(spec)))
    rng, db = np.random.default_rng([SEED, 23, s, len(deg), J]), lambda r: float(10.0 * np.log10(r))
    ex, mean_loss = {e: np.empty(reps) for e in rate}, {e: np.empty(reps) for e in rate}
    for r in range(reps):
        k = [sts[i] for i in rng.integers(n91, size=J)]
        for e, a in (("least squares", risk.least_squares_filter(sum(k[1:], k[0]), spec, ls)[0]), ("mean-PSNR filter", risk.mean_psnr_filter(k, spec, tol=1e-7))):
            ex[e][r], mean_loss[e][r] = tot.sse(a) / sse - 1.0, top - risk.mean_psnr(sts, a)
    return [dict(scale=s, degradation=deg, J=J, estimator=e, mse_best=sse / tot.pixels, loss_db_theory=db(1.0 + bias[e] + rate[e] * n91 / (J * sse)),
                 loss_db_measured=db(1.0 + ex[e].mean()), se_db=float(4.343 * ex[e].std(ddof=1) / math.sqrt(reps)), loss_db_median=db(1.0 + np.median(ex[e])),
                 loss_db_limit=db(1.0 + bias[e]), loss_mean_psnr_db=float(mean_loss[e].mean()), loss_db_start=db(start / sse), repetitions=reps) for e in rate]


def e07_weights_tasks(size=1.0):
    return [(s, d, J, _n(size, 8000, 50)) for s in (2, 3) for d in ("ideal", "bicubic") for J in (2, 4, 8, 28)]


def e07_weights(task):
    """What the weights of the pairs stand for, on the T91 gallery (real data): Theorem 15 (d).

    Four filters from the first J pairs, judged by two criteria on all 28: the pooled error (least squares is best)
    and the mean PSNR over the images (the likelihood with one noise level per pair).
    """
    s, deg, J, sweeps = task
    spec = FilterSpec.for_scale(s)
    pairs = t91_gallery(s, deg, 28)
    sts = [risk.pair_statistics(X, Y, spec) for X, Y in pairs]
    tot = sum(sts[1:], sts[0])
    best_ls, best_mp = risk.least_squares_filter(tot, spec)[0], risk.mean_psnr_filter(sts, spec)
    est = {"least squares": risk.least_squares_filter(sum(sts[1:J], sts[0]), spec)[0], "mean-PSNR filter": risk.mean_psnr_filter(sts[:J], spec)}
    for w in ("own", "common"):
        cfg = FilterLearningConfig(sweeps_per_pair=sweeps, engine="native", pair_variance=w)
        est[f"HDP-CPP, {w}"] = spec.normalised(learn_filter(pairs[:J], spec, cfg, np.random.default_rng(1)).c)
    test = [lr_hr(Y, s, deg) for _n_, Y in benchmark("Set5") + benchmark("Set14")]
    out = []
    for e, a in est.items():
        h = spec.half_to_full(spec.from_normalised(a))
        out.append(dict(scale=s, degradation=deg, J=J, estimator=e, sweeps_per_pair=sweeps,
                        loss_pooled_db=float(10 * np.log10(tot.sse(a) / tot.sse(best_ls))),
                        loss_mean_psnr_db=risk.mean_psnr(sts, best_mp) - risk.mean_psnr(sts, a),
                        distance_ls=float(np.max(np.abs(a - best_ls))), distance_mean_psnr=float(np.max(np.abs(a - best_mp))),
                        psnr_test=float(np.mean([psnr(Y, quantize(wzp(X, h, s)), s) for X, Y in test]))))
    return out


# ===================================================================================== e08
def e08_tasks(size=1.0):
    return [(k, g, d, b, _n(size, 10, 1)) for k in ("lines", "grid", "leaves", "boolean") for g in (False, True)
            for d in ("ideal", "bicubic") for b in range(_n(size, 4, 1))]


def e08_twins(task):
    """The detail path on edges and on the Gaussian field with exactly the same covariance."""
    base, gaussian, deg, block, reps = task
    name = f"gauss-{base}" if gaussian else base
    f, n, s = study_fields()[name], 144, 2
    cc, m = class_covariance(name, (n, n), s), bundled(deg, s)
    lm, ll = risk.lmmse_risk(cc, deg), risk.risk(cc, (m.spec, m.c), deg)
    best = risk.optimal_filter(cc, m.spec, deg)[1]
    rng = np.random.default_rng([SEED, 20, list(study_fields()).index(name), block])
    out = []
    for r in range(reps):
        Y = f.sample((n, n), rng)
        X = degrade(Y, s, deg, rounding=False)
        e = lambda y: float(np.mean((Y - y) ** 2))
        out.append(dict(covariance=base, field="Gaussian twin" if gaussian else "edges", degradation=deg,
                        image=block * reps + r, mse_bicubic=e(baseline_upscale(X, s, "bicubic")),
                        mse_dct=e(baseline_upscale(X, s, "ideal")), mse_ll=e(m.upscale(X, details=False)),
                        mse_full=e(m.upscale(X)), rho=float(np.mean(m.last_rho)), exact_ll=ll, best_filter=best, lmmse=lm))
    return out


# ===================================================================================== e09
def noise_laws() -> dict:
    return {"poisson": CompoundNoise("poisson"), "poisson-read": CompoundNoise("poisson", {"alpha": 1.0}, 4.0),
            "scaled4": CompoundNoise("poisson", {"alpha": 4.0}), "emccd-read": CompoundNoise("exponential", {"g": 1.0}, 3.0),
            "afterpulse": CompoundNoise("borel", {"n": 0.3})}


def e09_estimation_tasks(size=1.0):
    return [(f, k, _n(size, 100, 4)) for f in ("ramp", "lines", "leaves", "power") for k in noise_laws()]


def e09_estimation(task):
    name, key, reps = task
    law, n = noise_laws()[key], 256
    a, s2 = law.ratios[0], law.sigma ** 2
    rng = np.random.default_rng([SEED, 21, ("ramp", "lines", "leaves", "power").index(name), list(noise_laws()).index(key)])
    out = []
    for r in range(reps):
        if name == "ramp":
            x = np.tile(np.linspace(16.0, 240.0, n), (n, 1))
        else:
            x = np.maximum(study_fields()[name].sample((n, n), rng), 0.0)
        e = noise_theory.estimate_noise(law.sample(x, rng))
        cr = np.sqrt(np.diag(noise_theory.cramer_rao(noise_theory.block_statistics(x)[0].clip(1e-3), a, max(s2, 1e-3))))
        m = float(x.mean())
        out.append(dict(field=name, law=key, label=law.label, replicate=r, a=a, sigma2=s2, a_hat=e.a, sigma2_hat=e.sigma2,
                        variance_ratio=float(e.variance(m) / law.variance(m)), crb_a=float(cr[1]), crb_sigma2=float(cr[0]),
                        share=e.share))
    return out


def e09_blind_tasks(size=1.0):
    syn = [("synthetic", n) for n, _ in dataset.load("test")]
    try:
        real = [(ds, n) for ds in ("Set5", "Set14") for n, _ in benchmark(ds)]
    except FileNotFoundError:
        real = []
    every = max(1, int(round(1 / size))) if size < 1 else 1
    return [(d, n, k) for d, n in (syn + real)[::every] for k in ("clean", "poisson", "poisson-read", "emccd-read")]


@lru_cache(maxsize=4)
def _bank(ds: str) -> dict:
    return dict(dataset.load("test")) if ds == "synthetic" else dict(benchmark(ds))


def e09_blind(task):
    """Up-scaling x2 of a noisy LR image: no denoising, known noise, noise estimated from the image."""
    ds, name, key = task
    X, Y = lr_hr(_bank(ds)[name], 2, "ideal")
    m = bundled("ideal", 2)
    rng = np.random.default_rng([SEED, 22, sum(map(ord, ds + name)), len(key)])
    if key == "clean":
        Xn, a, sr, label = X, 0.0, 0.0, "no noise"
    else:
        law = noise_laws()[key]
        Xn, a, sr, label = law.sample(X, rng), law.ratios[0], law.sigma, law.label
    est = {"bicubic": baseline_upscale(Xn, 2, "bicubic"), "no denoising": m.upscale(Xn)}
    if key != "clean":
        est["known noise"] = m.upscale(Xn, noise={"a": a, "sigma_r": sr})
    est["estimated noise"] = m.upscale(Xn, noise="auto")
    e = m.last_noise
    mean = float(X.mean())
    ratio = (e["a"] * mean + e["sigma_r"] ** 2) / (a * mean + sr ** 2) if key != "clean" else ""
    return [dict(dataset=ds, image=name, law=key, label=label, method=k, psnr=psnr(Y, quantize(v), 2),
                 ssim=ssim(Y, quantize(v), 2), a_hat=e["a"], sigma_r_hat=e["sigma_r"], variance_ratio=ratio)
            for k, v in est.items()]


# ===================================================================================== e10
def e10_benchmark_tasks(size=1.0):
    names = [("test", n) for n, _ in dataset.load("test")] + [("charts", n) for n, _ in dataset.load("charts")]
    every = max(1, int(round(1 / size))) if size < 1 else 1
    return [(sp, n, s, d) for sp, n in names[::every] for s in (2, 3) for d in ("ideal", "bicubic")]


def e10_benchmark(task):
    split, name, s, deg = task
    X, Y = lr_hr(dict(dataset.load(split))[name], s, deg)
    m = bundled(deg, s)
    out = []
    corrected = "three-scales" if deg == "ideal" else "calibrated"
    for meth in ("bicubic", "lanczos3", "ideal", "start", "hdpcpp_ll", "hdpcpp", "hdpcpp_corrected_gains"):
        if meth.startswith("hdpcpp"):
            y = m.upscale(X, details=meth != "hdpcpp_ll", gains=corrected if meth.endswith("gains") else "two-scales")
        else:
            y = baseline_upscale(X, s, meth)
        y = quantize(y)
        out.append(dict(split=split, image=name, family=name[4:].rsplit("_", 1)[0] if split == "test" else name[4:], scale=s,
                        degradation=deg, method=meth, psnr=psnr(Y, y, s), ssim=ssim(Y, y, s)))
    return out


def train_config(scale: int, degradation: str) -> ModelConfig:
    """The full budget of the bundled models with the exact updates and the fast filter engine."""
    cfg = ModelConfig(scale=scale, degradation=degradation)
    cfg.filter.engine = "native"
    return cfg


def e10_train_tasks(size=1.0):
    return [(t, s, d, size) for t in ("synthetic", "T91") for s in (2, 3) for d in ("ideal", "bicubic")]


def e10_train(task):
    """Train on the synthetic gallery (kept in models/) and, for comparison, on T91 with the same settings."""
    train, s, deg, size = task
    cfg = train_config(s, deg)
    if size < 1:
        cfg.filter.sweeps_per_pair, cfg.interscale.sweeps, cfg.interscale.burn_in = 100, 20, 10
        cfg.interscale.n_per_relation = 5000
    pairs = dataset.gallery(s, deg) if train == "synthetic" else t91_gallery(s, deg, 28)
    m = Model.train(pairs, cfg)
    m.meta["training_data"] = "data/synthetic/train (synthetic)" if train == "synthetic" else "T91 (real)"
    m.meta["data_tag"] = SYNTHETIC if train == "synthetic" else REAL
    return m


def e10_transfer_tasks(size=1.0):
    sets = ("Set5", "Set14", "B100") if size >= 1 else ("Set5",)
    return [(ds, s, d) for ds in sets for s in (2, 3) for d in ("ideal", "bicubic")]


def e10_transfer(task, models: dict):
    """Real test images, models trained on synthetic or on real pairs."""
    ds, s, deg = task
    out = []
    for name, img in benchmark(ds):
        X, Y = lr_hr(img, s, deg)
        base = {"bicubic": baseline_upscale(X, s, "bicubic"), "ideal (DCT)": baseline_upscale(X, s, "ideal")}
        for k, v in base.items():
            out.append(dict(dataset=ds, image=name, scale=s, degradation=deg, train="none", method=k,
                            psnr=psnr(Y, quantize(v), s), ssim=ssim(Y, quantize(v), s)))
        for train, m in models.items():
            for meth, det in (("LL path", False), ("full", True)):
                y = quantize(m.upscale(X, details=det))
                out.append(dict(dataset=ds, image=name, scale=s, degradation=deg, train=train, method=meth,
                                psnr=psnr(Y, y, s), ssim=ssim(Y, y, s)))
    return out


# ===================================================================================== e11
BLURS = (0.0, 0.5, 1.0, 1.5, 2.0)


def scale_field(name: str, blur: float, n: int, rng) -> np.ndarray:
    """HR image of n x n pixels made like an LR image: drawn on a grid of half the spacing, low-pass, decimated.

    The three images of a pair of relations then come from one continuous field by the same sampling at the spacings
    1, 2 and 4.  ``blur``: standard deviation, in HR pixels, of a Gaussian blur of the continuous field.
    """
    from scipy.fft import dctn, idctn
    fine = {"lines": Field("lines", {"tau": 0.05}), "leaves": Field("leaves", {"rmin": 1.0, "rmax": 160.0}),
            "gauss-lines": twin(Field("lines", {"tau": 0.05}))}[name]
    Z = fine.sample((2 * n, 2 * n), rng)
    if blur > 0:
        w = np.pi * np.arange(2 * n) / (2 * n)
        g = np.exp(-0.5 * (2.0 * blur * w) ** 2)
        Z = idctn(dctn(Z, norm="ortho") * g[:, None] * g[None, :], norm="ortho")
    return degrade(Z, 2, "ideal", rounding=False)


def e11_tasks(size=1.0):
    return [(f, b, k, _n(size, 10, 1)) for f in ("lines", "leaves", "gauss-lines") for b in BLURS for k in range(_n(size, 3, 1))]


def e11_scales(task):
    """Gain of the details read off the LR image against the best gain, for scale-free and for blurred images."""
    name, blur, block, reps = task
    m, out = bundled("ideal", 2), []
    rng = np.random.default_rng([SEED, 25, ("lines", "leaves", "gauss-lines").index(name), int(10 * blur), block])
    for r in range(reps):
        Y = scale_field(name, blur, 144, rng)
        X = degrade(Y, 2, "ideal", rounding=False)
        out += [dict(field=name, blur=blur, image=block * reps + r, **g) for g in scales.gains(m, X, Y)]
    return out


def e11_real_tasks(size=1.0):
    names = [(ds, n) for ds in ("Set5", "Set14", "B100", "U100") for n, _ in benchmark(ds)]
    every = max(1, int(round(1 / size))) if size < 1 else 1
    return [(ds, n, s, d) for ds, n in names[::every] for s in (2, 3) for d in ("ideal", "bicubic")]


def e11_real(task):
    """The same quotients on real images, and the corrected gains (three scales, gain factor of the training pairs)."""
    ds, name, s, deg = task
    X, Y = lr_hr(_bank(ds)[name], s, deg)
    r, c = X.shape[0] // s * s, X.shape[1] // s * s               # the relation 2 -> 1 needs sides divisible by s
    return [dict(dataset=ds, image=name, scale=s, degradation=deg, **g) for g in scales.gains(bundled(deg, s), X[:r, :c], Y[:s * r, :s * c])]


# ===================================================================================== index
#: name -> (tasks, function, file, tag): every table of results/synthetic with one row or more per task
STUDIES = {
    "e00": (e00_tasks, e00_covariance, "e00_covariance.csv", SYNTHETIC),
    "e01-limit": (e01_limit_tasks, e01_limit, "e01_poisson_limit.csv", SYNTHETIC),
    "e01-decompounding": (e01_decompound_tasks, e01_decompound, "e01_decompounding.csv", SYNTHETIC),
    "e01-tails": (e01_tail_tasks, e01_tail, "e01_tails.csv", SYNTHETIC),
    "e01-normal": (e01_normal_tasks, e01_normal, "e01_normal_limit.csv", SYNTHETIC),
    "e01-haar": (e01_haar_tasks, e01_haar, "e01_haar_coefficients.csv", SYNTHETIC),
    "e02-variance": (e02_variance_tasks, e02_variance, "e02_stabilised_variance.csv", SYNTHETIC),
    "e02-flat": (e02_flat_tasks, e02_flat, "e02_offset_from_flat_field.csv", SYNTHETIC),
    "e02-denoising": (e02_denoise_tasks, e02_denoise, "e02_low_count_denoising.csv", SYNTHETIC),
    "e03-geweke": (e03_geweke_tasks, e03_geweke, "e03_geweke.csv", SYNTHETIC),
    "e03-exact": (e03_exact_tasks, e03_exact, "e03_exact_posterior.csv", SYNTHETIC),
    "e03-restart": (e03_restart_tasks, e03_restart, "e03_restart_test.csv", SYNTHETIC),
    "e03-truncation": (e03_truncation_tasks, e03_truncation, "e03_truncation.csv", SYNTHETIC),
    "e03-atoms": (e03_atoms_tasks, e03_atoms, "e03_atoms_real.csv", REAL),
    "e03-speed": (e03_speed_tasks, e03_speed, "e03_speed.csv", SYNTHETIC),
    "e03-filters": (e03_filters_tasks, e03_filters, "e03_filters_real.csv", REAL),
    "e04-detection": (e04_detection_tasks, e04_detection, "e04_detection.csv", SYNTHETIC),
    "e04-posterior": (e04_posterior_tasks, e04_posterior, "e04_posterior_boundary.csv", SYNTHETIC),
    "e04-filters": (e04_filters_tasks, e04_filters, "e04_filter_boundaries_real.csv", REAL),
    "e04-twin": (e04_twin_tasks, e04_twin, "e04_prior_against_gaussian_twin.csv", SYNTHETIC),
    "e05-durations": (e05_durations_tasks, e05_durations, "e05_step_laws.csv", SYNTHETIC),
    "e05-information": (e05_information_tasks, e05_information, "e05_step_information.csv", SYNTHETIC),
    "e05-marginal": (e05_marginal_tasks, e05_marginal, "e05_marginal_step.csv", SYNTHETIC),
    "e06-risk": (e06_risk_tasks, e06_risk, "e06_exact_risk.csv", SYNTHETIC),
    "e06-filters": (e06_filters_tasks, e06_filters, "e06_optimal_filters.csv", lambda r: r["source"]),
    "e06-spectrum": (e06_spectrum_tasks, e06_spectrum, "e06_t91_spectrum_real.csv", REAL),
    "e07-learning": (e07_tasks, e07_learning, "e07_learning_curves.csv", SYNTHETIC),
    "e07-theory": (e07_theory_tasks, e07_theory, "e07_learning_rates.csv", SYNTHETIC),
    "e07-weights": (e07_weights_tasks, e07_weights, "e07_pair_weights_real.csv", REAL),
    "e07-gallery": (e07_gallery_tasks, e07_gallery, "e07_gallery_rate_real.csv", REAL),
    "e08": (e08_tasks, e08_twins, "e08_gaussian_twins.csv", SYNTHETIC),
    "e09-estimation": (e09_estimation_tasks, e09_estimation, "e09_noise_estimation.csv", SYNTHETIC),
    "e09-blind": (e09_blind_tasks, e09_blind, "e09_blind_upscaling.csv",
                  lambda r: SYNTHETIC if r["dataset"] == "synthetic" else REAL if r["law"] == "clean" else REAL_NOISE),
    "e10-benchmark": (e10_benchmark_tasks, e10_benchmark, "e10_benchmark.csv", SYNTHETIC),
    "e11-synthetic": (e11_tasks, e11_scales, "e11_self_validation.csv", SYNTHETIC),
    "e11-real": (e11_real_tasks, e11_real, "e11_self_validation_real.csv", REAL),
}
