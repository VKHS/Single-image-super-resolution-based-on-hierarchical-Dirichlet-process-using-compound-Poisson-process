"""The eleven scenarios of the Poisson family: simulations with closed-form checks.

Every scenario function takes ``scale`` (the fraction of the full sample sizes;
the smoke tests use 0.25-0.5) and a seed, and returns a :class:`Result` - the
checks (quantity, theory, measured value, tolerance) and the data drawn by
``python/scripts/figures_poisson.py``.  ``python/scripts/run_poisson.py scenarios``
writes every check at scale 1 to ``results/poisson/scenarios.csv``.

Tolerances are five to six standard errors of the estimate (or the 0.01 % point
of the Kolmogorov-Smirnov statistic) at the sample size actually used, so a
check holds at every scale; where no closed-form standard error exists (the
log-Gaussian Cox process) the standard error is measured across independent
fields.  Exact identities (Panjer against closed forms, FFT against Panjer, the
renewal recursion) are checked to 1e-12 or 1e-9.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

from . import compound as cp
from . import hawkes as hk
from . import imaging as im
from . import levy as lv
from . import mixed as mx
from . import processes as pp
from . import renewal as rn
from . import shot_noise as sn


@dataclass
class Check:
    scenario: str
    quantity: str
    theory: float
    measured: float
    tol: float
    kind: str = "rel"            # "rel": |m - t| <= tol |t|;  "abs": |m - t| <= tol

    @property
    def error(self) -> float:
        d = abs(self.measured - self.theory)
        return d / abs(self.theory) if self.kind == "rel" else d

    @property
    def ok(self) -> bool:
        return bool(np.isfinite(self.measured) and self.error <= self.tol)

    def row(self) -> dict:
        return {"scenario": self.scenario, "quantity": self.quantity, "theory": self.theory,
                "measured": self.measured, "error": self.error, "kind": self.kind, "tolerance": self.tol,
                "ok": int(self.ok)}


@dataclass
class Result:
    key: str
    title: str
    checks: list = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def add(self, quantity, theory, measured, tol, kind="rel"):
        self.checks.append(Check(self.key, quantity, float(theory), float(measured), float(tol), kind))


# -------------------------------------------------------------------- tolerance helpers
def ks_tol(n: int) -> float:
    return 2.23 / np.sqrt(max(n, 1))            # 0.01 % point of the KS statistic


def tv_tol(p: np.ndarray, R: int) -> float:
    """Three times the expected total-variation distance of an empirical pmf of R draws."""
    p = np.asarray(p, dtype=np.float64)
    return 3.0 * 0.5 * float(np.sum(np.sqrt(2.0 * p * (1.0 - p) / (np.pi * R)))) + 1e-3


def tv(emp_counts: np.ndarray, p: np.ndarray) -> float:
    q = emp_counts / emp_counts.sum()
    n = max(q.size, p.size)
    q = np.pad(q, (0, n - q.size))
    p = np.pad(p, (0, n - p.size))
    return 0.5 * float(np.abs(q - p).sum()) + 0.5 * max(0.0, 1.0 - float(np.sum(p)))


def mean_tol(var: float, R: int, mean: float, z: float = 5.0) -> float:
    return z * np.sqrt(var / R) / abs(mean)


def var_tol(k2: float, k4: float, R: int, z: float = 5.0) -> float:
    """Relative tolerance of a sample variance: Var(s^2) ~ (kappa4 + 2 kappa2^2) / R."""
    return z * np.sqrt(max(k4 + 2.0 * k2 * k2, 0.0) / R) / k2


# =================================================================================== S1
def s1_homogeneous(scale: float = 1.0, seed: int = 101) -> Result:
    res = Result("S1", "Homogeneous Poisson process")
    rng = np.random.default_rng(seed)
    lam, T = 2.0, 5.0
    R = max(int(4000 * scale), 200)
    paths = [pp.hpp_gaps(lam, T, rng) for _ in range(R)]
    Ng = np.array([p_.size for p_ in paths])
    Nu = np.array([pp.hpp_uniform(lam, T, rng).size for _ in range(R)])
    m = lam * T
    res.add("E N(T), exponential gaps", m, Ng.mean(), mean_tol(m, R, m))
    res.add("Var N(T), exponential gaps", m, Ng.var(), var_tol(m, m, R))
    res.add("E N(T), uniform order statistics", m, Nu.mean(), mean_tol(m, R, m))
    res.add("Var N(T), uniform order statistics", m, Nu.var(), var_tol(m, m, R))
    k = np.arange(0, int(m + 8 * np.sqrt(m)) + 1)
    pk = stats.poisson.pmf(k, m)
    res.add("TV(empirical law of N(T), Poisson(λT))", 0.0, tv(np.bincount(Ng, minlength=k.size), pk),
            tv_tol(pk, R), "abs")
    long = pp.hpp_gaps(lam, max(4000.0 * scale, 400.0), rng)
    gaps = np.diff(np.concatenate([[0.0], long]))
    res.add("mean gap 1/λ", 1.0 / lam, gaps.mean(), mean_tol(1.0 / lam ** 2, gaps.size, 1.0 / lam))
    res.add("KS(gaps, Exp(λ))", 0.0, stats.kstest(gaps, "expon", args=(0, 1.0 / lam)).statistic,
            ks_tol(gaps.size), "abs")
    u = np.concatenate([p_ / T for p_ in paths])
    res.add("KS(arrival times / T, U(0, 1)) - conditional uniformity", 0.0,
            stats.kstest(u, "uniform").statistic, ks_tol(u.size), "abs")
    a = np.array([np.sum(p_ < T / 2) for p_ in paths])
    res.add("corr(N(0, T/2), N(T/2, T)) - independent increments", 0.0,
            np.corrcoef(a, Ng - a)[0, 1], 5.0 / np.sqrt(R), "abs")
    res.data = {"lam": lam, "T": T, "paths": [pp.hpp_gaps(lam, 20.0, rng) for _ in range(4)], "gaps": gaps,
                "N": Ng, "k": k, "pk": pk, "u": u}
    return res


# =================================================================================== S2
def s2_inhomogeneous(scale: float = 1.0, seed: int = 102) -> Result:
    res = Result("S2", "Inhomogeneous Poisson process")
    rng = np.random.default_rng(seed)
    T, lmax = 20.0, 3.5

    def intensity(t):
        return 2.0 + 1.5 * np.sin(2.0 * np.pi * np.asarray(t) / 10.0)

    grid, L, Linv = pp.cumulative_intensity(intensity, T)
    LT = float(L[-1])
    R = max(int(3000 * scale), 200)
    kept_tot = cand_tot = 0
    Nth, Ntc, pooled, times = [], [], [], []
    for _ in range(R):
        kept, cand = pp.ipp_thinning(intensity, lmax, T, rng, return_candidates=True)
        Nth.append(kept.size)
        kept_tot += kept.size
        cand_tot += cand.size
        times.append(kept)
        pooled.append(np.interp(kept, grid, L) / LT)
        Ntc.append(pp.ipp_time_change(Linv, LT, rng).size)
    Nth, Ntc = np.array(Nth), np.array(Ntc)
    res.add("Λ(T) = ∫ λ (trapezoid on 4001 points)", 40.0, LT, 1e-6)
    res.add("E N(T), thinning", LT, Nth.mean(), mean_tol(LT, R, LT))
    res.add("Var N(T), thinning", LT, Nth.var(), var_tol(LT, LT, R))
    res.add("E N(T), time change", LT, Ntc.mean(), mean_tol(LT, R, LT))
    res.add("acceptance rate Λ(T) / (λmax T)", LT / (lmax * T), kept_tot / cand_tot,
            5.0 * np.sqrt(0.25 / cand_tot) / (LT / (lmax * T)))
    u = np.concatenate(pooled)
    res.add("KS(Λ(τ)/Λ(T), U(0, 1)) - arrivals follow λ(t)", 0.0, stats.kstest(u, "uniform").statistic,
            ks_tol(u.size), "abs")
    # time rescaling on one long path (closed-form Lambda): the rescaled points are a unit-rate HPP
    Tl = max(20000.0 * scale, 2000.0)
    longp = pp.ipp_thinning(intensity, lmax, Tl, rng)
    Lc = 2.0 * longp + 1.5 * 10.0 / (2.0 * np.pi) * (1.0 - np.cos(2.0 * np.pi * longp / 10.0))
    g = np.diff(np.concatenate([[0.0], Lc]))
    res.add("KS(Λ(τi) − Λ(τi−1), Exp(1)) - time-rescaling theorem", 0.0,
            stats.kstest(g, "expon").statistic, ks_tol(g.size), "abs")
    kept, cand = pp.ipp_thinning(intensity, lmax, T, rng, return_candidates=True)
    res.data = {"T": T, "lmax": lmax, "grid": grid, "lam": intensity(grid), "L": L, "kept": kept, "cand": cand,
                "pooled_times": np.concatenate(times), "R": R, "tc": pp.ipp_time_change(Linv, LT, rng)}
    return res


# =================================================================================== S3
def s3_spatial(scale: float = 1.0, seed: int = 103) -> Result:
    from ..datasets import example_image
    res = Result("S3", "Spatial Poisson process and photon-limited imaging")
    rng = np.random.default_rng(seed)
    rho, side = 0.5, 100.0 * np.sqrt(max(scale, 0.25))
    pts = pp.spp_homogeneous(rho, side, side, rng)
    d = cKDTree(pts, boxsize=[side, side]).query(pts, k=2)[0][:, 1]
    sd = np.sqrt((4.0 - np.pi) / (4.0 * np.pi * rho))
    res.add("E nearest-neighbour distance 1/(2√ρ)", 0.5 / np.sqrt(rho), d.mean(),
            mean_tol(sd ** 2, d.size, 0.5 / np.sqrt(rho), z=6.0))
    cells = pp.pixel_counts(pts / 5.0, (int(side // 5), int(side // 5)))
    res.add("quadrat dispersion index Var/mean", 1.0, mx.fano(cells), 5.0 * np.sqrt(2.0 / cells.size))
    x = example_image("camera")[96:352, 112:368] / 255.0
    imgs, totals = {}, {}
    for b in (0.1, 1.0, 10.0, 100.0):
        c = pp.photon_image(x, b, rng)
        imgs[b] = c
        totals[b] = (c.sum(), b * x.sum())
    c, b = imgs[10.0], 10.0
    res.add("photon image: total count = b Σx (b = 10)", b * x.sum(), c.sum(), 5.0 / np.sqrt(b * x.sum()))
    m = b * x
    res.add("photon image: Σ(c − bx)² / Σ bx (b = 10)", 1.0, np.sum((c - m) ** 2) / np.sum(m),
            5.0 * np.sqrt(np.sum(m + 2 * m * m)) / np.sum(m))
    q = pp.spp_from_image(b * x, rng)
    cq = pp.pixel_counts(q, x.shape)
    res.add("points from the intensity image: Σ(c − bx)² / Σ bx", 1.0, np.sum((cq - m) ** 2) / np.sum(m),
            5.0 * np.sqrt(np.sum(m + 2 * m * m)) / np.sum(m))
    res.data = {"points": pts[pts[:, 0] < 30][:, :] if side > 30 else pts, "x": x, "images": imgs,
                "nn": d, "rho": rho, "fine_points": pp.spp_from_image(1.0 * x[96:160, 96:160], rng)}
    return res


# =================================================================================== S4
def s4_operations(scale: float = 1.0, seed: int = 104) -> Result:
    res = Result("S4", "Superposition, thinning and marking")
    rng = np.random.default_rng(seed)
    R = max(int(4000 * scale), 300)
    T, l1, l2 = 10.0, 1.0, 2.5
    Nm, frac = [], []
    for _ in range(R):
        t, lab = pp.superpose(pp.hpp_uniform(l1, T, rng), pp.hpp_uniform(l2, T, rng))
        Nm.append(t.size)
        frac.append(np.sum(lab == 0))
    Nm, frac = np.array(Nm), np.array(frac)
    m = (l1 + l2) * T
    res.add("superposition: E N = (λ1 + λ2) T", m, Nm.mean(), mean_tol(m, R, m))
    res.add("superposition: Var N = (λ1 + λ2) T", m, Nm.var(), var_tol(m, m, R))
    res.add("superposition: share of process 1 = λ1/(λ1 + λ2)", l1 / (l1 + l2), frac.sum() / Nm.sum(),
            5.0 * np.sqrt(0.25 / Nm.sum()) / (l1 / (l1 + l2)))
    big, _ = pp.superpose(pp.hpp_uniform(l1, 2000.0 * max(scale, 0.25), rng),
                          pp.hpp_uniform(l2, 2000.0 * max(scale, 0.25), rng))
    gaps = np.diff(big)
    res.add("superposition: KS(gaps, Exp(λ1 + λ2))", 0.0,
            stats.kstest(gaps, "expon", args=(0, 1.0 / (l1 + l2))).statistic, ks_tol(gaps.size), "abs")
    lam, p = 3.0, 0.3
    K, Rm = np.empty(R), np.empty(R)
    for i in range(R):
        a, b = pp.thin(pp.hpp_uniform(lam, T, rng), p, rng)
        K[i], Rm[i] = a.size, b.size
    res.add("thinning: E kept = p λ T", p * lam * T, K.mean(), mean_tol(p * lam * T, R, p * lam * T))
    res.add("thinning: E removed = (1 − p) λ T", (1 - p) * lam * T, Rm.mean(),
            mean_tol((1 - p) * lam * T, R, (1 - p) * lam * T))
    res.add("thinning: corr(kept, removed) = 0 (independent processes)", 0.0, np.corrcoef(K, Rm)[0, 1],
            5.0 / np.sqrt(R), "abs")
    n_fix = int(lam * T)
    kb = rng.binomial(n_fix, p, R)
    probs = np.array([0.5, 0.3, 0.2])
    C = np.empty((R, 3))
    for i in range(R):
        lab = pp.colour(pp.hpp_uniform(4.0, T, rng), probs, rng)
        C[i] = np.bincount(lab, minlength=3)
    for j in range(3):
        res.add(f"marking: E count of colour {j + 1} = {probs[j]:g} λ T", probs[j] * 4.0 * T, C[:, j].mean(),
                mean_tol(probs[j] * 40.0, R, probs[j] * 40.0))
    cc = np.corrcoef(C.T)
    res.add("marking: max |corr| between colours", 0.0, np.max(np.abs(cc[np.triu_indices(3, 1)])),
            5.0 / np.sqrt(R), "abs")
    Kt = np.array([pp.thin(pp.hpp_uniform(lam, T, rng), lambda t: t / T, rng)[0].size for _ in range(R)])
    res.add("thinning with p(t) = t/T: E kept = λ T / 2", lam * T / 2, Kt.mean(), mean_tol(lam * T / 2, R, lam * T / 2))
    res.data = {"K": K, "Rm": Rm, "kb": kb, "n_fix": n_fix, "C": C, "probs": probs,
                "demo1": pp.hpp_uniform(l1, T, rng), "demo2": pp.hpp_uniform(l2, T, rng),
                "thin_demo": pp.thin(pp.hpp_uniform(lam, T, rng), p, rng), "T": T}
    return res


# =================================================================================== S5
MARKS = {
    "degenerate": cp.degenerate(2.0),
    "gaussian": cp.gaussian(0.3, 1.0),
    "gamma": cp.gamma(1.0, 1.0),
    "geometric": cp.geometric(0.4),
    "logarithmic": cp.logarithmic(0.6),
    "rademacher": cp.rademacher(0.7),
}


def s5_compound(scale: float = 1.0, seed: int = 105) -> Result:
    res = Result("S5", "Compound Poisson process and its mark families")
    rng = np.random.default_rng(seed)
    lam = 4.0
    R = max(int(100000 * scale), 5000)
    samples = {}
    for name, mk in MARKS.items():
        y = cp.cpp_values(lam, mk, R, rng)
        samples[name] = y
        k = cp.cumulants(lam, mk)
        res.add(f"{name}: mean λ E[D]", k[0], y.mean(), mean_tol(k[1], R, k[0]) if k[0] else 5 * np.sqrt(k[1] / R),
                "rel" if k[0] else "abs")
        res.add(f"{name}: variance λ E[D²]", k[1], y.var(), var_tol(k[1], k[3], R))
        sk = k[2] / k[1] ** 1.5
        res.add(f"{name}: skewness κ3/κ2^1.5", sk, stats.skew(y), 6.0 * np.sqrt(6.0 / R) * (1 + abs(k[3] / k[1] ** 2)),
                "abs")
        u = 0.7
        cf_th = np.exp(lam * (mk.cf(np.array([u]))[0] - 1.0))
        res.add(f"{name}: |E e^(iuY) − exp(λ(φD(u) − 1))|, u = 0.7", 0.0, abs(np.mean(np.exp(1j * u * y)) - cf_th),
                5.0 / np.sqrt(R), "abs")
    # exact laws
    smax = 120
    f = MARKS["geometric"].pmf(smax)
    g_p = cp.panjer(lam, f, smax)
    g_c = cp.polya_aeppli_pmf(np.arange(smax + 1), lam, 0.4)
    res.add("geometric: max |Panjer − Pólya–Aeppli closed form|", 0.0, np.max(np.abs(g_p - g_c)), 1e-12, "abs")
    yi = samples["geometric"].astype(np.int64)
    res.add("geometric: TV(empirical, Pólya–Aeppli)", 0.0, tv(np.bincount(yi, minlength=smax + 1)[:smax + 1], g_c),
            tv_tol(g_c, R), "abs")
    f = MARKS["logarithmic"].pmf(smax)
    g_p = cp.panjer(lam, f, smax)
    nb = cp.negbin_from_logarithmic(lam, 0.6).pmf(np.arange(smax + 1))
    g_f = cp.fft_law(lam, f, 1024)[:smax + 1]
    res.add("logarithmic: max |Panjer − negative binomial|", 0.0, np.max(np.abs(g_p - nb)), 1e-12, "abs")
    res.add("logarithmic: max |FFT − Panjer|", 0.0, np.max(np.abs(g_f - g_p)), 1e-12, "abs")
    yi = samples["logarithmic"].astype(np.int64)
    res.add("logarithmic: TV(empirical, negative binomial)", 0.0,
            tv(np.bincount(yi, minlength=smax + 1)[:smax + 1], nb), tv_tol(nb, R), "abs")
    n_fft = 256
    gs = cp.fft_law(lam, np.array([0.3, 0.0, 0.7]), n_fft, offset=-1)
    kk = np.arange(-30, 31)
    sk_law = cp.skellam_from_rademacher(lam, 0.7).pmf(kk)
    res.add("rademacher: max |FFT (marks −1, +1 on a circle) − Skellam|", 0.0,
            np.max(np.abs(gs[kk % n_fft] - sk_law)), 1e-12, "abs")
    yi = samples["rademacher"].astype(np.int64)
    emp = np.array([np.sum(yi == v) for v in kk], dtype=np.float64)
    res.add("rademacher: TV(empirical, Skellam)", 0.0, tv(emp, sk_law), tv_tol(sk_law, R), "abs")
    yi = (samples["degenerate"] / 2.0).astype(np.int64)
    kp = stats.poisson.pmf(np.arange(40), lam)
    res.add("degenerate: TV(empirical Y/α, Poisson(λ))", 0.0, tv(np.bincount(yi, minlength=40)[:40], kp),
            tv_tol(kp, R), "abs")
    y = samples["gamma"]
    p0 = np.exp(-lam)
    res.add("gamma: P(Y = 0) = e^−λ (atom of the Tweedie law)", p0, np.mean(y == 0),
            5.0 * np.sqrt(p0 * (1 - p0) / R) / p0)
    grid = np.linspace(1e-6, 40.0, 8001)
    dens, atom = cp.tweedie_density(grid, lam, 1.0, 1.0)
    cdf = atom + np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))])
    ys = np.sort(y)
    pos = ys[ys > 0]
    emp_cdf = np.searchsorted(ys, pos, side="right") / R          # right-continuous ECDF, atom included
    res.add("gamma: KS(empirical, Tweedie series)", 0.0,
            np.max(np.abs(np.interp(pos, grid, cdf) - emp_cdf)), ks_tol(R) + 1e-4, "abs")
    tw = cp.tweedie_parameters(lam, 1.0, 1.0)
    res.add("gamma: Tweedie power p = (k + 2)/(k + 1)", 1.5, tw["p"], 1e-12, "abs")
    y = samples["gaussian"]
    grid = np.linspace(-15.0, 20.0, 7001)
    dens, atom = cp.gaussian_cpp_density(grid, lam, 0.3, 1.0)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))]) + atom * (grid >= 0)
    ys = np.sort(y)
    emp_cdf = np.searchsorted(ys, ys, side="right") / R           # ties at the atom y = 0 counted at once
    th_cdf = np.interp(ys, grid, cdf - atom * (grid >= 0)) + atom * (ys >= 0)
    res.add("gaussian: KS(empirical, Poisson mixture of Gaussians)", 0.0,
            np.max(np.abs(th_cdf - emp_cdf)), ks_tol(R) + 1e-3, "abs")
    paths = {name: cp.cpp_path(1.0, 30.0, mk, rng) for name, mk in MARKS.items()}
    res.data = {"lam": lam, "samples": samples, "paths": paths}
    return res


# =================================================================================== S6
def s6_mixed_cox(scale: float = 1.0, seed: int = 106) -> Result:
    res = Result("S6", "Mixed Poisson laws and Cox processes")
    rng = np.random.default_rng(seed)
    R = max(int(100000 * scale), 5000)
    m, L = 20.0, 5.0
    n = mx.gamma_mixed_poisson(np.full(R, m), L, rng)
    law = mx.negbin_law(m, L)
    v = m + m * m / L
    k4 = law.stats(moments="k") * v * v
    res.add("gamma-mixed Poisson: E N = m", m, n.mean(), mean_tol(v, R, m))
    res.add("gamma-mixed Poisson: Var N = m + m²/L", v, n.var(), var_tol(v, float(k4), R))
    kk = np.arange(0, 200)
    res.add("gamma-mixed Poisson: TV(empirical, NB(L, L/(L + m)))", 0.0,
            tv(np.bincount(n.astype(np.int64), minlength=200)[:200], law.pmf(kk)), tv_tol(law.pmf(kk), R), "abs")
    shape, mu, sig, ell = (128, 128), np.log(2.0), 0.6, 4.0
    nf = max(int(48 * scale), 16)
    lams, cnts = zip(*[mx.lgcp(shape, mu, sig, ell, rng) for _ in range(nf)])
    El = np.exp(mu + 0.5 * sig ** 2)
    Vl = np.exp(2 * mu + sig ** 2) * (np.exp(sig ** 2) - 1)
    C = mx.field_correlation(shape, ell)
    r = 4
    w = 8
    EN, VN = mx.lgcp_window_variance(shape, mu, sig, ell, w)
    per = np.array([[q.mean(), c.var(), np.mean(q * np.roll(q, -r, axis=1)) / El ** 2, mx.fano(mx.window_counts(c, w))]
                    for q, c in zip(lams, cnts)])
    est, se = per.mean(axis=0), per.std(axis=0, ddof=1) / np.sqrt(nf)      # standard errors across fields
    se_mean = El * np.sqrt(np.sum(np.exp(sig ** 2 * C) - 1.0) / (nf * C.size))   # exact on the torus
    res.add("LGCP: E λ = exp(μ + σ²/2)", El, est[0], 6.0 * se_mean / El)
    res.add("LGCP: Var N(pixel) = Eλ + Var λ", El + Vl, est[1], 6.0 * se[1] / (El + Vl))
    res.add(f"LGCP: pair correlation g({r}) = exp(σ² C({r}))", np.exp(sig ** 2 * C[0, r]), est[2],
            6.0 * se[2] / np.exp(sig ** 2 * C[0, r]))
    res.add(f"LGCP: Fano factor of {w}×{w} windows", VN / EN, est[3], 6.0 * se[3] / (VN / EN))
    mark = cp.gaussian(1.0, 0.5)
    mL, LL = 10.0, 4.0
    Lam = mL * rng.gamma(LL, 1.0 / LL, R)
    y = mx.compound_cox(Lam, mark, rng)
    Ey, Vy = mx.compound_cox_moments(mL, mL * mL / LL, mark)
    res.add("compound Cox: E Y = EΛ E D", Ey, y.mean(), mean_tol(Vy, R, Ey))
    res.add("compound Cox: Var Y = EΛ E D² + VarΛ (E D)²", Vy, y.var(), 8.0 * np.sqrt(2.0 / R) * 3)
    fanos = []
    for ww in (1, 2, 4, 8, 16):
        EN, VN = mx.lgcp_window_variance(shape, mu, sig, ell, ww)
        fanos.append((ww, VN / EN, np.mean([mx.fano(mx.window_counts(q, ww)) for q in cnts])))
    res.data = {"nb": n, "m": m, "L": L, "lgcp_lam": lams[0], "lgcp_cnt": cnts[0], "fanos": np.array(fanos),
                "cox_y": y, "mu": mu, "sig": sig, "ell": ell}
    return res


# =================================================================================== S7
def s7_shot_noise(scale: float = 1.0, seed: int = 107) -> Result:
    res = Result("S7", "Shot noise (filtered Poisson process)")
    rng = np.random.default_rng(seed)
    dt, tau, rate = 0.01, 0.5, 5.0
    h = sn.exponential_kernel(tau, dt)
    mark = cp.gamma(2.0, 0.5)
    T = max(4000.0 * scale, 800.0)
    X = sn.shot_noise_1d(rate, T, mark, h, dt, rng)
    lag = int(tau / dt)
    th = sn.campbell_1d(rate, mark, h, dt, lags=lag)
    neff = T / (2 * tau)
    res.add("E X = λ E[D] Σ h dt", th["mean"], X.mean(), 6.0 * np.sqrt(th["variance"] / neff) / th["mean"])
    res.add("Var X = λ E[D²] Σ h² dt", th["variance"], X.var(), 8.0 * np.sqrt(2.0 / neff))
    res.add("bin-averaged kernel: Σ h dt = ∫ h = τ, so E X = λ E[D] τ", rate * 1.0 * tau, th["mean"], 1e-4)
    res.add("bin-averaged kernel: Var X = λ E[D²] τ/2 to O(dt²/τ²)", rate * mark.raw_moment(2) * tau / 2,
            th["variance"], 1e-3)
    x0 = X - X.mean()
    ac = np.mean(x0[:-lag] * x0[lag:]) / X.var()
    res.add(f"autocorrelation at lag τ = {tau:g} (theory e^−1 for the continuous kernel)",
            th["acov"][lag] / th["acov"][0], ac, 8.0 / np.sqrt(neff), "abs")
    skews = []
    for r_ in (0.5, 5.0, 50.0):
        Xr = sn.shot_noise_1d(r_, 1500.0, mark, h, dt, rng)
        c = sn.campbell_1d(r_, mark, h, dt)
        skews.append((r_, c["kappa3"] / c["variance"] ** 1.5, stats.skew(Xr)))
    r_, sk_th, sk_me = skews[1]
    res.add("skewness κ3/κ2^1.5 at λ = 5 (Gaussian limit as λ grows)", sk_th, sk_me, 0.25)
    psf = sn.gaussian_psf(0.7)
    x = np.full((256, 256), 50.0)
    nrep = max(int(4 * scale), 1)
    ys = [sn.psf_shot_noise(x, 1.0, psf, rng)[8:-8, 8:-8] for _ in range(nrep)]
    yy = np.concatenate([q.ravel() for q in ys])
    Ey, Vy = sn.psf_shot_moments(x, 1.0, psf)
    corr = sn.psf_correlation(psf)
    # correlated pixels: Var(mean) = Var y sum_r rho(r) / n = x / n,  Var(s^2) = 2 Var y^2 sum_r rho(r)^2 / n
    res.add("PSF shot noise: E y = h * x", Ey[128, 128], yy.mean(), 6.0 * np.sqrt(50.0 / yy.size) / 50.0)
    res.add("PSF shot noise: Var y = Σh² x", Vy[128, 128], yy.var(), 6.0 * np.sqrt(2.0 * np.sum(corr ** 2) / yy.size))
    c0 = corr.shape[0] // 2
    me = np.mean([np.mean((q[:, :-1] - 50) * (q[:, 1:] - 50)) for q in ys]) / yy.var()
    res.add("PSF shot noise: correlation of neighbours = (h ⋆ h)(1)/Σh²", corr[c0, c0 + 1], me, 0.03, "abs")
    t = np.arange(X.size) * dt
    res.data = {"t": t[:int(20 / dt)], "X": X[:int(20 / dt)], "Xall": X, "theory": th, "skews": np.array(skews),
                "psf": psf, "psf_img": ys[0], "corr": corr, "dt": dt, "tau": tau, "rate": rate, "lag": lag}
    return res


# =================================================================================== S8
def s8_levy(scale: float = 1.0, seed: int = 108) -> Result:
    res = Result("S8", "Lévy view: gamma process and Dirichlet process")
    rng = np.random.default_rng(seed)
    a, b, t, eps = 2.0, 1.0, 1.0, 1e-3
    R = max(int(4000 * scale), 400)
    nj = np.array([lv.gamma_process_jumps(a, b, t, eps, rng)[1].size for _ in range(R)])
    rate = lv.cpp_rate(a, b, eps) * t
    res.add("jumps > ε form a CPP of rate a E1(b ε)", rate, nj.mean(), mean_tol(rate, R, rate))
    G = lv.gamma_process_value(a, b, t, eps, rng, R)
    res.add("Γ(1) from the CPP of jumps > ε: mean a/b", a / b, G.mean(), mean_tol(a / b ** 2, R, a / b))
    res.add("Γ(1) from the CPP of jumps > ε: variance a/b²", a / b ** 2, G.var(), var_tol(a / b ** 2, 6 * a / b ** 4, R))
    res.add("KS(Γ(1), Gamma(a t, b))", 0.0, stats.kstest(G, "gamma", args=(a * t, 0, 1.0 / b)).statistic,
            ks_tol(R), "abs")
    trunc = {}
    for e in (0.3, 0.03, 0.003):
        trunc[e] = lv.gamma_process_value(a, b, t, e, rng, max(int(2000 * scale), 300), drift=False)
    alpha = 1.0
    Rd = max(int(3000 * scale), 300)
    wg = [lv.dp_weights_normalised_gamma(alpha, rng) for _ in range(Rd)]
    ws = [lv.dp_weights_stick_breaking(alpha, rng) for _ in range(Rd)]
    s2g = np.array([np.sum(w * w) for w in wg])
    s2s = np.array([np.sum(w * w) for w in ws])
    th = lv.expected_sum_sq_dp(alpha)
    res.add("DP(1) by normalised gamma: E Σw² = 1/(1 + α)", th, s2g.mean(), mean_tol(s2g.var(), Rd, th, z=5.0))
    res.add("DP(1) by stick breaking: E Σw² = 1/(1 + α)", th, s2s.mean(), mean_tol(s2s.var(), Rd, th, z=5.0))
    mg = np.array([w.max() for w in wg])
    ms = np.array([w.max() for w in ws])
    res.add("DP(1) by normalised gamma: E max w = Golomb–Dickman", lv.GOLOMB_DICKMAN, mg.mean(),
            mean_tol(mg.var(), Rd, lv.GOLOMB_DICKMAN))
    res.add("DP(1) by stick breaking: E max w = Golomb–Dickman", lv.GOLOMB_DICKMAN, ms.mean(),
            mean_tol(ms.var(), Rd, lv.GOLOMB_DICKMAN))
    gam, K = 1.0, 12
    bw = np.array([np.sum(lv.dirichlet_weak_limit(gam, K, rng) ** 2) for _ in range(Rd)])
    thw = lv.expected_sum_sq_weak_limit(gam, K)
    res.add("weak limit Dir(γ/K): E Σβ² = (γ/K + 1)/(γ + 1), K = 12", thw, bw.mean(), mean_tol(bw.var(), Rd, thw))
    nc = np.array([lv.crp_clusters(alpha, 100, rng) for _ in range(Rd)])
    thc = lv.expected_clusters_crp(alpha, 100)
    res.add("CRP: E clusters after 100 customers = Σ α/(α + i)", thc, nc.mean(), mean_tol(nc.var(), Rd, thc))
    path = lv.gamma_process_jumps(a, b, 10.0, 1e-4, rng)
    res.data = {"a": a, "b": b, "G": G, "trunc": trunc, "wg": wg[:200], "ws": ws[:200], "mg": mg, "ms": ms,
                "s2g": s2g, "s2s": s2s, "path": path, "bw": bw}
    return res


# =================================================================================== S9
def s9_hawkes(scale: float = 1.0, seed: int = 109) -> Result:
    res = Result("S9", "Hawkes self-exciting process")
    rng = np.random.default_rng(seed)
    mu, n, beta = 1.0, 0.5, 2.0
    T, burn = max(60000.0 * scale, 6000.0), 50.0
    to = hk.hawkes_ogata(mu, n, beta, T + burn, rng)
    tb = hk.hawkes_branching(mu, n, beta, T + burn, rng)
    to, tb = to[to > burn] - burn, tb[tb > burn] - burn
    L = hk.stationary_rate(mu, n)
    fano_inf = 1.0 / (1.0 - n) ** 2
    res.add("Ogata thinning: rate μ/(1 − n)", L, to.size / T, 5.0 * np.sqrt(fano_inf * L * T) / (L * T))
    res.add("branching: rate μ/(1 − n)", L, tb.size / T, 5.0 * np.sqrt(fano_inf * L * T) / (L * T))
    fanos = []
    for W in (0.25, 1.0, 4.0, 16.0, 50.0):
        edges = np.arange(0.0, T + 1e-9, W)
        cnt = np.concatenate([pp.counts(to, edges), pp.counts(tb, edges)])
        fanos.append((W, hk.count_variance(mu, n, beta, W) / (L * W), mx.fano(cnt), cnt.size))
    for W, fth, fme, nw in fanos:
        if W in (1.0, 16.0):
            res.add(f"Fano factor of N(W), W = {W:g}", fth, fme, 8.0 * np.sqrt(2.0 / nw) * fth)
    res.add("Fano factor limit 1/(1 − n)²", fano_inf, hk.count_variance(mu, n, beta, 1e6) / (L * 1e6), 1e-4)
    Rb = max(int(100000 * scale), 5000)
    C = hk.borel_cluster_sizes(n, Rb, rng)
    kb = np.arange(1, 4000, dtype=np.float64)

    def raw(nn, m):                                  # E C^m of the Borel law, from its pmf
        return float(np.sum(hk.borel_pmf(kb, nn) * kb ** m))
    m1, m2, m3, m4 = (raw(n, m) for m in (1, 2, 3, 4))
    k4 = m4 - 4 * m3 * m1 + 6 * m2 * m1 ** 2 - 3 * m1 ** 4 - 3 * (m2 - m1 ** 2) ** 2
    res.add("Borel cluster size: E C = 1/(1 − n)", 1.0 / (1 - n), C.mean(), mean_tol(n / (1 - n) ** 3, Rb, 2.0))
    res.add("Borel cluster size: Var C = n/(1 − n)³", n / (1 - n) ** 3, C.var(), var_tol(n / (1 - n) ** 3, k4, Rb))
    kk = np.arange(1, 60)
    res.add("Borel: TV(empirical, Borel pmf)", 0.0, tv(np.bincount(C, minlength=60)[1:60], hk.borel_pmf(kk, n)),
            tv_tol(hk.borel_pmf(kk, n), Rb), "abs")
    x, na = 20.0, 0.3
    y = hk.afterpulse_counts(np.full(Rb, x * (1 - na)), na, rng)
    lp = x * (1 - na)                                # CPP of primary detections with Borel marks
    res.add("afterpulsing pixel: E y = x", x, y.mean(), mean_tol(x / (1 - na) ** 2, Rb, x))
    res.add("afterpulsing pixel: Var y = x/(1 − n)²", x / (1 - na) ** 2, y.var(),
            var_tol(x / (1 - na) ** 2, lp * raw(na, 4), Rb))
    grid = np.linspace(0.0, 30.0, 3001)
    demo = hk.hawkes_branching(mu, n, beta, 30.0, rng, return_generation=True)
    res.data = {"mu": mu, "n": n, "beta": beta, "fanos": np.array(fanos), "C": C, "grid": grid, "demo": demo,
                "intensity": hk.hawkes_intensity(demo[0], mu, n, beta, grid)}
    return res


# ================================================================================== S10
def s10_renewal(scale: float = 1.0, seed: int = 110) -> Result:
    res = Result("S10", "Discrete renewal processes: the steps of the HDP-CPP")
    rng = np.random.default_rng(seed)
    lam, T, r = 3.0, 60, 4.0
    R = max(int(3000 * scale), 300)
    data = {}
    for fam in ("poisson", "negbin", "geometric"):
        p = rn.step_pmf(fam, lam, 400, r)
        u = rn.renewal_density(p, T)
        res.add(f"{fam}: u(t) → 1/E[d] (t = {T})", 1.0 / (1.0 + lam), u[T], 2e-3, "abs")
        law = rn.segment_count_law(p, T)
        k = np.arange(law.size)
        Em, Vm = float(np.sum(k * law)), float(np.sum(k * k * law) - np.sum(k * law) ** 2)
        res.add(f"{fam}: segment-count law sums to 1", 1.0, law.sum(), 1e-9, "abs")
        starts = [rn.sample_segments(p, T, rng) for _ in range(R)]
        M = np.array([s_.size for s_ in starts])
        res.add(f"{fam}: E segments on {T} bins (exact law vs simulation)", Em, M.mean(), mean_tol(Vm, R, Em))
        bf = np.zeros(T)
        for s_ in starts:
            bf[s_] += 1
        bf /= R
        res.add(f"{fam}: max |boundary frequency − u(t)|", 0.0, np.max(np.abs(bf - u[:T])),
                5.0 * np.sqrt(0.25 / R), "abs")
        h = rn.hazard(p)
        data[fam] = {"p": p, "u": u, "law": law, "hazard": h, "Em": Em, "Vm": Vm, "M": M,
                     "paths": starts[:6]}
    hg = data["geometric"]["hazard"][1:31]
    res.add("geometric: max_d |h(d) − 1/(1 + λ)|, d ≤ 30 (memoryless)", 0.0, np.max(np.abs(hg - 1.0 / (1.0 + lam))),
            1e-12, "abs")
    res.add("poisson: hazard h(1) = P(d = 1) = e^−λ", np.exp(-lam), data["poisson"]["hazard"][1], 1e-12)
    for fam in ("poisson", "negbin", "geometric"):
        res.add(f"{fam}: Var d (variance of the step)", rn.step_variance(fam, lam, r),
                float(np.sum(np.arange(401) ** 2 * data[fam]["p"]) - np.sum(np.arange(401) * data[fam]["p"]) ** 2),
                1e-9)
    res.data = {"lam": lam, "T": T, "r": r, "fam": data}
    return res


# ================================================================================== S11
def s11_imaging_noise(scale: float = 1.0, seed: int = 111) -> Result:
    res = Result("S11", "Image-formation noise models and their variance stabilisation")
    rng = np.random.default_rng(seed)
    R = max(int(200000 * scale), 20000)
    levels = np.array([2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 150.0, 220.0])
    stab = {}
    for nm in im.noise_models():
        vst = nm.matched_vst()
        poi = im.GAT(1.0, 0.0)
        v_m, v_p, mean_l = [], [], []
        for x in levels:
            if nm.key == "correlated_shot":
                side = int(np.sqrt(R)) + 16
                y = nm.sample(np.full((side, side), x), rng)[8:-8, 8:-8].ravel()
            else:
                y = nm.sample(np.full(R, x), rng)
            mean_l.append((y.mean(), y.var()))
            v_m.append(np.var(vst.forward(y)))
            v_p.append(np.var(poi.forward(y)))
            if x == 50.0:
                V = float(nm.variance(np.array(50.0)))
                if nm.key == "correlated_shot":     # correlated pixels (S7): Var(mean) = a x / n
                    rho2 = float(np.sum(sn.psf_correlation(sn.gaussian_psf(nm.params["psf_sigma"])) ** 2))
                    tm = 6.0 * np.sqrt(nm.params["alpha"] * 50.0 / y.size) / 50.0
                    tv_ = 6.0 * np.sqrt(2.0 * rho2 / y.size)
                else:
                    tm, tv_ = mean_tol(V, y.size, 50.0, z=6.0), max(var_tol(V, 3.0 * V * V, y.size, z=8.0), 0.02)
                res.add(f"{nm.key}: E y = x (x = 50)", 50.0, y.mean(), tm)
                res.add(f"{nm.key}: Var y = V(x) (x = 50)", V, y.var(), tv_)
                if nm.key != "correlated_shot":
                    res.add(f"{nm.key}: Var f(y) of the matched transform (x = 50)", 1.0, v_m[-1], 0.06)
                    res.add(f"{nm.key}: inverse(E f(y)) = x (x = 50)", 50.0, float(vst.inverse(np.array(np.mean(vst.forward(y))))),
                            0.02)
        stab[nm.key] = {"label": nm.label, "matched": np.array(v_m), "poisson": np.array(v_p),
                        "moments": np.array(mean_l), "vst": vst.label}
    res.data = {"levels": levels, "stab": stab}
    return res


SCENARIOS = [
    ("S1", s1_homogeneous), ("S2", s2_inhomogeneous), ("S3", s3_spatial), ("S4", s4_operations),
    ("S5", s5_compound), ("S6", s6_mixed_cox), ("S7", s7_shot_noise), ("S8", s8_levy), ("S9", s9_hawkes),
    ("S10", s10_renewal), ("S11", s11_imaging_noise),
]


def run_all(scale: float = 1.0, verbose: bool = False) -> list[Result]:
    out = []
    for key, fn in SCENARIOS:
        r = fn(scale)
        out.append(r)
        if verbose:
            bad = [c for c in r.checks if not c.ok]
            print(f"{key} {r.title}: {len(r.checks) - len(bad)}/{len(r.checks)} checks hold")
            for c in bad:
                print(f"   FAILED {c.quantity}: theory {c.theory:.6g}, measured {c.measured:.6g}, "
                      f"error {c.error:.3g} > {c.tol:.3g}")
    return out
