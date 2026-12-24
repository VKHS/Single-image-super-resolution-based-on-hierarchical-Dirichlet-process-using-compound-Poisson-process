"""Chapter 11: every theorem against an independent computation (simulation, brute force or the image-domain code)."""

import numpy as np
import pytest
from scipy import stats
from scipy.fft import dctn
from scipy.integrate import quad

from dwt_hdpcpp.baselines import upscale as baseline
from dwt_hdpcpp.degradation import degrade
from dwt_hdpcpp.dwt import wzp
from dwt_hdpcpp.filter_learning import FilterLearningConfig, _pair_fit, lm_fit, pooled_lm
from dwt_hdpcpp.filters import FilterSpec, daub8_start
from dwt_hdpcpp.hdpcpp import HDPCPP, HDPCPPConfig, NodeStats
from dwt_hdpcpp.poisson import compound as cp
from dwt_hdpcpp.poisson import renewal
from dwt_hdpcpp.resize import resize_matrix
from dwt_hdpcpp.synthetic.fields import Field, power_spectrum
from dwt_hdpcpp.theory import detect, exact, laws, noise, prior, risk, scales
from dwt_hdpcpp.theory.stabilise import CompoundNoise, MatchedVST, matched_offset, root_mean, second_order_coefficient

LAWS = [CompoundNoise("poisson", {"alpha": 2.0}, 1.5), CompoundNoise("exponential", {"g": 1.0}),
        CompoundNoise("exponential", {"g": 2.0}, 2.0), CompoundNoise("gaussian", {"alpha": 1.0, "sd": 0.5}, 1.0),
        CompoundNoise("borel", {"n": 0.3}), CompoundNoise("geometric", {"theta": 0.4})]


# ------------------------------------------------------------------------------- Part I
def test_t1_poisson_limit_bounds_the_exact_distance(rng):
    for p in (np.full(20, 0.25), np.full(500, 0.01), rng.uniform(0, 0.4, 30)):
        r = laws.poisson_limit(p)
        assert r["lower"] <= r["tv"] <= r["stein_chen"] <= r["le_cam"]


def test_t3_decompounding_inverts_the_panjer_recursion(rng):
    f = cp.geometric(0.5).pmf()
    g = cp.panjer(1.2, f, 40)
    lam, h = laws.decompound(g)
    assert abs(lam - 1.2) < 1e-14 and np.abs(h - 1.2 * f[:41]).max() < 1e-13
    n, sd = 20000, laws.decompound_sd(g[:7], 20000)
    est = np.array([laws.decompound(rng.multinomial(n, g)[:7] / n)[1] for _ in range(300)])
    assert np.all(np.abs(est.std(axis=0, ddof=1)[1:] / sd[1][1:] - 1) < 0.25)


def test_t4_tilted_process_gives_the_tail(rng):
    f = cp.geometric(0.5).pmf()
    r = laws.tail(3.0, f, 30, 20000, rng)
    assert r["exact"] < r["chernoff"]
    assert abs(r["saddlepoint"] / r["exact"] - 1) < 0.02
    assert abs(r["importance"] - r["exact"]) < 5 * r["importance_se"]


def test_t5_normal_error_is_first_order_exact():
    lam, m, s = 400.0, 1.0, 0.5
    k = cp.cumulants(lam, cp.gaussian(m, s))
    n, t = np.arange(200, 640), np.linspace(-5, 5, 2001)
    F = stats.poisson.pmf(n, lam) @ stats.norm.cdf((k[0] + np.sqrt(k[1]) * t - n[:, None] * m) / (s * np.sqrt(n[:, None])))
    assert abs(np.abs(F - stats.norm.cdf(t)).max() / laws.normal_error(k[1], k[2]) - 1) < 0.01


# ------------------------------------------------------------------------------ Part II
@pytest.mark.parametrize("law", LAWS, ids=lambda q: q.label)
def test_t6_matched_offset_removes_the_first_order_term(law):
    a, a3, a4 = law.ratios
    x = np.array([200.0, 400.0])
    v = MatchedVST(law).moments(x)[1]
    c2 = second_order_coefficient(a, a3, a4, law.sigma)
    assert np.all(np.abs(x ** 2 * (v - 1) - c2) < 0.1 * max(abs(c2), 0.5))              # no term in 1/x is left
    g = MatchedVST(law, c="gat").moments(x)[1]
    assert np.all(np.abs(x * (g - 1) - (matched_offset(a, a3) - 0.375 * a)) < 0.05 * a + 5 * abs(c2) / 200)


@pytest.mark.parametrize("law", LAWS, ids=lambda q: q.label)
def test_t6_expectations_inverse_and_sampler_agree(law, rng):
    T, x = MatchedVST(law), np.array([0.4, 3.0, 60.0])
    assert np.abs(T.inverse(T.mean(x)) - x).max() < 1e-3
    y = law.sample(np.full(200000, 5.0), rng)
    m, v = T.moments(np.array([5.0]))
    f = T.forward(y)
    assert abs(f.mean() - m[0]) < 5 * f.std() / np.sqrt(f.size)
    assert abs(f.var() / v[0] - 1) < 0.03
    assert abs(y.mean() - 5) < 5 * y.std() / np.sqrt(y.size) and abs(y.var() / law.variance(5.0) - 1) < 0.03


def test_t6_poisson_case_is_anscombe():
    assert matched_offset(1.0, 1.0) == pytest.approx(3 / 8)
    assert second_order_coefficient(1.0, 1.0, 1.0) == pytest.approx(1 / 16)
    assert laws.cumulant_offset(10.0, 10.0, 10.0) == pytest.approx(3 / 8)
    z = np.array([-2.0, 0.0, 3.0])
    ref = [quad(lambda t, q=q: np.sqrt(q + t) * stats.norm.pdf(t), -q, 12.0, epsabs=1e-12, limit=400)[0] for q in z]
    assert np.abs(root_mean(z) - ref).max() < 1e-9


# ----------------------------------------------------------------------------- Part III
def test_t7_haar_coefficients_of_a_cpp_path(rng):
    lam, j, n = 0.1, 3, 200000
    L, P = 2 ** j, prior.haar_profile(j)
    N = rng.poisson(lam, (n, L - 1))
    d = np.zeros(n)
    for q in range(1, N.max() + 1):
        d -= ((N >= q) * rng.uniform(-1, 1, N.shape)) @ P
    e = prior.haar_cpp(lam, (1 / 3, 1 / 5), j)
    assert abs(np.mean(d == 0) - e["atom"]) < 5 * np.sqrt(e["atom"] / n)
    assert abs(np.mean(d * d) / e["variance"] - 1) < 0.03
    assert abs(np.mean(d ** 4) / np.mean(d * d) ** 2 - 3 - e["excess_kurtosis"]) < 0.4


def test_t7_blocks_of_a_line_mosaic(rng):
    f, L, s = Field("lines", {"tau": 0.1}), 4, []
    for _ in range(150):
        z = f.sample((64, 64), rng).reshape(16, L, 16, L)
        s.append(np.mean(z.max(axis=(1, 3)) == z.min(axis=(1, 3))))
    assert abs(np.mean(s) - prior.mosaic_block_constant(0.1, 2)) < 5 * np.std(s) / np.sqrt(len(s))


def test_t8_covariance_of_the_prior(rng):
    T, K, p = 9, 3, renewal.step_pmf("poisson", 2.0, 60)
    C = prior.same_state_probability(p, T, K)
    Z = np.empty((20000, T), dtype=int)
    for r in range(Z.shape[0]):
        k, st = 0, renewal.sample_segments(p, T, rng)
        for a, b in zip(st, list(st[1:]) + [T]):
            Z[r, a:b] = k
            k = (k + 1 + rng.integers(K - 1)) % K
    assert np.abs((Z[:, :, None] == Z[:, None, :]).mean(axis=0) - C).max() < 0.02
    g = renewal.step_pmf("geometric", 3.0, 800)
    assert np.allclose(prior.mosaic_correlation(g, 6), 0.75 ** np.arange(7), atol=1e-9)


def test_t9_marginal_step_and_divergence():
    p = prior.marginal_step(1.0, 0.5, 400)
    assert np.allclose(p[1:], renewal.step_pmf("geometric", 2.0, 400)[1:], atol=1e-14)
    lam, kl = prior.closest_step(renewal.step_pmf("poisson", 4.0, 200), "geometric")
    assert abs(lam - 4.0) < 1e-3 and kl > 0.2                                           # moment matching


@pytest.mark.parametrize("duration", ["poisson", "geometric", "negbin"])
def test_t10_t11_sampler_reproduces_the_exact_posterior(duration):
    from dwt_hdpcpp import native
    rng = np.random.default_rng(5)
    st = NodeStats.from_data(np.array([0.0, 0.1, -0.1, 0.9, 0.7, 0.8, 0.05])[None, :] + 0.35 * rng.standard_normal((2, 7)))
    cfg = HDPCPPConfig(K=3, m0=0.0, k0=0.2, a0=2.5, b0=0.2, duration=duration)
    e = exact.posterior(cfg, st, 16, 12)
    assert e["weights"].sum() == pytest.approx(1.0) and e["segments"].sum() == pytest.approx(1.0)
    m = HDPCPP(cfg, np.random.default_rng(1))
    m.init_from_path(st, np.zeros(7, dtype=np.int64))
    b, n = np.zeros((10, 7)), 400
    for q in range(10):
        for _ in range(n):
            b[q, [s[0] for s in m.sweep(st)[1:]]] += 1.0 / n
    se = b[1:].std(axis=0, ddof=1) / 3.0
    assert np.all(np.abs(b[1:].mean(axis=0) - e["boundary"]) < 5 * se + 0.01)
    if native.available():
        r = native.run(m, st, 300000, 1000, seed=3)
        assert np.abs(r["boundary"] - e["boundary"]).max() < 0.01
        assert np.abs(r["coassign"] - e["coassign"]).max() < 0.012
        assert np.abs(r["mean"] - e["mean"]).max() < 0.01


def test_t11_geweke_test_of_the_python_sweep():
    """Data given the parameters, then one sweep: the concentrations keep their prior law."""
    cfg = HDPCPPConfig(K=3, m0=0.0, k0=0.5, a0=3.0, b0=1.0)
    rng = np.random.default_rng(11)
    m = HDPCPP(cfg, rng)
    st = NodeStats.from_data(rng.standard_normal((2, 6)))
    m.init_from_path(st, np.zeros(6, dtype=np.int64))
    segs, out = m.sweep(st), []
    for _ in range(6000):
        z = np.concatenate([np.full(d, k) for _t, d, k, _c in segs])
        y = m.state.mu[z] + np.sqrt(m.state.sig2[z]) * rng.standard_normal((2, 6))
        segs = m.sweep(NodeStats.from_data(y))
        out.append((np.exp(-m.state.alpha), np.exp(-m.state.gamma)))                    # bounded functions of Ga(1, 1)
    b = np.array(out[600:]).reshape(27, -1, 2).mean(axis=1)
    assert np.all(np.abs(b.mean(axis=0) - 0.5) < 5 * b.std(axis=0, ddof=1) / np.sqrt(27))


@pytest.mark.parametrize("duration", ["poisson", "geometric", "negbin"])
def test_t11_independent_runs_keep_the_prior_law(duration):
    """Truth, data, then sweeps from the truth: every parameter must stay a draw from its prior (exact p-values)."""
    from dwt_hdpcpp import native
    if not native.available():
        pytest.skip("no C compiler")
    cfg = HDPCPPConfig(K=4, m0=0.0, k0=0.5, a0=3.0, b0=1.0, duration=duration)
    r = native.restart(cfg, np.full(10, 2.0), 6000, 20, seed=3)
    s = r["scalars"]
    for v, law in ((s["alpha"], stats.expon()), (s["gamma"], stats.expon()),
                   (r["mu"][:, 0], stats.t(6, 0.0, np.sqrt(1.0 / 1.5))), (r["sig2"][:, 0], stats.invgamma(3.0))):
        assert stats.kstest(v, law.cdf).pvalue > 1e-4
    # the update of release 1.0 fails the same test
    old = native.restart(HDPCPPConfig(**{**cfg.__dict__, "exact_hyper": False}), np.full(10, 2.0), 6000, 20, seed=3)
    assert stats.kstest(old["scalars"]["alpha"], "expon").pvalue < 1e-6


@pytest.mark.parametrize("duration,learn,exact,last", [
    ("poisson", False, True, (0.517675930092896, 3.61049165684252, -43.6829543232)),
    ("geometric", False, True, (0.243731113148147, 0.250322966607715, -53.8970601942)),
    ("negbin", True, True, (0.148148859895072, 1.96820872166089, -45.0537001194)),
    ("poisson", False, False, (2.14567042126654, 0.634081167136755, -44.4120464916)),
    ("negbin", False, False, (0.953067384843519, 0.329165891575083, -43.3201175036))])
def test_native_chain_is_the_same_on_every_system(duration, learn, exact, last):
    """alpha, gamma and the log-likelihood after 400 sweeps: a chain must not depend on the compiler or the processor."""
    from dwt_hdpcpp import native
    if not native.available():
        pytest.skip("no C compiler")
    y = np.repeat([0.0, 2.0, -1.0, 2.0], [9, 7, 12, 8]) + 0.4 * np.random.default_rng(3).standard_normal((2, 36))
    m = HDPCPP(HDPCPPConfig(K=8, duration=duration, exact_hyper=exact, nb_learn_shape=learn), np.random.default_rng(1))
    st = NodeStats.from_data(y, np.ones_like(y))
    m.init_from_path(st, np.arange(36) // 9)
    s = native.run(m, st, 400, thin=1, seed=5)["scalars"]
    assert (s["alpha"][-1], s["gamma"][-1], s["loglik"][-1]) == pytest.approx(last, rel=1e-8)


LAST_DIGIT = """
#include <math.h>
#include <stdint.h>
static double err(double v) {                          /* v, or one of its two neighbours: the error of another library */
    static uint64_t s = 88172645463325252ULL; s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    const int k = (int)((s >> 20) % 3);
    if (k == 0 || !(fabs(v) < 1e300) || fabs(v) < 1e-290 || v == 1.0) return v;
    return nextafter(v, k == 1 ? INFINITY : -INFINITY);
}
#define log(x) err((log)(x))
#define exp(x) err((exp)(x))
#define log1p(x) err((log1p)(x))
#define lgamma(x) err((lgamma)(x))
#include "hdpcpp_kernel.c"
"""


@pytest.mark.parametrize("duration", ["poisson", "geometric", "negbin"])
def test_native_chain_does_not_hang_on_the_last_digit(duration, tmp_path, monkeypatch):
    """A chain with an error in the last digit of every function value stays with the chain without (it left it after 1,000 to 8,000 sweeps)."""
    import ctypes
    import subprocess

    from dwt_hdpcpp import native
    if not native.available():
        pytest.skip("no C compiler")
    (tmp_path / "last_digit.c").write_text(LAST_DIGIT)
    lib = tmp_path / "last_digit.so"
    subprocess.run([native.compiler(), *native.FLAGS, f"-I{native.SOURCE.parent}", str(tmp_path / "last_digit.c"), "-o", str(lib), "-lm"], check=True)
    cfg = HDPCPPConfig(K=4, k0=0.5, a0=3.0, b0=1.0, duration=duration, nb_learn_shape=duration == "negbin")
    a = native.geweke(cfg, np.full(10, 2.0), 40000, 1, seed=3)["scalars"]
    monkeypatch.setattr(native, "library", lambda: ctypes.CDLL(str(lib)))
    b = native.geweke(cfg, np.full(10, 2.0), 40000, 1, seed=3)["scalars"]
    assert any((a[k] != b[k]).any() for k in ("alpha", "loglik"))                                   # the errors are there
    for k in ("n_segments", "n_states"):
        assert np.array_equal(a[k], b[k])
    for k in ("alpha", "gamma"):
        assert np.allclose(a[k], b[k], rtol=1e-6, atol=0.0)


def test_python_chain_does_not_hang_on_the_last_digit(monkeypatch):
    """The same for the sampler in Python, with a prior that often makes the tables run into the billions (release 1.1 left the chain after 734 sweeps)."""
    from types import SimpleNamespace

    from dwt_hdpcpp import hdp, hdpcpp
    errors = np.random.default_rng(99)

    def err(v):
        v = np.asarray(v, dtype=np.float64)
        w = np.nextafter(v, errors.choice([-np.inf, np.inf], v.shape))
        w = np.where((errors.integers(0, 3, v.shape) > 0) & np.isfinite(v) & (np.abs(v) > 1e-290) & (v != 1.0), w, v)
        return w if w.ndim else np.float64(w)
    noisy = SimpleNamespace(**{**vars(np), **{f: (lambda g: lambda *a, **k: err(g(*a, **k)))(getattr(np, f)) for f in ("exp", "log", "log1p", "logaddexp", "sqrt")}})
    st = NodeStats.from_data(np.repeat([0.0, 3.0, 0.0], 3)[None, :] + 0.3 * np.random.default_rng(2).standard_normal((2, 9)))

    def chain(numpy):
        for module in (hdp, hdpcpp):
            monkeypatch.setattr(module, "np", numpy)
        m = HDPCPP(HDPCPPConfig(K=4, k0=0.2, a0=2.5, b0=0.2, b_gamma=20.0), np.random.default_rng(2))
        m.init_from_path(st, np.zeros(9, dtype=np.int64))
        return np.array([(len(m.sweep(st)), m.state.alpha, m.state.gamma) for _ in range(1000)])
    a, b = chain(np), chain(noisy)
    assert (a[:, 0] == b[:, 0]).all() and (a != b).any() and np.allclose(a, b, rtol=1e-6, atol=0.0)


def test_very_large_gamma_and_poisson_variates(rng):
    from dwt_hdpcpp.hdp import LARGE, gamma_variate, poisson_variate
    n = 200000
    for f in (gamma_variate, poisson_variate):                                                         # moments on both sides of the switch
        for a in (0.9 * LARGE, 1.1 * LARGE, 1e30):
            z = (f(rng, np.full(n, a)) - a) / np.sqrt(a)
            assert abs(z.mean()) < 4 / np.sqrt(n) and abs(z.var() - 1) < 4 * np.sqrt(2 / n)
    g = gamma_variate(rng, np.array([0.5, 3.0, 1e200]))
    assert g.shape == (3,) and np.isfinite(g).all() and g[2] == pytest.approx(1e200, rel=1e-12)
    assert float(poisson_variate(rng, 1e200)) == pytest.approx(1e200, rel=1e-12)


def test_native_kernel_messages_match_python(rng):
    from dwt_hdpcpp import native
    if not native.available():
        pytest.skip("no C compiler")
    for dur in ("poisson", "geometric", "negbin"):
        m = HDPCPP(HDPCPPConfig(K=4, duration=dur), rng)
        m.state.lam, m.state.pibar = rng.uniform(0.2, 9, 4), rng.dirichlet(np.ones(4), size=4)
        ell = rng.normal(size=(12, 4))
        _, logp, logS, Bs, B = m.backward(ell)
        lp, lS, bs, b = native.messages(m, ell)
        for u, v in ((logp[1:], lp), (logS[1:], lS), (Bs, bs), (B, b)):
            assert np.abs(u - v).max() < 1e-11


def test_t12_price_and_detection_probability(rng):
    N1, N2, k0, d = 12, 30, 1e-3, 1.1
    c = [detect.log_bayes_factor_exact(rng.standard_normal(N1), d + rng.standard_normal(N2), 1.0, k0) for _ in range(4000)]
    p = float(detect.detection_probability(d, N1, N2, k0))
    assert abs(np.mean(np.array(c) > 0) - p) < 5 * np.sqrt(p * (1 - p) / 4000) + 0.005
    assert float(detect.detection_probability(detect.smallest_detectable(N1, N2, k0), N1, N2, k0)) == pytest.approx(0.5, abs=1e-3)


# ------------------------------------------------------------------------------ Part IV
@pytest.mark.parametrize("s", [2, 3])
def test_t13_resampling_is_diagonal_up_to_folding(s):
    n = 24
    f = risk.folding(n * s, s)
    keep = f.weight > 0
    for m in ("bicubic", "lanczos3", "bilinear"):
        a, leak = risk.amplitude_of_upsampler(resize_matrix(n, n * s, float(s), m, True), s)
        assert leak < 1e-13 and np.abs(a - risk.interpolation_amplitude(m, f.omega, s))[keep].max() < 1e-12
    g, leak = risk.response_of_degradation(resize_matrix(n * s, n, 1.0 / s, "bicubic", True), s)
    assert leak < 1e-13 and np.abs(g - risk.degradation_response("bicubic", f.omega, s))[keep].max() < 1e-12


@pytest.mark.parametrize("s", [2, 3])
def test_t13_degradation_and_zero_padding_in_the_dct_domain(s, rng):
    Y = rng.normal(size=(8 * s, 10 * s))
    for deg in ("ideal", "bicubic"):
        assert np.abs(risk.lr_from_dct(dctn(Y, norm="ortho"), s, deg) - degrade(Y, s, deg, rounding=False)).max() < 1e-12


def test_t14_covariance_of_the_dct_coefficients():
    R = risk.basis_correlation(24, np.arange(24), np.arange(24))
    assert np.abs(R - risk.dct_variance(24)).max() < 1e-13


@pytest.mark.parametrize("name,params", [("lines", {"tau": 0.1}), ("leaves", {"rmin": 2.0, "rmax": 20.0})])
def test_t14_exact_risk_equals_the_measured_error(name, params, rng):
    f, n, s = Field(name, params), 48, 2
    cc = risk.ClassCovariance.stationary(f.covariance, (n, n), s)
    spec = FilterSpec.for_scale(s)
    c = daub8_start(spec)
    Y = [f.sample((n, n), rng) for _ in range(150)]
    X = [degrade(y, s, "bicubic", rounding=False) for y in Y]
    for meth in ("bicubic", "ideal", "start"):
        up = (lambda x: wzp(x, spec.half_to_full(c), s)) if meth == "start" else (lambda x, m=meth: baseline(x, s, m))
        e = np.array([np.mean((y - up(x)) ** 2) for x, y in zip(X, Y)])
        assert abs(e.mean() - risk.risk(cc, meth, "bicubic")) < 5 * e.std(ddof=1) / np.sqrt(e.size)
    # the population statistics describe the same risk
    st = risk.population_statistics(cc, spec, "bicubic")
    assert st.sse(spec.normalised(c)) / st.pixels == pytest.approx(risk.risk(cc, (spec, c), "bicubic"), rel=1e-10)


def test_t14_best_linear_filter_and_the_band_edge():
    S = 100.0 * power_spectrum((96, 96), 3.0, 0.1)
    cc = risk.ClassCovariance.diagonal(S, 2)
    assert risk.risk(cc, "ideal", "ideal") == pytest.approx(risk.lmmse_risk(cc, "ideal"), rel=1e-12)      # (a)
    a, r = risk.optimal_filter(cc, FilterSpec.for_scale(2), "ideal")
    assert abs(a[4] - 0.5) < 0.04 and risk.lmmse_risk(cc, "ideal") < r < risk.risk(cc, "start", "ideal")  # (b)


@pytest.mark.parametrize("s", [2, 3])
def test_t15_statistics_replace_the_images(s, small_gallery):
    spec = FilterSpec.for_scale(s)
    pairs = small_gallery(s, "ideal", 3, 72)
    c0 = daub8_start(spec)
    sts = [risk.pair_statistics(X, Y, spec) for X, Y in pairs]
    X, Y = pairs[0]
    e = np.sum((Y - wzp(X, spec.half_to_full(c0), s)) ** 2)
    assert sts[0].sse(spec.normalised(c0)) == pytest.approx(e, rel=1e-10)
    c, sse, cov = lm_fit(X, Y, spec, c0, 40)
    a, E, cov2 = risk.least_squares_filter(sts[0], spec)
    assert np.abs(spec.normalised(c) - a).max() < 1e-6 and E == pytest.approx(sse, rel=1e-9)
    assert np.abs(cov2 / cov - 1).max() < 1e-3
    pooled = spec.normalised(pooled_lm(pairs, spec, c0, 40))
    assert np.abs(pooled - risk.least_squares_filter(sts[0] + sts[1] + sts[2], spec)[0]).max() < 1e-6


def test_t15_learning_rate_of_a_gaussian_field(rng):
    shape, spec = (24, 24), FilterSpec.for_scale(2)
    f = Field("power", {"beta": 3.0, "w0": 0.06})
    cc = risk.ClassCovariance.diagonal(f.sd ** 2 * power_spectrum(shape, 3.0, 0.06), 2)
    L = risk.excess_risk_rate(cc, spec)
    pop, J, ex = risk.population_statistics(cc, spec), 16, []
    for _ in range(60):
        Y = [f.sample(shape, rng) - f.mean for _ in range(J)]
        q = [risk.pair_statistics(degrade(y, 2, "ideal", rounding=False), y, spec) for y in Y]
        ex.append(pop.sse(risk.least_squares_filter(sum(q[1:], q[0]), spec)[0]) / pop.pixels - L["risk"])
    assert min(ex) > -1e-9
    assert abs(np.mean(ex) - L["rate"] / J) < 5 * np.std(ex, ddof=1) / np.sqrt(60)


def test_t15_what_the_weights_of_the_pairs_mean(rng):
    """Part (d): pooled error and mean PSNR, their stationary points and the averages of the single-pair filters."""
    spec, f = FilterSpec.for_scale(2), Field("leaves", {"rmin": 2.0, "rmax": 40.0})
    free, full = spec.free, lambda z: risk._fixed_amplitude(spec, z)
    q = []
    for n in (64, 96, 96, 128, 64):
        Y = f.sample((n, n), rng) - f.mean
        q.append(risk.pair_statistics(degrade(Y, 2, "ideal", rounding=False) + 2 * rng.standard_normal((n // 2, n // 2)), Y, spec))
    ls, mp = risk.least_squares_filter(sum(q[1:], q[0]), spec)[0], risk.mean_psnr_filter(q, spec)
    g = sum(k.pixels * k.gradient(mp)[free] / k.sse(mp) for k in q)
    assert np.abs(g).max() < 1e-5 * max(np.abs(k.pixels * k.gradient(mp)[free] / k.sse(mp)).max() for k in q)
    assert risk.mean_psnr(q, mp) > risk.mean_psnr(q, ls) and sum(k.sse(mp) for k in q) > sum(k.sse(ls) for k in q)
    assert risk.mean_psnr(q, mp, np.ones(5)) < risk.mean_psnr(q, risk.mean_psnr_filter(q, spec, np.ones(5)), np.ones(5))
    one = [risk.least_squares_filter(k, spec) for k in q]
    H = [k.hessian(a)[np.ix_(free, free)] for k, (a, _, _) in zip(q, one)]
    spread = max(np.abs(a - ls).max() for a, _, _ in one)
    for w, target in ((np.ones(5), ls), ([k.pixels / E for k, (_, E, _) in zip(q, one)], mp)):
        A = np.linalg.solve(sum(v * h for v, h in zip(w, H)), sum(v * h @ a[free] for v, h, (a, _, _) in zip(w, H, one)))
        assert np.abs(full(A) - target).max() < 0.2 * spread                           # first order in the spread


def test_t15_a_pair_that_is_fitted_exactly_decides_alone(rng):
    spec, f = FilterSpec.for_scale(2), Field("leaves", {"rmin": 2.0, "rmax": 40.0})
    a1 = spec.normalised(daub8_start(spec))
    a1[spec.free] += 0.05
    c1 = spec.from_normalised(a1)
    X = degrade(f.sample((48, 48), rng), 2, "ideal", rounding=False)
    pairs = [(X, wzp(X, spec.half_to_full(c1), 2))]                                    # reproduced by the filter c1
    for _ in range(8):
        Y = f.sample((96, 96), rng)
        pairs.append((degrade(Y, 2, "ideal", rounding=False), Y))
    q = [risk.pair_statistics(*k, spec) for k in pairs]
    local, near = risk.mean_psnr_filter(q, spec), [risk.mean_psnr(q, a1 + d * (np.arange(8) == 3), np.ones(9)) for d in (1e-2, 1e-4, 1e-6)]
    assert np.abs(local - a1).max() > 0.1 and np.all(np.diff(near) > 3) and near[-1] > risk.mean_psnr(q, local, np.ones(9))   # unbounded at a1
    fits = {w: [_pair_fit(*k, spec, daub8_start(spec), FilterLearningConfig(engine="native", pair_variance=w)) for k in pairs] for w in ("own", "common")}
    mean = {w: sum(spec.normalised(c)[spec.free] / np.diag(V) for c, V in fits[w]) / sum(1 / np.diag(V) for _, V in fits[w]) for w in fits}
    assert np.abs(mean["own"] - a1[spec.free]).max() < 1e-6 and np.abs(mean["common"] - a1[spec.free]).max() > 0.01
    c, V = _pair_fit(*pairs[1], spec, daub8_start(spec), FilterLearningConfig(pair_variance="common", lm_iters=40))   # the engines agree
    assert np.abs(V / fits["common"][1][1] - 1).max() < 1e-3


@pytest.mark.parametrize("engine", ["python", "native"])
def test_t15_an_image_without_an_edge_has_no_weight(rng, engine):
    """It has neither curvature nor residual: the learned filter must be the same with and without it."""
    from dwt_hdpcpp import native
    from dwt_hdpcpp.filter_learning import learn_filter
    if engine == "native" and not native.available():
        pytest.skip("no C compiler")
    spec, f = FilterSpec.for_scale(2), Field("leaves", {"rmin": 2.0, "rmax": 40.0})
    pairs = [(degrade(Y, 2, "ideal", rounding=False), Y) for Y in (f.sample((64, 64), rng) for _ in range(3))]
    flat = (np.full((32, 32), 90.0), np.full((64, 64), 90.0))
    cfg = FilterLearningConfig(sweeps_per_pair=100, engine=engine)
    c, V = _pair_fit(*flat, spec, daub8_start(spec), cfg)
    assert np.all(np.isinf(np.diag(V))) and np.allclose(c, daub8_start(spec))
    ref = learn_filter(pairs, spec, cfg, np.random.default_rng(1)).c
    for bank in ([flat] + pairs, pairs + [flat], pairs[:2] + [flat] + pairs[2:]):
        r = learn_filter(bank, spec, cfg, np.random.default_rng(1))
        np.testing.assert_allclose(r.c, ref, atol=1e-12)
    np.testing.assert_allclose(learn_filter([flat], spec, cfg, np.random.default_rng(1)).c, daub8_start(spec))
    Y, W = rng.standard_normal((4, 5)), np.ones((4, 5))
    W[2] = 0.0
    a, b = NodeStats.from_data(Y, W), NodeStats.from_data(np.delete(Y, 2, 0))
    assert all(np.allclose(getattr(a, k), getattr(b, k)) for k in ("n", "sw", "swy", "swyy", "slogw"))


def test_t16_no_estimator_beats_the_linear_one_on_a_gaussian_field(rng):
    from dwt_hdpcpp.synthetic.studies import bundled
    f = Field("power", {"beta": 3.0, "w0": 0.06})
    cc = risk.ClassCovariance.diagonal(f.sd ** 2 * power_spectrum((96, 96), 3.0, 0.06), 2)
    m, e = bundled("ideal", 2), []
    for _ in range(12):
        Y = f.sample((96, 96), rng)
        X = degrade(Y, 2, "ideal", rounding=False)
        e.append(np.mean((Y - m.upscale(X)) ** 2) - np.mean((Y - baseline(X, 2, "ideal")) ** 2))
    assert risk.risk(cc, "ideal", "ideal") == pytest.approx(risk.lmmse_risk(cc, "ideal"), rel=1e-12)
    assert np.mean(e) > 0                                                              # the DCT is the bound


# ------------------------------------------------------------------------------- Part V
def test_p17_blind_noise_estimate(rng):
    from dwt_hdpcpp.synthetic.studies import bundled
    law = CompoundNoise("exponential", {"g": 1.0}, 3.0)
    ramp = np.tile(np.linspace(16, 240, 256), (256, 1))
    E = np.array([[e.sigma2, e.a] for e in (noise.estimate_noise(law.sample(ramp, rng)) for _ in range(12))])
    cr = np.sqrt(np.diag(noise.cramer_rao(noise.block_statistics(ramp)[0], 2.0, 9.0)))
    assert np.all(np.abs(E.mean(axis=0) - [9.0, 2.0]) < 5 * 2 * cr / np.sqrt(12))
    img = Field("lines", {"tau": 0.1}).sample((256, 256), rng)
    e = noise.estimate_noise(law.sample(img, rng))
    assert abs(e.variance(img.mean()) / law.variance(img.mean()) - 1) < 0.15
    e = noise.estimate_noise(img)                                       # an image without noise: exactly zero
    assert (e.a, e.sigma2) == (0.0, 0.0)
    m, X = bundled("ideal", 2), img[:96, :96]
    out = m.upscale(X, noise="auto")
    assert m.last_noise == {"a": 0.0, "sigma_r": 0.0} and np.array_equal(out, m.upscale(X))


# ------------------------------------------------------------------------------ Part VI
def test_t18_truncation_of_the_dirichlet_process():
    for n, g, K in ((6, 1.0, 5), (8, 2.0, 12)):
        r = prior.truncation(n, g, K)
        assert r["mass"] == pytest.approx(1.0, abs=1e-12)
        # both laws are probabilities: the ratio has mean 1 under the Chinese restaurant process
        lim = prior.truncation(n, g, 10 ** 7)
        assert lim["tv"] < 1e-5 and lim["tv"] == pytest.approx(lim["first_order"], rel=1e-4)
        assert abs(prior.truncation(n, g, 400)["tv"] / prior.truncation(n, g, 400)["first_order"] - 1) < 0.02
    # three labels by hand: all different with probability (1 - 1/K)(1 - 2/K) under K equal, concentrated atoms
    r = prior.truncation(3, 2.0, 4)["ratio"]
    assert r[(1, 1, 1)] == pytest.approx(0.75 * 0.5) and r[(2, 1)] == pytest.approx(0.75 * (1 + 0.5))
    assert r[(3,)] == pytest.approx((1 + 0.5) * (1 + 0.25))


@pytest.mark.parametrize("s", [2, 3])
def test_p20_the_closest_tight_frame(s, rng):
    from dwt_hdpcpp import Model
    from dwt_hdpcpp.dwt import analysis_matrix, tight_bank
    bank = Model.bundled(s, "bicubic").bank
    tight = tight_bank(bank, s)
    n = 180 * s

    def analysis(filters):
        return np.vstack([analysis_matrix(f, n, s, mode="periodic").toarray() for f in filters])
    A, T = analysis(bank), analysis(tight)
    assert np.linalg.eigvalsh(A.T @ A)[-1] > 1.7 and np.allclose(T.T @ T, np.eye(n), atol=2e-5)
    for f, t in zip(bank, tight):                                                        # the symmetries stay
        sign = 1.0 if np.allclose(f, f[::-1]) else -1.0
        assert np.allclose(t, sign * t[::-1], atol=1e-12)
    if s == 2:                                                                           # (a): no alias, the response is P
        w = 2 * np.pi * np.arange(n) / n
        P = 0.5 * sum(np.abs(np.exp(-1j * np.outer(w, np.arange(f.size))) @ f) ** 2 for f in bank)
        x = rng.standard_normal(n)
        assert np.allclose(np.fft.fft(A.T @ (A @ x)), P * np.fft.fft(x), atol=1e-9)
    d0 = np.sum((A - T) ** 2)                                                            # (c): other tight frames are farther away
    for angle in (-0.3, 0.02, 0.3):
        turn = np.eye(s)
        turn[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        assert np.sum((A - np.kron(turn, np.eye(n // s)) @ T) ** 2) > d0 + 1e-3
    assert np.sum((A - np.roll(T, 1, axis=1)) ** 2) > d0


def test_p20_noise_removal_with_the_model_of_bicubic_images():
    from dwt_hdpcpp import Model, compound_poisson_noise, psnr
    from dwt_hdpcpp.datasets import example_image
    from dwt_hdpcpp.denoise import denoise
    bank = Model.bundled(2, "bicubic").bank
    X = example_image("coffee")[:192, :256]
    Xn = compound_poisson_noise(X, 1.0, rng=np.random.default_rng(1))
    noisy, old, new = psnr(X, Xn), psnr(X, denoise(Xn, bank, 2, 1.0, tight=False)), psnr(X, denoise(Xn, bank, 2, 1.0))
    assert new > noisy + 2.0 and old < noisy                                              # release 1.1 made it worse


def test_t19_gain_of_the_detail_bands(rng):
    from dwt_hdpcpp.synthetic.studies import bundled, scale_field
    P, T = rng.standard_normal((8, 8)), rng.standard_normal((8, 8))
    r, e = scales.best_gain(P, T), float(np.sum(P * P))
    for rho in (-0.5, 0.3, 1.0):
        assert np.sum((T - rho * P) ** 2) - np.sum(T ** 2) == pytest.approx(float(scales.error_change(rho, r, e)))
        assert bool(scales.helps(rho, r)) == (0 < rho < 2 * r)
    m = bundled("ideal", 2)
    q = {}
    for name, blur in (("lines", 0.0), ("lines", 1.0), ("gauss-lines", 0.0)):
        rows = []
        for _ in range(4):
            Y = scale_field(name, blur, 96, rng)
            rows += scales.gains(m, degrade(Y, 2, "ideal", rounding=False), Y)
        w = np.array([v["energy"] for v in rows])
        q[name, blur] = [np.sum(w * np.array([v[k] for v in rows])) / w.sum() for k in ("rho_21", "rho_10")]
    assert abs(q["lines", 0.0][0] / q["lines", 0.0][1] - 1) < 0.15                       # scale-free: the same gain
    assert q["lines", 1.0][0] > 1.5 * q["lines", 1.0][1]                                 # blurred: overestimated
    assert abs(q["gauss-lines", 0.0][0]) < 0.2 and abs(q["gauss-lines", 0.0][1]) < 0.2     # no edges: no gain


def test_t19_corrected_gains(rng, tmp_path):
    from dwt_hdpcpp import Model
    from dwt_hdpcpp.dwt import detail_keys
    from dwt_hdpcpp.interscale import fit_detail_targets
    from dwt_hdpcpp.model import blur_factor
    from dwt_hdpcpp.synthetic import tags
    from dwt_hdpcpp.synthetic.studies import scale_field
    f = lambda w: 1.3 * np.exp(-(w / 0.85) ** 2)                                        # (d): exact for a Gaussian law
    for s in (2, 3):
        q21, q32 = (np.array([[2 * f(w), 2.0], [3 * f(w), 3.0]]) for w in (1.2 / s, 1.2 / s ** 2))
        assert f(1.2 / s) * blur_factor(q21, q32, s) == pytest.approx(f(1.2), rel=1e-12)
    assert blur_factor(np.array([[2.0, 1.0]]), np.array([[1.0, 1.0]]), 2) == 1.0         # never enlarges a gain
    m = Model.load(tags.REPO_ROOT / "models" / "hdpcpp_ideal_x2.npz")
    e = {}
    for blur in (0.0, 1.5):
        for g in ("two-scales", "three-scales"):
            r = np.random.default_rng(3)
            e[blur, g] = 0.0
            for _ in range(3):
                Y = scale_field("lines", blur, 144, r)
                X = degrade(Y, 2, "ideal", rounding=False)
                e[blur, g] += np.sum((m.upscale(X, gains=g) - Y) ** 2)
    assert e[1.5, "three-scales"] < 0.7 * e[1.5, "two-scales"] and e[0.0, "three-scales"] < 1.05 * e[0.0, "two-scales"]
    pairs = [(degrade(Y, 2, "bicubic", rounding=False), Y) for Y in (scale_field("leaves", 0.0, 96, rng) for _ in range(3))]
    k = m.calibrate(pairs)                                                               # (e): the minimum of a parabola

    def training_error(c):
        t = 0.0
        for X, Y in pairs:
            rho, P = m.validated_gains(X), m.interscale.predict(X)
            T = fit_detail_targets(Y - wzp(X, m.h, 2), m.bank, 2, 20)
            t += sum(np.sum((T[b] - c * g * P[b]) ** 2) for g, b in zip(rho, detail_keys(2)))
        return t
    assert training_error(k) < min(training_error(0.99 * k), training_error(1.01 * k))
    np.testing.assert_allclose(m.validated_gains(pairs[0][0], "calibrated"), k * m.validated_gains(pairs[0][0]))
    m.save(tmp_path / "m.npz")
    assert Model.load(tmp_path / "m.npz").gain_factor == pytest.approx(k)
    with pytest.raises(ValueError):
        m.validated_gains(pairs[0][0], "four-scales")
    m.gain_factor = None
    with pytest.raises(ValueError):
        m.upscale(pairs[0][0], gains="calibrated")
