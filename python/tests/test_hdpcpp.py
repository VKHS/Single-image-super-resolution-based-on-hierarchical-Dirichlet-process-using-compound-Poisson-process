import itertools

import numpy as np
import pytest

from dwt_hdpcpp.hdp import crt, logsumexp
from dwt_hdpcpp.hdpcpp import (HDPCPP, HDPCPPConfig, NodeStats, path_from_segments, segments_from_path)


def _random_state(model, rng):
    s = model.state
    K = model.cfg.K
    s.pi0 = rng.dirichlet(np.ones(K))
    s.pibar = rng.dirichlet(np.ones(K), size=K)
    s.lam = rng.uniform(0.2, 3.0, K)
    s.mu = rng.uniform(0, 1, K)
    s.sig2 = rng.uniform(0.01, 0.2, K)
    if model.cfg.duration == "negbin":
        s.r = rng.choice([1.0, 2.5, 7.0, 30.0], K)


def _path_logprob(model, z, ell, logp, logS):
    s = model.state
    segs = segments_from_path(z)
    lp = np.log(s.pi0[segs[0][2]])
    Pi = s.Pi
    for i, (t, d, k, cens) in enumerate(segs):
        lp += logS[d, k] if cens else logp[d, k]
        if i + 1 < len(segs):
            lp += np.log(Pi[k, segs[i + 1][2]])
    return lp + sum(ell[t, z[t]] for t in range(len(z)))


@pytest.mark.parametrize("duration", ["poisson", "geometric", "negbin"])
def test_backward_messages_equal_brute_force_enumeration(duration):
    rng = np.random.default_rng(3)
    model = HDPCPP(HDPCPPConfig(K=3, duration=duration), rng)
    _random_state(model, rng)
    T = 5
    ell = rng.normal(0, 1, (T, 3))
    _, logp, logS, Bstar, _ = model.backward(ell)
    total = logsumexp(np.log(model.state.pi0) + Bstar[0])
    brute = logsumexp(np.array([_path_logprob(model, np.array(z), ell, logp, logS)
                                for z in itertools.product(range(3), repeat=T)]))
    assert np.isclose(total, brute)


def test_geometric_steps_give_the_hmm():
    """With geometric steps the model is an HMM: self-transition 1-p_k, switch p_k Pi[k, k']."""
    rng = np.random.default_rng(4)
    model = HDPCPP(HDPCPPConfig(K=3, duration="geometric"), rng)
    _random_state(model, rng)
    T = 6
    ell = rng.normal(0, 1, (T, 3))
    _, _, _, Bstar, _ = model.backward(ell)
    total = logsumexp(np.log(model.state.pi0) + Bstar[0])
    p = 1.0 / (1.0 + model.state.lam)
    A = model.state.Pi * p[:, None] + np.diag(1.0 - p)
    a = model.state.pi0 * np.exp(ell[0])
    for t in range(1, T):
        a = (a @ A) * np.exp(ell[t])
    assert np.isclose(total, np.log(a.sum()))


def test_negbin_steps_connect_geometric_and_poisson():
    """r = 1 gives the geometric (HMM) step exactly, r -> infinity the Poisson (CPP) step."""
    rng = np.random.default_rng(5)
    T = 150
    tabs = {}
    for dur, r in (("geometric", 1.0), ("poisson", 1.0), ("negbin", 1.0), ("negbin", 1e7), ("negbin", 3.0)):
        m = HDPCPP(HDPCPPConfig(K=3, duration=dur, nb_shape=r), rng)
        m.state.lam = np.array([0.4, 2.0, 6.5])
        tabs[(dur, r)] = m.duration_tables(T)
    for a, b in zip(tabs[("negbin", 1.0)], tabs[("geometric", 1.0)]):
        assert np.allclose(a[1:], b[1:], atol=1e-12)
    for a, b in zip(tabs[("negbin", 1e7)], tabs[("poisson", 1.0)]):
        assert np.allclose(np.exp(a[1:20]), np.exp(b[1:20]), atol=1e-5)
    logp, logS = tabs[("negbin", 3.0)]
    pmf = np.exp(logp)
    assert np.allclose(pmf.sum(axis=0), 1.0, atol=1e-8)                       # proper law on d >= 1
    tail = np.cumsum(pmf[::-1], axis=0)[::-1]                                  # sum_{d' >= d} p(d')
    assert np.allclose(np.exp(logS[1:]), tail[1:], atol=1e-9)
    mean = (np.arange(T + 1)[:, None] * pmf).sum(axis=0)
    assert np.allclose(mean, 1.0 + np.array([0.4, 2.0, 6.5]), atol=1e-6)


def test_negbin_shape_is_learned_from_the_steps():
    """p(r | steps) on the grid, p integrated out: geometric steps -> small r, Poisson steps -> large r."""
    rng = np.random.default_rng(6)
    m = HDPCPP(HDPCPPConfig(K=2, duration="negbin", nb_learn_shape=True), rng)
    geo = rng.geometric(1.0 / 5.0, 400) - 1.0            # mean 4, memoryless
    poi = rng.poisson(4.0, 400).astype(float)            # mean 4, CPP step
    steps = [list(geo), list(poi)]
    nseg = np.array([400.0, 400.0])
    sumn = np.array([geo.sum(), poi.sum()])
    draws = np.array([m._sample_nb_shapes(steps, nseg, sumn) for _ in range(200)])
    assert np.median(draws[:, 0]) <= 2 and np.median(draws[:, 1]) >= 24


def test_segments_round_trip():
    z = np.array([2, 2, 0, 0, 0, 1, 2, 2])
    segs = segments_from_path(z)
    assert [(t, d, k) for t, d, k, _ in segs] == [(0, 2, 2), (2, 3, 0), (5, 1, 1), (6, 2, 2)]
    assert segs[-1][3] and not segs[0][3]
    assert np.array_equal(path_from_segments(segs, z.size), z)


def test_sampler_recovers_a_piecewise_constant_profile():
    rng = np.random.default_rng(11)
    truth = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    Y = truth[None, :] + 0.01 * rng.standard_normal((5, truth.size))
    st = NodeStats.from_data(Y)
    model = HDPCPP(HDPCPPConfig(K=8), rng)
    model.init_from_path(st, np.zeros(truth.size, dtype=np.int64))
    acc = np.zeros(truth.size)
    bnd = np.zeros(truth.size)
    n = 0
    for it in range(400):
        segs = model.sweep(st)
        if it >= 200:
            acc += model.state.mu[path_from_segments(segs, truth.size)]
            for (t, _d, _k, _c) in segs[1:]:
                bnd[t] += 1
            n += 1
    assert np.max(np.abs(acc / n - truth)) < 0.02
    b = bnd / n
    assert b[4] > 0.9 and b[6] > 0.9
    assert np.all(np.delete(b, [4, 6])[1:] < 0.1)


def test_crt_mean_and_large_counts():
    rng = np.random.default_rng(0)
    c, n = 2.0, 50
    draws = np.array([crt(rng, np.array([n]), np.array([c]))[0] for _ in range(3000)])
    expected = sum(c / (c + i) for i in range(n))
    assert abs(draws.mean() - expected) < 0.1
    big = crt(rng, np.array([10 ** 9]), np.array([0.5]))
    assert 0 < big[0] < 100
