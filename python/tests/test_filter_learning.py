import numpy as np

from dwt_hdpcpp.dwt import wzp
from dwt_hdpcpp.filter_learning import FilterLearningConfig, learn_filter, lm_fit, pooled_lm, wzp_and_jacobian
from dwt_hdpcpp.filters import FilterSpec, daub8_start
from dwt_hdpcpp.metrics import psnr


def test_jacobian_matches_finite_differences():
    spec = FilterSpec.for_scale(2)
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 255, (8, 10))
    c = daub8_start(spec)
    Yh, J = wzp_and_jacobian(X, spec, c)
    assert np.allclose(Yh, wzp(X, spec.half_to_full(c), 2))
    for m in (0, 3, 7):
        e = np.zeros(spec.M)
        e[m] = 1e-6
        fd = (wzp(X, spec.half_to_full(c + e), 2) - wzp(X, spec.half_to_full(c - e), 2)) / 2e-6
        assert np.allclose(J[:, m], fd.ravel(), atol=1e-4)


def test_lm_recovers_a_known_filter():
    spec = FilterSpec.for_scale(2)
    rng = np.random.default_rng(1)
    a_true = spec.normalised(daub8_start(spec))
    a_true[spec.free] += np.array([0.02, 0.05, 0.25, 0.15, -0.05, 0.01, 0.0])
    c_true = spec.from_normalised(a_true)
    X = rng.uniform(0, 255, (24, 24))
    Y = wzp(X, spec.half_to_full(c_true), 2)
    c, sse, cov = lm_fit(X, Y, spec, daub8_start(spec), n_iter=10)
    assert np.allclose(spec.normalised(c), a_true, atol=1e-6)
    assert cov.shape == (spec.free.size, spec.free.size)


def test_learn_filter_improves_on_the_start(small_gallery):
    pairs = small_gallery(2, "ideal")
    spec = FilterSpec.for_scale(2)
    res = learn_filter(pairs, spec, FilterLearningConfig(sweeps_per_pair=60), np.random.default_rng(2))
    h0, h1 = spec.half_to_full(res.c_start), spec.half_to_full(res.c)
    p0 = np.mean([psnr(Y, wzp(X, h0, 2)) for X, Y in pairs])
    p1 = np.mean([psnr(Y, wzp(X, h1, 2)) for X, Y in pairs])
    assert p1 > p0 + 0.1
    # DC and symmetry are preserved; the tied posterior is almost as good as pooled least squares
    assert np.isclose(h1.sum(), np.sqrt(2)) and np.allclose(h1, h1[::-1])
    h_ls = spec.half_to_full(pooled_lm(pairs, spec, res.c_start))
    p_ls = np.mean([psnr(Y, wzp(X, h_ls, 2)) for X, Y in pairs])
    assert p1 > p_ls - 0.15
    assert res.boundary_prob.shape == (spec.free.size,) and res.coassign.shape == (7, 7)


def test_x3_filter_learning(small_gallery):
    pairs = small_gallery(3, "bicubic", n=4, size=108)
    spec = FilterSpec.for_scale(3)
    res = learn_filter(pairs, spec, FilterLearningConfig(sweeps_per_pair=30), np.random.default_rng(3))
    A = spec.half_to_amplitude(res.c)
    assert np.isclose(A[0], np.sqrt(3)) and abs(A[8]) < 1e-12        # DC and alias zero held
