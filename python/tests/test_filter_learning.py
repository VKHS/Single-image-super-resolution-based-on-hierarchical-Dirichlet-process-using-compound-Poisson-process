import numpy as np

from dwt_hdpcpp.dwt import wzp
from dwt_hdpcpp.filter_learning import FilterLearningConfig, learn_filter, lm_fit, polish, pooled_lm, wzp_and_jacobian
from dwt_hdpcpp.filters import FilterSpec, daub8_start
from dwt_hdpcpp.metrics import psnr
from dwt_hdpcpp.theory.risk import least_squares_filter, pair_statistics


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


def test_the_fit_does_not_hang_on_the_last_digit(small_gallery):
    """The best coefficients of a pair to 12 digits: from the images, from their statistics, and from another start.

    A test "is the error smaller?" alone leaves 1e-8 to 1e-6, and another processor finds other digits
    (docs/04, Sect. 4.4)."""
    for scale, deg in ((2, "ideal"), (2, "bicubic"), (3, "ideal")):
        spec = FilterSpec.for_scale(scale)
        c0 = daub8_start(spec)
        a1 = spec.normalised(c0)
        a1[spec.free] += 0.01 * np.cos(np.arange(spec.free.size))
        for X, Y in small_gallery(scale, deg, n=2, size=96):
            fits = [spec.normalised(lm_fit(X, Y, spec, c, 10)[0]) for c in (c0, spec.from_normalised(a1))]
            fits.append(least_squares_filter(pair_statistics(X, Y, spec), spec)[0])
            assert np.abs(fits[1] - fits[0]).max() < 1e-12 and np.abs(fits[2] - fits[0]).max() < 1e-12


def test_polish_leaves_what_has_not_converged():
    a = np.array([1.0, 2.0])
    H = np.diag([4.0, 2.0])
    solution = a + 1e-6
    assert np.abs(polish(a, lambda q: (H, H @ (solution - q))) - solution).max() < 1e-15        # small steps are taken
    assert np.array_equal(polish(a, lambda q: (H, H @ (a + 0.1 - q))), a)                       # a large one is not
    assert np.array_equal(polish(a, lambda q: (np.diag([4.0, 0.0]), np.array([1e-7, 0.0]))), a)    # nor without curvature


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
