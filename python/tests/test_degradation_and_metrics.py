import numpy as np
import pytest

from dwt_hdpcpp.degradation import (bicubic_degrade, compound_poisson_noise, cpp_dispersion, ideal_degrade,
                                    ideal_upsample, modcrop, quantize, rgb_to_y, rgb_to_ycbcr, ycbcr_to_rgb)
from dwt_hdpcpp.metrics import psnr, ssim
from dwt_hdpcpp.resize import imresize, resize_matrix


@pytest.mark.parametrize("s", [2, 3])
def test_ideal_degradation_is_exact_on_its_band(s):
    rng = np.random.default_rng(s)
    X = rng.uniform(0, 255, (12, 15))
    Y = ideal_upsample(X, s)
    assert Y.shape == (12 * s, 15 * s)
    assert np.allclose(ideal_degrade(Y, s), X)            # degrade(upsample(X)) = X
    assert np.allclose(ideal_degrade(np.full((6 * s, 6 * s), 50.0), s), 50.0)


def test_bicubic_matches_matlab_conventions():
    W = resize_matrix(8, 4, 0.5, "bicubic", True)
    assert np.allclose(W.sum(axis=1), 1.0)
    assert np.allclose(W, W[::-1, ::-1])                  # symmetric layout
    X = np.full((12, 9), 33.0)
    assert np.allclose(imresize(X, 2.0), 33.0)
    assert bicubic_degrade(np.zeros((12, 18)), 3).shape == (4, 6)


def test_quantize_rounds_half_away_from_zero():
    assert np.array_equal(quantize(np.array([0.5, 1.5, 2.5, -1.0, 300.0])), [1.0, 2.0, 3.0, 0.0, 255.0])


def test_compound_poisson_moments():
    rng = np.random.default_rng(5)
    x = np.full(200000, 100.0)
    y = compound_poisson_noise(x, alpha=2.0, sigma_d=1.0, sigma_r=3.0, rng=rng)
    assert abs(y.mean() - 100.0) < 0.2
    var = 100.0 * cpp_dispersion(2.0, 1.0) + 9.0
    assert abs(y.var() / var - 1.0) < 0.03


def test_colour_conversions():
    rgb = np.random.default_rng(0).uniform(0, 255, (4, 5, 3))
    assert np.allclose(ycbcr_to_rgb(rgb_to_ycbcr(rgb)), rgb)
    assert np.isclose(rgb_to_y(np.array([255.0, 255.0, 255.0])), 235.0)
    assert modcrop(np.zeros((13, 17)), 3).shape == (12, 15)


def test_metrics():
    a = np.random.default_rng(0).uniform(0, 255, (40, 40))
    assert psnr(a, a) == float("inf")
    assert np.isclose(ssim(a, a), 1.0)
    b = a + 1.0
    assert np.isclose(psnr(a, b), 10 * np.log10(255 ** 2))
    n = np.random.default_rng(1).normal(0, 1, a.shape)
    assert ssim(a, a + 40 * n) < ssim(a, a + 10 * n) < 1.0
