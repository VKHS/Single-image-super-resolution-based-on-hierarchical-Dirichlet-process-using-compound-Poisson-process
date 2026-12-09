import numpy as np

from dwt_hdpcpp import dwt
from dwt_hdpcpp.datasets import example_image, lr_hr
from dwt_hdpcpp.degradation import compound_poisson_noise
from dwt_hdpcpp.denoise import denoise, gat, inverse_gat, two_state_shrink
from dwt_hdpcpp.filters import FilterSpec, daub8_start, modulated_bank
from dwt_hdpcpp.interscale import (InterscaleConfig, InterscaleModel, collect_training_data,
                                   fit_detail_targets, patches, train_interscale)
from dwt_hdpcpp.metrics import psnr


def test_least_squares_targets_reproduce_a_synthesised_residual():
    s = 3
    spec = FilterSpec.for_scale(s)
    bank = modulated_bank(spec.half_to_full(daub8_start(spec)), s)
    rng = np.random.default_rng(0)
    T0 = {k: rng.standard_normal((8, 8)) for k in dwt.detail_keys(s)}
    R = dwt.detail_synthesis(T0, bank, s, (24, 24))
    T = fit_detail_targets(R, bank, s, iters=60)
    err = np.linalg.norm(dwt.detail_synthesis(T, bank, s, R.shape) - R) / np.linalg.norm(R)
    assert err < 1e-3
    T_an = fit_detail_targets(R, bank, s, iters=0)          # analysis alone is not enough for x3
    err0 = np.linalg.norm(dwt.detail_synthesis(T_an, bank, s, R.shape) - R) / np.linalg.norm(R)
    assert err0 > 10 * err


def test_patches_are_mean_removed_and_centred():
    C = np.arange(30.0).reshape(5, 6)
    Z = patches(C, 3)
    assert Z.shape == (30, 9) and np.allclose(Z.mean(axis=1), 0)
    assert np.isclose(Z[7, 4], 0.0)          # centre of a linear ramp equals its mean


def test_interscale_training_and_storage(small_gallery):
    pairs = small_gallery(2, "ideal", n=4)
    spec = FilterSpec.for_scale(2)
    h = spec.half_to_full(daub8_start(spec))
    bank = modulated_bank(h, 2)
    cfg = InterscaleConfig(K=6, n_per_relation=3000, sweeps=12, burn_in=6, keep=2)
    rng = np.random.default_rng(5)
    data = collect_training_data(pairs, h, bank, 2, cfg, rng)
    assert [d[0] for d in data] == [0, 1]
    model = train_interscale(data, 2, cfg, rng)
    X = pairs[0][0]
    det = model.predict(X)
    assert set(det) == set(dwt.detail_keys(2)) and det[(1, 1)].shape == X.shape
    clone = InterscaleModel.from_arrays(model.to_arrays())
    assert np.allclose(clone.predict(X)[(1, 0)], det[(1, 0)])
    assert len(model.trace["n_states"]) == 12


def test_gat_stabilises_and_inverts():
    rng = np.random.default_rng(1)
    for lam in (10.0, 40.0, 150.0):
        y = rng.poisson(lam, 200000).astype(float)
        D = gat(y, 1.0)
        assert abs(D.var() - 1.0) < 0.06
        assert abs(inverse_gat(np.full(1, D.mean()), 1.0)[0] / lam - 1.0) < 0.02


def test_two_state_shrinkage_and_denoising():
    rng = np.random.default_rng(2)
    w = np.where(rng.random(40000) < 0.1, rng.normal(0, 5, 40000), rng.normal(0, 0.2, 40000))
    c = w + rng.standard_normal(w.size)
    assert np.mean((two_state_shrink(c, 1.0) - w) ** 2) < 0.5 * np.mean((c - w) ** 2)
    X, _ = lr_hr(example_image("camera"), 2, "ideal")
    Xn = compound_poisson_noise(X, 1.0, rng=rng)
    spec = FilterSpec.for_scale(2)
    bank = modulated_bank(spec.half_to_full(daub8_start(spec)), 2)
    Xd = denoise(Xn, bank, 2, 1.0)
    assert psnr(X, Xd) > psnr(X, Xn) + 2.0
