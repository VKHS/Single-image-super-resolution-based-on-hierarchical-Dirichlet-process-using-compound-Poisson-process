"""Smoke tests of the Poisson family (docs/10): one test per scenario S1-S11, and the two studies.

Every scenario test runs the scenario of ``dwt_hdpcpp.poisson.scenarios`` at a
quarter of its full sample sizes and requires every closed-form check to hold.
"""

import numpy as np
import pytest

from dwt_hdpcpp.datasets import example_image, lr_hr
from dwt_hdpcpp.denoise import denoise, denoise_vst
from dwt_hdpcpp.model import Model
from dwt_hdpcpp.poisson import compound as cp
from dwt_hdpcpp.poisson import imaging, renewal, scenarios, studies

SCALE = 0.25


def _run(fn):
    res = fn(SCALE)
    bad = [f"{c.quantity}: theory {c.theory:.6g}, measured {c.measured:.6g} (error {c.error:.3g} > {c.tol:.3g})"
           for c in res.checks if not c.ok]
    assert not bad, "\n".join(bad)
    assert len(res.checks) >= 4
    return res


def test_s01_homogeneous_poisson_process():
    _run(scenarios.s1_homogeneous)


def test_s02_inhomogeneous_poisson_process():
    _run(scenarios.s2_inhomogeneous)


def test_s03_spatial_poisson_process_and_photon_imaging():
    _run(scenarios.s3_spatial)


def test_s04_superposition_thinning_marking():
    _run(scenarios.s4_operations)


def test_s05_compound_poisson_mark_families():
    res = _run(scenarios.s5_compound)
    assert {c.quantity.split(":")[0] for c in res.checks} >= set(scenarios.MARKS)


def test_s06_mixed_poisson_and_cox_processes():
    _run(scenarios.s6_mixed_cox)


def test_s07_shot_noise():
    _run(scenarios.s7_shot_noise)


def test_s08_levy_gamma_process_and_dirichlet_process():
    _run(scenarios.s8_levy)


def test_s09_hawkes_process():
    _run(scenarios.s9_hawkes)


def test_s10_renewal_steps():
    _run(scenarios.s10_renewal)


def test_s11_imaging_noise_models():
    _run(scenarios.s11_imaging_noise)


# ------------------------------------------------------------------- exact identities
def test_panjer_fft_and_closed_forms_agree():
    lam = 2.5
    for mark, exact in ((cp.logarithmic(0.45), cp.negbin_from_logarithmic(2.5, 0.45).pmf),
                        (cp.geometric(0.3), lambda k: cp.polya_aeppli_pmf(k, 2.5, 0.3))):
        f = mark.pmf(200)
        g = cp.panjer(lam, f, 200)
        k = np.arange(201)
        assert np.allclose(g, exact(k), atol=1e-13)
        assert np.allclose(cp.fft_law(lam, f, 2048)[:201], g, atol=1e-13)
    assert np.isclose(cp.dispersion(cp.gaussian(2.0, 1.0)), 2.0 + 1.0 / 2.0)


def test_denoise_vst_with_the_gat_is_the_method_denoiser():
    m = Model.start(2)
    X = lr_hr(example_image("coins")[:96, :96], 2, "ideal")[0]
    Xn = imaging.noise_models()[0].sample(X, np.random.default_rng(0))
    g = imaging.GAT(1.3, 2.0)
    assert np.array_equal(denoise(Xn, m.bank, 2, 1.3, 2.0), denoise_vst(Xn, m.bank, 2, g.forward, g.inverse))


def test_negative_binomial_vst_and_unbiased_inverse():
    vst = imaging.NegBinVST(20.0)
    x = np.array([3.0, 30.0, 200.0])
    assert np.allclose(vst.inverse(vst.expected(x)), x, rtol=2e-3)
    rng = np.random.default_rng(1)
    for m in (10.0, 100.0):
        y = imaging.noise_models()[3].sample(np.full(200000, m), rng)
        assert abs(np.var(imaging.NegBinVST(50.0).forward(y)) - 1.0) < 0.03


# --------------------------------------------------------------------------- studies
def test_duration_study_smoke():
    """Synthetic segmentation: every step law runs, the scores are valid, r stays on its grid."""
    rng = np.random.default_rng(2)
    Y, z, bnd = studies.hsmm_data("poisson", 60, rng)
    assert Y.shape == (2, 60) and bnd.size == 59
    for key, _lab, opts in studies.DURATIONS:
        fit = studies.fit_segmentation(Y, opts, 120, 60, np.random.default_rng(3))
        b = fit["boundary"]
        assert b.shape == (59,) and np.all((b >= 0) & (b <= 1))
        sc = studies.segmentation_scores(b, bnd, int(bnd.sum()) + 1, fit["n_segments"])
        assert 0 <= sc["brier"] < 0.25 and 0 <= sc["f1"] <= 1
        if key == "negbin_learned":            # mean shape of the occupied clusters, inside the grid
            assert fit["r"].min() >= 1.0 and fit["r"].max() <= 64.0
    p = renewal.step_pmf("negbin", 3.0, 200, 1.0)
    assert np.allclose(p, renewal.step_pmf("geometric", 3.0, 200))


@pytest.mark.parametrize("nm", imaging.noise_models(), ids=lambda m: m.key)
def test_noise_study_smoke(nm):
    """Every noise model through the up-scaling: the matched denoiser beats no denoising."""
    model = Model.load(__import__("pathlib").Path(__file__).resolve().parents[2] / "models" / "hdpcpp_ideal_x2.npz")
    X, Y = lr_hr(example_image("camera")[96:288, 96:288], 2, "ideal")
    rows = {r["method"]: r for r in studies.noise_study_image(model, X, Y, nm, np.random.default_rng(4))}
    assert len(rows) == (5 if nm.key == "correlated_shot" else 4) and all(np.isfinite(r["psnr"]) for r in rows.values())
    gain = rows["HDP-CPP + matched denoising"]["psnr"] - rows["HDP-CPP, no denoising"]["psnr"]
    if nm.key == "correlated_shot":
        # weaker noise (a sum(h^2) = 0.67); the covariance of the noise has to enter the sub-band power
        white = rows["HDP-CPP + matched variance, white-noise sub-band power"]["psnr"]
        assert gain > 0.1 and rows["HDP-CPP + matched denoising"]["psnr"] > white + 0.1
    else:
        assert gain > 0.5
