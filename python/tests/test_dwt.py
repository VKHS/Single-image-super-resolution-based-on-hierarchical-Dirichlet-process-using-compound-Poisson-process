import numpy as np
import pytest

from dwt_hdpcpp import dwt
from dwt_hdpcpp.filters import FilterSpec, daub8_start, daubechies_filter, haar, modulated_bank, qmf


def test_haar_perfect_reconstruction():
    h = haar()
    bank = [h, qmf(h)]
    X = np.random.default_rng(0).standard_normal((16, 24))
    b = dwt.dwt2(X, bank, 2)
    assert np.allclose(dwt.idwt2(b, bank, 2, X.shape), X)


def test_orthonormal_daub8_periodic_perfect_reconstruction():
    h = daubechies_filter(8)
    bank = [h, qmf(h)]
    X = np.random.default_rng(1).standard_normal((32, 32))
    b = dwt.dwt2(X, bank, 2, mode="periodic")
    assert np.allclose(dwt.idwt2(b, bank, 2, X.shape, mode="periodic"), X, atol=1e-10)


@pytest.mark.parametrize("s", [2, 3])
def test_synthesis_is_the_adjoint_of_analysis(s):
    spec = FilterSpec.for_scale(s)
    bank = modulated_bank(spec.half_to_full(daub8_start(spec)), s)
    rng = np.random.default_rng(s)
    X = rng.standard_normal((6 * s, 5 * s))
    a = dwt.dwt2(X, bank, s)
    Yb = {k: rng.standard_normal(v.shape) for k, v in a.items()}
    lhs = sum(np.vdot(a[k], Yb[k]) for k in a)
    rhs = np.vdot(X, dwt.idwt2(Yb, bank, s, X.shape))
    assert np.isclose(lhs, rhs)


@pytest.mark.parametrize("s", [2, 3, 4])
def test_wzp_reproduces_a_flat_image(s):
    spec = FilterSpec.for_scale(s)
    h = spec.half_to_full(daub8_start(spec))
    X = np.full((10, 12), 77.0)
    assert np.allclose(dwt.wzp(X, h, s), 77.0)


def test_wavedec_shapes_and_mosaic():
    spec = FilterSpec.for_scale(2)
    bank = modulated_bank(spec.half_to_full(daub8_start(spec)), 2)
    X = np.random.default_rng(3).standard_normal((32, 48))
    c = dwt.wavedec2(X, bank, 2, levels=2)
    assert c["LL"].shape == (8, 12) and c[1][(1, 0)].shape == (16, 24) and c[2][(1, 1)].shape == (8, 12)
    assert dwt.subband_mosaic(c).shape == X.shape
    assert dwt.waverec2(c, bank, 2).shape == X.shape
    u = dwt.undecimated(X, bank)
    assert set(u) == {(0, 1), (1, 0), (1, 1)} and u[(1, 0)].shape == X.shape


def test_band_names():
    assert dwt.band_name((1, 0), 2) == "LH" and dwt.band_name((0, 1), 2) == "HL"
    assert len(dwt.detail_keys(3)) == 8
