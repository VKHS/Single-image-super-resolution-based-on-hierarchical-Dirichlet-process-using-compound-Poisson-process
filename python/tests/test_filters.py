import numpy as np
import pytest

from dwt_hdpcpp.filters import (FilterSpec, daub8_start, daubechies_filter, daubechies_magnitude,
                                modulated_bank, paper_grid_amplitude, qmf, two_state_seed)


@pytest.mark.parametrize("s", [2, 3, 4])
def test_design_matrix_round_trip(s):
    spec = FilterSpec.for_scale(s)
    c = np.random.default_rng(s).standard_normal(spec.M)
    assert np.allclose(spec.amplitude_to_half(spec.half_to_amplitude(c)), c)
    h = spec.half_to_full(c)
    assert h.size == spec.length
    assert np.allclose(h, h[::-1])                      # symmetric
    assert np.allclose(spec.full_to_half(h), c)
    # continuous amplitude agrees with the samples on the grid
    assert np.allclose(spec.amplitude(c, spec.grid), spec.half_to_amplitude(c))


def test_daub8_start_is_daub8_on_the_grid():
    spec = FilterSpec.for_scale(2)
    A = spec.half_to_amplitude(daub8_start(spec))
    assert np.allclose(A, daubechies_magnitude(spec.grid, 8))
    q, full = paper_grid_amplitude(spec, daub8_start(spec))
    assert q[8] == 9 and np.isclose(full[8], np.sqrt(2.0))    # DC at position 9 (Fig. 3c)
    assert np.allclose(full[1:8], full[9:16][::-1])


@pytest.mark.parametrize("s", [2, 3, 4])
def test_start_reproduces_constants_and_alias_zeros(s):
    spec = FilterSpec.for_scale(s)
    h = spec.half_to_full(daub8_start(spec))
    assert np.isclose(h.sum(), np.sqrt(s))
    for p in range(s):                                    # every polyphase component sums to 1/sqrt(s)
        assert np.isclose(h[p::s].sum(), 1.0 / np.sqrt(s), atol=1e-7)
    for j in range(1, s // 2 + 1):
        assert abs(spec.amplitude(spec.full_to_half(h), 2 * np.pi * j / s)) < 1e-7


@pytest.mark.parametrize("s", [2, 3])
def test_start_bank_is_power_complementary(s):
    spec = FilterSpec.for_scale(s)
    c = daub8_start(spec)
    w = np.linspace(0, np.pi, 801)

    def A(x):
        x = np.abs(np.mod(x + np.pi, 2 * np.pi) - np.pi)
        return spec.amplitude(c, x)
    tot = sum(A(w - 2 * np.pi * k / s) ** 2 for k in range(s))
    assert np.max(np.abs(tot - s)) < 0.01 * s


def test_two_state_seed_matches_both_parameter_sets():
    spec = FilterSpec.for_scale(2)
    z_text = two_state_seed(spec, (9, 8), (9, 21))
    z_fig2 = two_state_seed(spec, (9, 10), (9, 17))
    assert np.array_equal(z_text, z_fig2)
    # positions 9..12 (bins 0..3) blue, 13..16 (bins 4..7) red
    assert np.array_equal(z_text, [0, 0, 0, 0, 1, 1, 1, 1])
    assert np.array_equal(two_state_seed(FilterSpec.for_scale(3))[:5], [0, 0, 0, 0, 1])


def test_modulated_bank_is_qmf_for_x2():
    spec = FilterSpec.for_scale(2)
    h = spec.half_to_full(daub8_start(spec))
    b = modulated_bank(h, 2)
    assert len(b) == 2 and np.allclose(b[1], qmf(h))
    b3 = modulated_bank(spec.half_to_full(np.ones(12)), 3)
    assert len(b3) == 3


def test_extremal_phase_daub8():
    h = daubechies_filter(8)
    assert h.size == 16 and np.isclose(h.sum(), np.sqrt(2))
    assert np.isclose(np.sum(h * h), 1.0)                 # orthonormal
    w = np.linspace(0, np.pi, 64)
    H = np.abs(np.exp(-1j * np.outer(w, np.arange(16))) @ h)
    assert np.allclose(H, daubechies_magnitude(w, 8), atol=1e-8)
