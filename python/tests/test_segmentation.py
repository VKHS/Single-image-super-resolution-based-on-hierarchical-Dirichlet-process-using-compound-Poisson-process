"""``segment``: change points of any signal, and the engines against each other."""

import csv

import numpy as np
import pytest

from dwt_hdpcpp import native, segment
from dwt_hdpcpp.paths import REPO_ROOT
from dwt_hdpcpp.segmentation import Segmentation, noise_level


def signal(noise=0.25, seed=5):
    truth = np.repeat([0.0, 2.0, 1.0, 2.0], [22, 16, 20, 14])
    return truth, truth + noise * np.random.default_rng(seed).standard_normal(truth.size)


def test_known_changes_are_found():
    truth, y = signal()
    s = segment(y, sweeps=1500, burn=500, seed=1)
    true = np.flatnonzero(np.diff(truth)) + 1
    found = s.changes()
    assert len(found) == 3 and all(abs(t - u) <= 1 and p > 0.9 for (t, p), u in zip(found, true))
    assert np.sqrt(np.mean((s.mean - truth) ** 2)) < 0.15 and s.probability[0] == 0 and s.sd.shape == truth.shape
    assert s.levels.min() == 3 and s.levels.mean() < s.segments.mean()                    # a level that comes back can be one level


def test_scale_and_shift_do_not_matter():
    _, y = signal()
    a, b = segment(y, sweeps=600, burn=200, seed=2), segment(1000 * y + 5000, sweeps=600, burn=200, seed=2)
    assert np.allclose(a.probability, b.probability, atol=1e-12) and np.allclose(1000 * a.mean + 5000, b.mean, rtol=1e-9)


def test_python_and_c_agree():
    if not native.available():
        pytest.skip("needs a C compiler")
    _, y = signal()
    y = y[10:50]
    a = segment(y, sweeps=900, burn=200, seed=3, engine="python")
    b = segment(y, sweeps=20000, burn=1000, seed=4, engine="native")
    assert np.abs(a.probability - b.probability).max() < 0.12 and np.abs(a.mean - b.mean).max() < 0.1


def test_flow_of_the_nile_drops_in_1899():
    with open(REPO_ROOT / "examples" / "data" / "nile.csv", encoding="utf-8") as f:
        y = np.array([float(r["volume"]) for r in csv.DictReader(f)])
    assert y.size == 100
    found = segment(y, sweeps=1500, burn=500).changes()
    assert (28, True) in [(t, p > 0.9) for t, p in found]                                 # 1871 + 28 = 1899


def test_changes_joins_neighbouring_positions():
    p = np.zeros(20)
    p[[5, 6, 12]] = 0.4, 0.45, 0.3
    s = Segmentation(p, p, p, np.array([2]), np.array([2]))
    assert [(t, round(q, 2)) for t, q in s.changes()] == [(6, 0.85)]
    assert [t for t, _ in s.changes(0.2)] == [6, 12]


def test_wrong_input_is_refused():
    for bad in ([1.0], [1.0, np.nan, 2.0], np.zeros((2, 2, 2))):
        with pytest.raises(ValueError):
            segment(bad)
    for kw in ({"steps": "none"}, {"burn": 10, "sweeps": 10}, {"length": 1.0}, {"engine": "gpu"}):
        with pytest.raises(ValueError):
            segment(np.arange(10.0), **kw)
    assert noise_level(np.zeros((1, 9))) == 0.0


def test_a_constant_signal_has_no_change():
    assert segment(np.full(30, 7.0), sweeps=300, burn=100).changes() == []
