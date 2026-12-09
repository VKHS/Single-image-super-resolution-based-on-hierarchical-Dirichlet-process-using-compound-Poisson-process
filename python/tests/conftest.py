import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdpcpp.datasets import example_image, make_pair  # noqa: E402


@pytest.fixture(scope="session")
def small_gallery():
    """Six LR-HR pairs (x2, ideal) cut from the redistributable test images."""
    def build(scale=2, degradation="ideal", n=6, size=96):
        pairs = []
        names = ["camera", "astronaut", "coffee", "rocket", "text", "coins", "horse", "chelsea"][:n]
        for nm in names:
            img = example_image(nm)
            r0, c0 = (img.shape[0] - size) // 2, (img.shape[1] - size) // 2
            pairs.append(make_pair(img[r0:r0 + size, c0:c0 + size], scale, degradation))
        return pairs
    return build


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
