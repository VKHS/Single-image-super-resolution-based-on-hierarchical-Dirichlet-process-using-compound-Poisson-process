"""Image banks: the training gallery (T91) and the four benchmark image banks of Tables 1-2.

* Training gallery - "a very small image-bank of less than thirty high-resolution
  and low-resolution images" (abstract): ``J = 28`` images of the T91 set
  (Yang et al. 2010), chosen at evenly spaced positions of its natural order.
  Each HR image is the BT.601 luma (rounded), cropped to a multiple of s^2;
  its LR partner is the degraded image rounded to 8 bits.
* Benchmarks - Set5, Set14, BSD100 (B100) and Urban100 (U100) HR images.  They are
  not redistributed in this repository; ``python/scripts/fetch_data.py`` copies
  them (and T91) from public GitHub mirrors into ``data/external/``.
* ``data/test_images`` - redistributable images (CC0 / public domain) used by
  the walkthrough, the figures and the tests.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .degradation import degrade, modcrop, quantize, rgb_to_y
from .imageio_utils import load_gray, load_y

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data"
EXTERNAL = DATA / "external"
TEST_IMAGES = DATA / "test_images"
BENCHMARKS = ("Set5", "Set14", "B100", "U100")
BENCH_DIRS = {"Set5": "Set5", "Set14": "Set14", "B100": "BSD100", "U100": "Urban100"}


def natural_key(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def t91_files(root: Path | None = None) -> list[Path]:
    root = EXTERNAL / "T91" if root is None else Path(root)
    files = sorted((p for p in root.glob("*") if p.suffix.lower() in (".bmp", ".png")),
                   key=lambda p: (re.sub(r"\d+", "", p.stem), natural_key(p.stem)))
    if not files:
        raise FileNotFoundError(f"no T91 images in {root}; run python/scripts/fetch_data.py")
    return files


def gallery_files(J: int = 28, root: Path | None = None) -> list[Path]:
    files = t91_files(root)
    idx = np.unique(np.round(np.linspace(0, len(files) - 1, J)).astype(int))
    return [files[i] for i in idx]


def make_pair(Y: np.ndarray, scale: int, degradation: str) -> tuple[np.ndarray, np.ndarray]:
    Y = modcrop(Y, scale * scale)
    return degrade(Y, scale, degradation), Y


def gallery(scale: int, degradation: str = "ideal", J: int = 28, root: Path | None = None,
            files: list | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """LR-HR pairs of the training image-bank."""
    files = gallery_files(J, root) if files is None else files
    return [make_pair(load_y(f), scale, degradation) for f in files]


def benchmark_files(name: str, root: Path | None = None) -> list[Path]:
    root = EXTERNAL / "benchmarks" if root is None else Path(root)
    d = root / BENCH_DIRS.get(name, name)
    files = sorted(d.glob("*.png"), key=lambda p: natural_key(p.name))
    if not files:
        raise FileNotFoundError(f"benchmark {name} not found in {d}; run python/scripts/fetch_data.py")
    return files


def benchmark(name: str, root: Path | None = None) -> list[tuple[str, np.ndarray]]:
    """[(image name, HR luma)] of a benchmark image bank."""
    return [(f.stem, load_y(f)) for f in benchmark_files(name, root)]


def example_image(name: str) -> np.ndarray:
    """A grey test image of ``data/test_images`` (already 8-bit luma)."""
    return load_gray(TEST_IMAGES / f"{name}.png")


TEST_SET = ["camera", "astronaut", "chelsea", "coffee", "text", "horse", "brick", "rocket",
            "grass", "gravel", "coins", "ihc", "retina", "hubble", "zoneplate", "siemens"]


def lr_hr(Y: np.ndarray, scale: int, degradation: str = "ideal") -> tuple[np.ndarray, np.ndarray]:
    """Benchmark protocol: crop HR to a multiple of s, degrade, round."""
    Y = modcrop(np.asarray(Y, dtype=np.float64), scale)
    return degrade(Y, scale, degradation), Y


__all__ = ["gallery", "gallery_files", "benchmark", "benchmark_files", "example_image", "lr_hr",
           "make_pair", "BENCHMARKS", "TEST_SET", "quantize", "rgb_to_y"]
