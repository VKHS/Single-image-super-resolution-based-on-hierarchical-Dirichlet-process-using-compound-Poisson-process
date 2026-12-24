"""The synthetic image set of the repository: ``data/synthetic`` (docs/12, Sect. 12.3).

    data/synthetic/train/syn_<family>_<01-07>.png  28 images 180 x 180: a training gallery with a known law
    data/synthetic/test/syn_<family>_<11-14>.png   9 families x 4 images 288 x 288
    data/synthetic/charts/syn_<chart>.png          4 deterministic charts 288 x 288
    data/synthetic/manifest.csv                    one row per file: tag, law, parameters, seed, moments, SHA-256

Every file is reproduced bit for bit by ``build`` from the family, the parameters and the seed in the manifest.
Unbounded fields (shot noise, cluster, Gaussian) have a smaller standard deviation, so that no pixel is clipped.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..datasets import make_pair
from ..degradation import quantize
from ..imageio_utils import load_gray
from ..paths import SYNTHETIC_IMAGES as ROOT
from .fields import CHARTS, Field, mean_covariogram, twin
from .tags import SYNTHETIC, read_csv, write_csv, write_png

SEED = 20261223
GENERATOR = "dwt_hdpcpp.synthetic.fields"
LICENSE = "MIT (this repository)"

_RADII = {"rmin": 2.0, "rmax": 40.0}
_SD_SOFT = 20.0


def families() -> dict:
    """The nine stochastic families of the test set with their parameters."""
    half = float(np.log(2.0) / mean_covariogram(np.zeros(1), **_RADII)[0])       # discs cover half the plane
    lines, leaves = Field("lines", {"tau": 0.1}), Field("leaves", dict(_RADII))
    soft = lambda f: Field(f.family, f.params, f.mean, _SD_SOFT)
    return {
        "lines": lines,
        "grid": Field("grid", {"lam": 1.0 / 16.0}),
        "leaves": leaves,
        "boolean": Field("boolean", dict(_RADII, theta=half)),
        "shot": Field("shot", {"s": 1.6, "theta": 0.15}, sd=18.0),
        "cluster": Field("cluster", {"s": 1.6, "kappa": 1.0 / 150.0, "mu": 6.0, "spread": 6.0}, sd=12.0),
        "gauss-lines": soft(twin(lines)),
        "gauss-leaves": soft(twin(leaves)),
        "power": Field("power", {"beta": 3.0, "w0": 0.15}, sd=_SD_SOFT),
    }


TRAIN_FAMILIES = ("lines", "leaves", "boolean", "grid")
N_TRAIN, N_TEST, SIZE_TRAIN, SIZE_TEST = 7, 4, 180, 288


def _rng(split: str, family: str, i: int) -> np.random.Generator:
    fam = list(families()).index(family)
    return np.random.default_rng([SEED, {"train": 0, "test": 1}[split], fam, i])


def entries() -> list[dict]:
    """What the set contains: split, family, index, size."""
    out = [dict(split="train", family=f, index=i, size=SIZE_TRAIN) for f in TRAIN_FAMILIES for i in range(1, N_TRAIN + 1)]
    out += [dict(split="test", family=f, index=10 + i, size=SIZE_TEST) for f in families() for i in range(1, N_TEST + 1)]
    out += [dict(split="charts", family=c, index=0, size=SIZE_TEST) for c in CHARTS]
    return out


def file_name(e: dict) -> str:
    return f"{e['split']}/syn_{e['family']}" + (f"_{e['index']:02d}" if e["index"] else "") + ".png"


def generate(e: dict) -> np.ndarray:
    """The image of one entry before rounding to 8 bits."""
    if e["split"] == "charts":
        return CHARTS[e["family"]](e["size"])
    return families()[e["family"]].sample((e["size"], e["size"]), _rng(e["split"], e["family"], e["index"]))


def build(root: Path = ROOT) -> list[dict]:
    """Write every image and the manifest."""
    rows = []
    for e in entries():
        raw = generate(e)
        img = quantize(raw)
        name = file_name(e)
        chart = e["split"] == "charts"
        f = None if chart else families()[e["family"]]
        params = {} if chart else f.params
        law = "deterministic chart" if chart else f.law
        seed = "" if chart else json.dumps([SEED, {"train": 0, "test": 1}[e["split"]],
                                            list(families()).index(e["family"]), e["index"]])
        write_png(root / name, img, family=e["family"], law=law, params=params, seed=seed, generator=GENERATOR,
                  repository="VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-"
                             "compound-Poisson-process")
        rows.append({"file": name, "split": e["split"], "family": e["family"], "law": law,
                     "params": json.dumps(params, sort_keys=True), "seed": seed, "height": e["size"], "width": e["size"],
                     "mean_law": "" if chart else f.mean, "sd_law": "" if chart else f.sd,
                     "mean": float(img.mean()), "sd": float(img.std()),
                     "clipped_pixels": int(np.sum((raw < -0.5) | (raw >= 255.5))),
                     "sha256_pixels": hashlib.sha256(img.astype(np.uint8).tobytes()).hexdigest(),
                     "generator": GENERATOR, "license": LICENSE})
    write_csv(root / "manifest.csv", rows, SYNTHETIC)
    return rows


# ------------------------------------------------------------------------ reading
def manifest(split: str | None = None, root: Path = ROOT) -> list[dict]:
    rows = read_csv(root / "manifest.csv")
    return [r for r in rows if split is None or r["split"] == split]


def load(split: str = "test", family: str | None = None, root: Path = ROOT) -> list[tuple[str, np.ndarray]]:
    """[(name, image)] of a split; every name starts with ``syn_``."""
    return [(Path(r["file"]).stem, load_gray(root / r["file"])) for r in manifest(split, root)
            if family is None or r["family"] == family]


def gallery(scale: int, degradation: str = "ideal", root: Path = ROOT) -> list[tuple[np.ndarray, np.ndarray]]:
    """LR-HR training pairs of the synthetic gallery: a drop-in for ``datasets.gallery`` that needs no download.

    The order interleaves the families, so that every prefix of the sequential learning sees all of them.
    """
    rows = sorted(manifest("train", root), key=lambda r: (int(r["file"][-6:-4]), TRAIN_FAMILIES.index(r["family"])))
    return [make_pair(load_gray(root / r["file"]), scale, degradation) for r in rows]


__all__ = ["ROOT", "build", "entries", "families", "file_name", "gallery", "generate", "load", "manifest"]
