"""Score any up-scaler with the protocol of this repository: one function in, one table out.

    from dwt_hdpcpp.evaluation import compare

    def mine(x, scale):                     # x: LR image, grey values 0..255; returns the image scale times larger
        return ...

    print(compare({"mine": mine}, banks=["test_images", "synthetic"], scale=2, degradation="bicubic"))

or from the command line, for a function ``upscale`` in ``my_method.py``:

    python -m dwt_hdpcpp benchmark --method my_method.py:upscale --banks Set5 Set14 --scale 2

Protocol (docs/05, Sect. 5.1): luma, HR image cropped to a multiple of the scale, LR image = ideal low-pass or MATLAB
bicubic down-sampling rounded to 8 bits, output rounded to 8 bits, PSNR and SSIM without a border of ``scale`` pixels.
The reference methods (bicubic, Lanczos-3, DCT interpolation, HDP-CPP) are scored on the same images, so the bicubic
column tells whether a published table used the same protocol.

Image banks: ``Set5``, ``Set14``, ``B100``, ``U100`` (``python -m dwt_hdpcpp fetch``); ``test_images`` and ``synthetic``
come with the package; a folder of images; or a list of (name, HR luma).
"""

from __future__ import annotations

import csv
import importlib.util
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .baselines import upscale as baseline_upscale
from .datasets import BENCHMARKS, TEST_SET, benchmark, example_image, lr_hr
from .degradation import quantize
from .imageio_utils import load_y
from .metrics import psnr, ssim
from .model import Model

IMAGE_FILES = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".webp")
OFFLINE = ("test_images", "synthetic")


def image_files(folder) -> list[Path]:
    """The image files of a folder, sorted by name."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_FILES)


def load_bank(bank) -> tuple[str, list[tuple[str, np.ndarray]]]:
    """(name, [(image name, HR luma)]) of a bank given by name, by folder or as a list."""
    if not isinstance(bank, (str, Path)):
        return "images", list(bank)
    if bank in BENCHMARKS:
        return bank, benchmark(bank)
    if bank == "test_images":
        return bank, [(n, example_image(n)) for n in TEST_SET]
    if bank == "synthetic":
        from .synthetic import load
        return bank, load("test")
    if Path(bank).is_dir():
        return Path(bank).name, [(p.stem, load_y(p)) for p in image_files(bank)]
    raise ValueError(f"unknown image bank {bank!r}: use {', '.join(BENCHMARKS + OFFLINE)} or a folder of images")


def reference_methods(scale: int, degradation: str) -> dict[str, Callable]:
    """The methods every comparison contains."""
    model = Model.bundled(scale, degradation)
    out = {label: (lambda x, s, m=m: baseline_upscale(x, s, m))
           for label, m in (("bicubic", "bicubic"), ("Lanczos-3", "lanczos3"), ("ideal (DCT)", "ideal"))}
    out["HDP-CPP"] = lambda x, s: model.upscale(x)
    return out


@dataclass
class Comparison:
    """The scores of a comparison: ``rows`` (one per image and method), ``table()``, ``save(path)``."""

    rows: list[dict]
    scale: int
    degradation: str

    def mean(self, bank: str, method: str) -> dict:
        r = [q for q in self.rows if q["bank"] == bank and q["method"] == method]
        return {k: float(np.mean([q[k] for q in r])) for k in ("psnr", "ssim", "seconds")}

    def table(self) -> str:
        """Markdown: PSNR / SSIM per bank, the best PSNR in bold, seconds per image in the last row."""
        banks = list(dict.fromkeys(r["bank"] for r in self.rows))
        methods = list(dict.fromkeys(r["method"] for r in self.rows))
        lines = [f"| ×{self.scale}, {self.degradation} degradation | " + " | ".join(methods) + " |",
                 "|---" * (len(methods) + 1) + "|"]
        for b in banks:
            m = [self.mean(b, k) for k in methods]
            best = max(v["psnr"] for v in m)
            n = len({r["image"] for r in self.rows if r["bank"] == b})
            cells = [f"{'**' if v['psnr'] == best else ''}{v['psnr']:.2f}{'**' if v['psnr'] == best else ''} / {v['ssim']:.4f}"
                     for v in m]
            lines.append(f"| {b} ({n}) | " + " | ".join(cells) + " |")
        sec = [float(np.mean([r["seconds"] for r in self.rows if r["method"] == k])) for k in methods]
        lines.append("| seconds per image | " + " | ".join(f"{t:.3f}" for t in sec) + " |")
        return "\n".join(lines)

    def save(self, path) -> None:
        """One CSV row per image and method."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)

    __str__ = table


def compare(methods: dict[str, Callable] | None = None, banks=OFFLINE, scale: int = 2, degradation: str = "bicubic",
            reference: bool = True, verbose: bool = False) -> Comparison:
    """Score ``methods`` ({name: function(lr, scale) -> hr}) next to the reference methods."""
    todo = dict(reference_methods(scale, degradation) if reference else {}, **(methods or {}))
    rows = []
    for bank in [banks] if isinstance(banks, (str, Path)) else banks:
        name, images = load_bank(bank)
        for image, hr in images:
            x, y = lr_hr(hr, scale, degradation)
            for method, fn in todo.items():
                t0 = time.perf_counter()
                out = np.asarray(fn(x.copy(), scale), dtype=np.float64)
                dt = time.perf_counter() - t0
                if out.shape != y.shape:
                    raise ValueError(f"{method} returned an image of {out.shape}, expected {y.shape} for an input of {x.shape}")
                out = quantize(out)
                rows.append(dict(bank=name, image=image, scale=scale, degradation=degradation, method=method,
                                 psnr=float(psnr(y, out, scale)), ssim=float(ssim(y, out, scale)), seconds=dt))
            if verbose:
                print(f"  {name} {image}: " + ", ".join(f"{r['method']} {r['psnr']:.2f}" for r in rows[-len(todo):]), flush=True)
    return Comparison(rows, scale, degradation)


def load_method(spec: str) -> tuple[str, Callable]:
    """(name, function) from ``file.py:function``."""
    file, _, name = spec.rpartition(":")
    if not file or not name:
        raise ValueError(f"{spec!r}: write the method as file.py:function")
    path = Path(file)
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    found = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    if not callable(getattr(module, name, None)):
        raise ValueError(f"{path} has no function {name!r}")
    return name, getattr(module, name)
