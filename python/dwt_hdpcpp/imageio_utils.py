"""Image input/output and colour handling.

Images are processed as 8-bit luma on the 0..255 scale (BT.601, the benchmark
convention of MATLAB ``rgb2ycbcr``).  Colour output: the luma is up-scaled by
the method, the chroma by bicubic interpolation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .degradation import quantize, rgb_to_y, rgb_to_ycbcr, ycbcr_to_rgb
from .resize import imresize


def open_image(path) -> Image.Image:
    """An image file, turned upright if a camera stored its orientation as a flag."""
    return ImageOps.exif_transpose(Image.open(path))


def is_gray(path) -> bool:
    """True for single-channel files and for colour files whose channels are equal."""
    im = open_image(path)
    if im.mode in ("L", "I", "I;16", "F", "1", "LA"):
        return True
    a = np.asarray(im.convert("RGB"))
    return bool((a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all())


def load_rgb(path) -> np.ndarray:
    im = open_image(path)
    if im.mode in ("L", "I", "I;16", "F", "1"):
        g = np.asarray(im.convert("L"), dtype=np.float64)
        return np.stack([g, g, g], axis=-1)
    return np.asarray(im.convert("RGB"), dtype=np.float64)


def load_y(path) -> np.ndarray:
    """Luma of an image file on the benchmark convention.

    Colour images: BT.601 luma of MATLAB ``rgb2ycbcr``, rounded to 8 bits.  Single-channel images
    are scored on their raw intensity, as the evaluation code of the super-resolution literature does.
    """
    im = open_image(path)
    if im.mode in ("L", "I", "I;16", "F", "1"):
        return np.asarray(im.convert("L"), dtype=np.float64)
    return quantize(rgb_to_y(load_rgb(path)))


def load_gray(path) -> np.ndarray:
    """Grey values of an image file without colour conversion (8-bit grey images)."""
    return np.asarray(Image.open(path).convert("L"), dtype=np.float64)


def save_gray(path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(quantize(img).astype(np.uint8)).save(path)


def save_rgb(path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(quantize(img).astype(np.uint8)).save(path)


def upscale_color(model, rgb: np.ndarray, **kw) -> np.ndarray:
    """Up-scale an RGB image: luma with the model, chroma with bicubic interpolation."""
    s = model.scale
    ycc = rgb_to_ycbcr(rgb)
    y = model.upscale(ycc[..., 0], **kw)
    cb = imresize(ycc[..., 1], s, "bicubic")
    cr = imresize(ycc[..., 2], s, "bicubic")
    return ycbcr_to_rgb(np.stack([y, cb[: y.shape[0], : y.shape[1]], cr[: y.shape[0], : y.shape[1]]], axis=-1))
