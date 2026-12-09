"""Reference interpolators measured next to the method.

* ``nearest``, ``bilinear``, ``bicubic``, ``lanczos3`` - MATLAB ``imresize``;
* ``ideal`` - band-limited (DCT zero-padding) interpolation, the exact inverse of
  the ideal-LPF degradation on its pass band;
* ``start`` - wavelet zero padding with the Daub-8 start (symmetrised, no learning);
* ``daub8`` - wavelet zero padding with the original extremal-phase Daub-8
  (periodic extension; x2 only).
"""

from __future__ import annotations

import numpy as np

from .degradation import ideal_upsample
from .dwt import wzp
from .filters import FilterSpec, daub8_start, daubechies_filter
from .resize import imresize


def upscale(X: np.ndarray, scale: int, method: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if method in ("nearest", "bilinear", "bicubic", "lanczos3"):
        return imresize(X, scale, method)
    if method == "ideal":
        return ideal_upsample(X, scale)
    if method == "start":
        spec = FilterSpec.for_scale(scale)
        return wzp(X, spec.half_to_full(daub8_start(spec)), scale)
    if method == "daub8":
        if scale != 2:
            raise ValueError("the extremal-phase Daub-8 baseline is a 2-band filter")
        return wzp(X, daubechies_filter(8), 2, mode="periodic")
    raise ValueError(f"unknown method {method!r}")


BASELINES = ["nearest", "bilinear", "bicubic", "lanczos3", "ideal", "start"]
