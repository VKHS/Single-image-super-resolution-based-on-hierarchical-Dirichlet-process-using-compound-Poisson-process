"""Enlarge a photo, in colour, next to bicubic interpolation.

    python examples/upscale_photo.py                      a sample image of the repository
    python examples/upscale_photo.py photo.jpg 3          your own, three times larger
"""

import sys
from pathlib import Path

import numpy as np

from dwt_hdpcpp import Model, load_rgb, save_rgb, upscale_color
from dwt_hdpcpp.paths import TEST_IMAGES
from dwt_hdpcpp.resize import imresize

photo = Path(sys.argv[1]) if len(sys.argv) > 1 else TEST_IMAGES / "color" / "chelsea.png"
scale = int(sys.argv[2]) if len(sys.argv) > 2 else 2
out = Path("example_output")

x = load_rgb(photo)
model = Model.bundled(scale)                               # trained for LR images made by bicubic down-sampling
save_rgb(out / f"{photo.stem}_x{scale}_hdpcpp.png", upscale_color(model, x))
save_rgb(out / f"{photo.stem}_x{scale}_bicubic.png", np.dstack([imresize(x[..., i], scale) for i in range(3)]))
print(f"{photo.name}: {x.shape[1]} x {x.shape[0]} pixels, enlarged x{scale} into {out}/")
print("share of the predicted details that the image confirmed one scale lower:", np.round(model.last_rho, 2))
