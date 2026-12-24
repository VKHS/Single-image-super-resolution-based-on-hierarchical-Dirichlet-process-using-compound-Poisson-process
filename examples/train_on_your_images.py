"""Learn a model from your own pictures, and see what it learned.

    python examples/train_on_your_images.py                 the synthetic training pictures of the repository
    python examples/train_on_your_images.py my_photos/      a folder of high-resolution pictures

Ten pictures and small budgets, about half a minute.  The command line has the full settings:

    python -m dwt_hdpcpp train --images my_photos/ --scale 2
"""

import sys

import numpy as np

from dwt_hdpcpp import Model, ModelConfig
from dwt_hdpcpp.datasets import folder_gallery
from dwt_hdpcpp.evaluation import compare
from dwt_hdpcpp.synthetic import gallery

pairs = folder_gallery(sys.argv[1], 2, "bicubic", J=10) if len(sys.argv) > 1 else gallery(2, "bicubic")[::3]
print(f"{len(pairs)} pictures, {sum(y.size for _, y in pairs) / 1e6:.2f} million pixels")
model, learning = Model.train(pairs, ModelConfig.fast(2, "bicubic"), return_parts=True)
model.save("example_model.npz")

omega = np.pi * np.arange(9) / 8
print("frequency / pi          ", "  ".join(f"{w / np.pi:5.3f}" for w in omega))
for name, c in (("Daubechies start        ", learning.c_start), ("learned                 ", model.c), ("trained on photographs  ", Model.bundled(2).c)):
    print(name, "  ".join(f"{a / np.sqrt(2):5.2f}" for a in model.spec.amplitude(c, omega)))

print("\n" + str(compare({"this model": lambda x, s: model.upscale(x)}, banks="test_images", scale=2)))
print("\nsaved as example_model.npz; use it: python -m dwt_hdpcpp upscale photo.png --model example_model.npz")
