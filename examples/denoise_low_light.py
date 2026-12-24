"""Enlarge a noisy picture: photon noise, a camera with electron multiplication, and noise that nobody describes.

    python examples/denoise_low_light.py

The counts of a camera at low light are compound Poisson: a Poisson number of photons, each amplified by a random
factor.  The variance then grows with the brightness, by more than the Poisson law says.  A transform that is matched to
the marks makes the noise uniform before the learned wavelets remove it.
"""

import numpy as np

from dwt_hdpcpp import Model, psnr, quantize, save_gray
from dwt_hdpcpp.baselines import upscale as interpolate
from dwt_hdpcpp.datasets import example_image, lr_hr
from dwt_hdpcpp.theory.stabilise import CompoundNoise

x, y = lr_hr(example_image("coffee"), 2, "bicubic")          # clean small image, clean large image
camera = CompoundNoise("exponential", {"g": 2.0}, sigma=3.0)  # electron multiplication: exponential marks, read noise 3
noisy = camera.sample(x, np.random.default_rng(1))
model = Model.bundled(2)

results = {
    "bicubic interpolation": interpolate(noisy, 2, "bicubic"),
    "HDP-CPP, noise ignored": model.upscale(noisy),
    "HDP-CPP, noise taken as Poisson": model.upscale(noisy, noise=CompoundNoise("poisson", {"alpha": 1.0}, sigma=3.0)),
    "HDP-CPP, noise law of the camera": model.upscale(noisy, noise=camera),
    "HDP-CPP, noise estimated from the image": model.upscale(noisy, noise="auto"),
}
print(f"noise of the small image: {psnr(x, quantize(noisy)):.2f} dB")
for name, out in results.items():
    print(f"  {name:42s} {psnr(y, quantize(out), 2):.2f} dB")
    save_gray(f"example_output/low_light_{name.replace(', ', '_').replace(' ', '_').lower()}.png", out)
print("estimated: variance = {a:.2f} x + {sigma_r:.2f}^2".format(**model.last_noise),
      f"(true: {camera.ratios[0]:.2f} x + {camera.sigma:.2f}^2)")
