# Examples

Five scripts that run from a checkout or with the installed package, without a download and without a GPU. Each does one thing and is short enough to be read.

```bash
python -m pip install .          # once, in the folder of the repository
python examples/upscale_photo.py
```

| Script | What it does | Seconds |
|---|---|---|
| [`upscale_photo.py`](upscale_photo.py) | enlarges a photo in colour, yours or a sample, next to bicubic interpolation | 2 |
| [`benchmark_my_method.py`](benchmark_my_method.py) | scores your own up-scaler next to bicubic, Lanczos, DCT and HDP-CPP; replace one function | 15 |
| [`segment_signal.py`](segment_signal.py) | finds the change points of a signal, with their probabilities; finds the drop of the Nile in 1899 | 5 |
| [`denoise_low_light.py`](denoise_low_light.py) | enlarges a noisy picture of a low-light camera, with the noise law known and estimated from the picture | 3 |
| [`train_on_your_images.py`](train_on_your_images.py) | learns a model from a folder of your pictures and compares it with the bundled one | 30 |

The same as a notebook with pictures: [`notebooks/quickstart.ipynb`](../notebooks/quickstart.ipynb),
[open it in Colab](https://colab.research.google.com/github/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process/blob/main/notebooks/quickstart.ipynb).

`data/nile.csv`: yearly flow of the Nile at Aswan, 1871 to 1970, in 10⁸ m³; public domain, taken from the `statsmodels` package. First analysed as a change-point problem by
G. W. Cobb, "The problem of the Nile", *Biometrika* 65, 1978, [doi:10.1093/biomet/65.2.243](https://doi.org/10.1093/biomet/65.2.243).
