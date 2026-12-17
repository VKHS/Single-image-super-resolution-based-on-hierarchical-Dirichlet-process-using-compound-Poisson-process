# 7. Python guide

## 7.1 Installation

Python 3.9 or newer with NumPy, SciPy and Pillow; Matplotlib and pytest for the figures and the
tests.

```bash
git clone https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process.git
cd Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process
python -m pip install -e "python[experiments]"      # or: pip install -r python/requirements.txt
```

The four bundled models in `models/` are ready to use:

| File | Scale | Degradation of the training pairs |
|---|---|---|
| `hdpcpp_ideal_x2.npz` | ×2 | ideal low-pass at π/2, decimation (the article's protocol) |
| `hdpcpp_ideal_x3.npz` | ×3 | ideal low-pass at π/3, decimation |
| `hdpcpp_bicubic_x2.npz` | ×2 | MATLAB `imresize(·, 1/2, 'bicubic')` (standard benchmark LR images) |
| `hdpcpp_bicubic_x3.npz` | ×3 | MATLAB `imresize(·, 1/3, 'bicubic')` |

Use the model whose degradation matches the way your LR image was made: the learned filter
inverts that degradation.

## 7.2 Command line

```bash
# up-scale (grey output; --color keeps the chroma by bicubic interpolation)
python -m dwt_hdpcpp upscale input.png output.png --scale 2 --degradation ideal
python -m dwt_hdpcpp upscale data/test_images/color/coffee.png coffee_x3.png --scale 3 --degradation bicubic --color

# LL path only, Gaussian post-filter, compound-Poisson noise removal (gain a, read noise)
python -m dwt_hdpcpp upscale noisy.png out.png --scale 2 --noise-gain 1.0 --read-noise 0 --post-sigma 0.5

# degrade an HR image, up-scale it, report PSNR / SSIM against the HR image
python -m dwt_hdpcpp evaluate data/test_images/camera.png --scale 2

# train a model on the T91 image bank (after python/scripts/fetch_data.py)
python -m dwt_hdpcpp train --scale 2 --degradation ideal --gallery 28 --output my_model.npz
python -m dwt_hdpcpp train --scale 2 --fast            # small budgets, about 10 s

python -m dwt_hdpcpp info --scale 3                    # learned coefficients and training metadata
```

## 7.3 Library

```python
from dwt_hdpcpp import Model, psnr, quantize
from dwt_hdpcpp.datasets import example_image, lr_hr

model = Model.load("models/hdpcpp_ideal_x2.npz")
X, Y = lr_hr(example_image("camera"), 2, "ideal")      # HR luma -> LR (ideal LPF, decimation, 8 bits)
out = quantize(model.upscale(X))                        # full method
print(psnr(Y, out, 2), model.last_rho)                  # PSNR with a 2-pixel border excluded; rho per band
ll = quantize(model.upscale(X, details=False))          # LL path only (learned filter bank)
```

Training from your own LR–HR pairs:

```python
from dwt_hdpcpp import Model, ModelConfig
from dwt_hdpcpp.datasets import gallery

pairs = gallery(scale=2, degradation="ideal", J=28)     # list of (X, Y) arrays; any list of pairs works
cfg = ModelConfig(scale=2, degradation="ideal")         # article budget: 8000 sweeps per pair
cfg.filter.sweeps_per_pair = 1000                       # a smaller budget (chapter 5, Sect. 5.8)
model, fl = Model.train(pairs, cfg, verbose=True, return_parts=True)
model.save("my_model.npz")
print(fl.posterior_amplitude[-1], fl.boundary_prob)     # learned coefficients, CPP boundary probabilities
```

The pieces can be used alone:

| Function | Purpose |
|---|---|
| `filters.FilterSpec.for_scale(s)` | geometry of the s-band filter: design matrix, fixed and free bins |
| `filters.daub8_start(spec)`, `two_state_seed(spec)` | Daub-8 start, blue/red seed of Eq. (2) |
| `filter_learning.lm_fit(X, Y, spec, c0)` | highest-PSNR coefficients of one pair and their Laplace covariance |
| `filter_learning.learn_filter(pairs, spec, cfg, rng)` | sequential HDP-CPP learning, traces, posterior summaries |
| `hdpcpp.HDPCPP(cfg, rng).sweep(stats)` | one blocked Gibbs sweep of the HDP-CPP |
| `interscale.train_interscale(data, s, cfg, rng)` | inter-scale HDP mixture of Gaussian operators |
| `dwt.dwt2`, `idwt2`, `wzp`, `wavedec2`, `undecimated` | the s-band 2D-DWT as sparse operators |
| `degradation.ideal_degrade`, `bicubic_degrade`, `compound_poisson_noise` | image formation |
| `denoise.denoise(X, bank, s, a, sigma_r)` | compound-Poisson noise removal in the learned wavelet domain |
| `denoise.denoise_vst(X, bank, s, forward, inverse, noise_kernel=None)` | the same with any variance-stabilising transform; correlated noise through its sub-band power |
| `hdpcpp.HDPCPPConfig(duration="negbin", nb_shape=r, nb_learn_shape=False)` | negative-binomial steps between the geometric (r = 1) and the Poisson step |
| `poisson.processes`, `compound`, `mixed`, `shot_noise`, `levy`, `hawkes`, `renewal`, `imaging` | the Poisson family ([chapter 10](10_poisson_family.md)) |
| `poisson.scenarios.s1_homogeneous(scale)` … `s11_imaging_noise(scale)` | the eleven scenarios: closed-form checks and figure data |
| `baselines.upscale(X, s, method)` | bicubic, Lanczos-3, ideal (DCT), Daub-8 start, extremal-phase Daub-8 |

## 7.4 Reproducing the repository

```bash
python python/scripts/fetch_data.py                 # T91 + Set5/Set14/BSD100/Urban100 -> data/external/
python python/scripts/train_models.py               # the four bundled models (about 19 min on one core)
python python/scripts/run_experiments.py all        # results/*.csv (about 80 min on one core)
python python/scripts/make_figures.py               # docs/figures
python python/scripts/make_diagrams.py              # docs/diagrams (Graphviz)
python python/scripts/make_tables.py                # the tables of README and docs from results/
python python/scripts/export_matlab.py              # models/*.mat and MATLAB golden vectors
python python/scripts/run_poisson.py all            # results/poisson/*.csv: scenarios and studies (about 20 min)
python python/scripts/figures_poisson.py            # docs/figures/poisson
python -m pytest python/tests -q                    # the test suite
```

The Poisson family ([chapter 10](10_poisson_family.md)):

```python
import numpy as np
from dwt_hdpcpp.poisson import compound as cp, imaging, scenarios
from dwt_hdpcpp.denoise import denoise_vst

y = cp.cpp_values(4.0, cp.gamma(1.0, 1.0), 100000, np.random.default_rng(0))   # compound Poisson-gamma
print(cp.cumulants(4.0, cp.gamma(1.0, 1.0)), cp.tweedie_parameters(4.0, 1.0, 1.0))
nm = imaging.noise_models()[3]                    # mixed Poisson (negative binomial), L = 50
vst = nm.matched_vst()                            # Anscombe's transform with the exact unbiased inverse
Xd = denoise_vst(nm.sample(X, np.random.default_rng(1)), model.bank, 2, vst.forward, vst.inverse)
res = scenarios.s5_compound(0.25)                 # a scenario at a quarter of its size
print(all(c.ok for c in res.checks))
```

Every random draw comes from a NumPy `Generator` seeded in the configuration (`ModelConfig.seed`
= 7), so training is reproducible on one platform. Experiments set one BLAS thread so that the
reported times are single-thread times.
