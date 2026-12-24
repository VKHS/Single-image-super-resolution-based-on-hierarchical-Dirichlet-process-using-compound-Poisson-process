# 7. Python guide

## 7.1 Installation

Python 3.9 or newer; NumPy, SciPy and Pillow are installed with the package. No GPU and no compiler are needed.

```bash
python -m pip install "git+https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process.git"
```

This gives the command `dwt-hdpcpp` and the package `dwt_hdpcpp` with the trained models, the test images and the synthetic images inside. To work on the code, to run
the experiments or to reproduce the results, take the repository:

```bash
git clone https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process.git hdpcpp
cd hdpcpp
python -m pip install -e ".[experiments]"           # the package from this folder, with Matplotlib and pytest
python -m pip install -r requirements-lock.txt      # or: exactly the versions of the published run (Python 3.12 or newer)
```

With the second line instead of the first the package itself is not installed; the scripts, the tests and `reproduce.py` find it in the folder, and
`PYTHONPATH=python python -m dwt_hdpcpp` is the command.

With a C compiler (`cc`, `gcc` or `clang`) on the machine the package also builds a small native sampler on first use;
without one everything runs in Python.

The trained models:

| File in `models/` | Scale | Degradation of the training pairs |
|---|---|---|
| `hdpcpp_bicubic_x2.npz` | ×2 | MATLAB `imresize(·, 1/2, 'bicubic')` (standard benchmark LR images) |
| `hdpcpp_bicubic_x3.npz` | ×3 | MATLAB `imresize(·, 1/3, 'bicubic')` |
| `hdpcpp_ideal_x2.npz` | ×2 | ideal low-pass at π/2, decimation (the article's protocol) |
| `hdpcpp_ideal_x3.npz` | ×3 | ideal low-pass at π/3, decimation |

Use the model whose degradation matches the way your LR image was made: the learned filter
inverts that degradation. For photographs and downloaded pictures that is `bicubic`, the default of the command line. `hdpcpp_syn_*.npz` are the same four models trained on the
synthetic gallery of `data/synthetic/train` alone ([Sect. 12.13](12_synthetic_data.md#1213-e10--benchmark-and-transfer)).

## 7.2 Command line

```bash
# up-scale; colour images stay in colour (--gray for the luma only)
dwt-hdpcpp upscale photo.jpg                                    # writes photo_x2.png
dwt-hdpcpp upscale photo.jpg large.png --scale 3
dwt-hdpcpp upscale lr.png hr.png --degradation ideal            # LR images made with the article's low-pass

# a noisy picture: the noise estimated from the picture, or given (gain a, read noise), and a Gaussian post-filter
dwt-hdpcpp upscale noisy.png --blind-noise
dwt-hdpcpp upscale noisy.png --noise-gain 1.0 --read-noise 2 --post-sigma 0.5

# corrected gains of the details (Theorem 19): for images that may be out of focus; for bicubic LR images
dwt-hdpcpp upscale lr.png hr.png --degradation ideal --gains three-scales
dwt-hdpcpp upscale photo.jpg --gains calibrated

# shrink an image, up-scale it, compare it with the original: PSNR and SSIM of five methods
dwt-hdpcpp evaluate image.png --scale 2

# score up-scalers on whole image banks; your own is a function(lr, scale) -> hr in a Python file
dwt-hdpcpp benchmark --banks test_images synthetic
dwt-hdpcpp benchmark --method mine.py:upscale --banks Set5 Set14 my_folder/ --output scores.csv

# train: on your own images, on T91, on the synthetic images
dwt-hdpcpp train --images my_photos/ --fast                     # small budgets, about 20 s
dwt-hdpcpp train --scale 2 --degradation ideal --output my_model.npz
dwt-hdpcpp train --data synthetic --engine native --output syn.npz
dwt-hdpcpp upscale photo.jpg --model my_model.npz

dwt-hdpcpp fetch                                                # T91, Set5, Set14, B100, U100: 185 MB, checked with SHA-256
dwt-hdpcpp fetch --check                                        # download nothing, check the files on disk
dwt-hdpcpp info --scale 3                                       # learned coefficients and training metadata
```

`python -m dwt_hdpcpp …` is the same command. `dwt-hdpcpp <command> --help` lists the options.

## 7.3 Library

```python
from dwt_hdpcpp import Model, psnr, quantize
from dwt_hdpcpp.datasets import example_image, lr_hr

model = Model.bundled(2, "ideal")                       # or Model.load("my_model.npz")
X, Y = lr_hr(example_image("camera"), 2, "ideal")      # HR luma -> LR (ideal LPF, decimation, 8 bits)
out = quantize(model.upscale(X))                        # full method
print(psnr(Y, out, 2), model.last_rho)                  # PSNR with a 2-pixel border excluded; rho per band
ll = quantize(model.upscale(X, details=False))          # LL path only (learned filter bank)
soft = quantize(model.upscale(X, gains="three-scales")) # gains corrected for a blur (or "calibrated"), Sect. 2.10
```

Training from your own images:

```python
from dwt_hdpcpp import Model, ModelConfig
from dwt_hdpcpp.datasets import folder_gallery, gallery

pairs = folder_gallery("my_photos", scale=2, degradation="bicubic", J=28)    # LR-HR pairs of the images in a folder
pairs = gallery(scale=2, degradation="ideal", J=28)     # those of T91; any list of (X, Y) arrays works
cfg = ModelConfig(scale=2, degradation="ideal")         # article budget: 8000 sweeps per pair
cfg.filter.sweeps_per_pair = 1000                       # a smaller budget (chapter 5, Sect. 5.8)
model, fl = Model.train(pairs, cfg, verbose=True, return_parts=True)
model.save("my_model.npz")
print(fl.posterior_amplitude[-1], fl.boundary_prob)     # learned coefficients, CPP boundary probabilities
```

Noise with other marks, and noise that nobody told us about:

```python
from dwt_hdpcpp.theory.stabilise import CompoundNoise

law = CompoundNoise("exponential", {"g": 1.0}, sigma=3.0)   # EMCCD gain, read noise 3
out = model.upscale(Xn, noise=law)                          # transform matched to the marks, exact inverse
out = model.upscale(Xn, noise="auto")                       # dispersion and read noise estimated from Xn
print(model.last_noise)                                     # {'a': ..., 'sigma_r': ...}
```

Change points of any signal, with the sampler of the method ([Sect. 7.4](#74-change-points-of-a-signal)):

```python
from dwt_hdpcpp import segment

s = segment(y)                                              # y: a sequence of numbers
print(s.changes(threshold=0.5))                             # [(position, probability), ...]
print(s.mean, s.sd)                                         # posterior mean and s.d. of the level at every point
```

Scoring in code:

```python
from dwt_hdpcpp.evaluation import compare

def mine(lr, scale):                                        # LR image, grey values 0..255 -> image `scale` times larger
    return np.kron(lr, np.ones((scale, scale)))

print(compare({"mine": mine}, banks=["test_images"], scale=2, degradation="bicubic"))   # next to bicubic, Lanczos, DCT, HDP-CPP
```

Questions that need no image ([chapter 11](11_mathematics.md)):

```python
from dwt_hdpcpp.filters import FilterSpec
from dwt_hdpcpp.synthetic import families
from dwt_hdpcpp.theory import risk

field = families()["lines"]                                 # a Poisson line mosaic with a known covariance
cc = risk.ClassCovariance.stationary(field.covariance, (96, 96), 2)
print(risk.psnr_of(risk.risk(cc, "bicubic", "ideal")))      # exact PSNR of bicubic interpolation on this law
a, r = risk.optimal_filter(cc, FilterSpec.for_scale(2), "ideal")
print(a, risk.psnr_of(r), risk.psnr_of(risk.lmmse_risk(cc, "ideal")))   # best filter, bound of all linear methods
```

The pieces can be used alone:

| Function | Purpose |
|---|---|
| `filters.FilterSpec.for_scale(s)` | geometry of the s-band filter: design matrix, fixed and free bins |
| `filters.daub8_start(spec)`, `two_state_seed(spec)` | Daub-8 start, blue/red seed of Eq. (2) |
| `filter_learning.lm_fit(X, Y, spec, c0)` | highest-PSNR coefficients of one pair and their Laplace covariance |
| `filter_learning.learn_filter(pairs, spec, cfg, rng)` | sequential HDP-CPP learning, traces, posterior summaries |
| `hdpcpp.HDPCPP(cfg, rng).sweep(stats)` | one blocked Gibbs sweep of the HDP-CPP |
| `native.run(model, stats, sweeps, burn, thin)` | the same chain in C; posterior summaries and draws |
| `interscale.train_interscale(data, s, cfg, rng)` | inter-scale HDP mixture of Gaussian operators |
| `dwt.dwt2`, `idwt2`, `wzp`, `wavedec2`, `undecimated` | the s-band 2D-DWT as sparse operators |
| `degradation.ideal_degrade`, `bicubic_degrade`, `compound_poisson_noise` | image formation |
| `denoise.denoise(X, bank, s, a, sigma_r)` | compound-Poisson noise removal in the tight wavelet frame closest to the learned bank |
| `dwt.tight_bank(bank, s)` | that frame ([Proposition 20](11_mathematics.md#1120-the-tight-frame-next-to-the-learned-bank)) |
| `denoise.denoise_vst(X, bank, s, forward, inverse, noise_kernel=None)` | the same with any variance-stabilising transform; correlated noise through its sub-band power |
| `hdpcpp.HDPCPPConfig(duration="negbin", nb_shape=r, nb_learn_shape=False)` | negative-binomial steps between the geometric (r = 1) and the Poisson step |
| `poisson.processes`, `compound`, `mixed`, `shot_noise`, `levy`, `hawkes`, `renewal`, `imaging` | the Poisson family ([chapter 10](10_poisson_family.md)) |
| `poisson.scenarios.s1_homogeneous(scale)` … `s11_imaging_noise(scale)` | the eleven scenarios: closed-form checks and figure data |
| `theory.risk`, `stabilise`, `prior`, `detect`, `exact`, `laws`, `noise` | the theorems of [chapter 11](11_mathematics.md) as functions |
| `synthetic.load(split)`, `gallery(s, degradation)`, `Field(name, params)`, `tag_of(path)` | tagged synthetic images, random fields with known covariance, data tags ([chapter 12](12_synthetic_data.md)) |
| `segment(y, steps="learned")` | change points of a signal with their probabilities |
| `evaluation.compare(methods, banks, scale, degradation)` | PSNR, SSIM and seconds of any up-scalers on any images, with the protocol of [chapter 5](05_experiments_and_ablation.md) |
| `fetch.fetch(banks)` | the image banks with their checksums |
| `baselines.upscale(X, s, method)` | bicubic, Lanczos-3, ideal (DCT), Daub-8 start, extremal-phase Daub-8 |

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

## 7.4 Change points of a signal

The HDP-CPP was made for the coefficients of a filter, but nothing in it is about filters: it finds levels that a sequence returns to, how long it stays, and where it jumps.
`segment` offers it for any sequence of numbers.

```python
import numpy as np
from dwt_hdpcpp import segment

rng = np.random.default_rng(0)
level = np.repeat([0.0, 3.0, 0.0, 5.0], [60, 40, 80, 50])
y = level + rng.normal(0, 1, level.size)

s = segment(y)                                      # 3000 sweeps, about ten seconds for these 230 values
for position, probability in s.changes(0.5):
    print(position, round(probability, 2))          # 60 1.0, 100 1.0, 180 1.0
print(s.probability[60])                            # 0.95: a change exactly there and not one position beside it
print(np.median(s.segments), s.mean[50], s.sd[50])  # number of segments; level at position 50 with its uncertainty
```

| Argument | Meaning |
|---|---|
| `steps` | law of the step lengths: `"learned"` (negative binomial, its shape learned), `"poisson"` (the HDP-CPP of the article), `"geometric"` (a hidden Markov model). The learned law is the default because it can take long segments of similar lengths as they are; on the signal above the other two explain some of the noise by short segments |
| `length` | the expected length of a segment, if you know it (default: a tenth of the signal) |
| `noise` | the standard deviation of the noise, if you know it (default: from the differences of neighbours) |
| `levels` | the largest number of different levels |
| `sweeps`, `burn`, `seed` | the Gibbs sampler; one sweep costs O(T²) for T values, so average or cut signals of more than about a thousand values |
| `engine` | `"native"` (C), `"python"` (10 to 50 times slower) or `"auto"` |

[`examples/segment_signal.py`](../examples/segment_signal.py) applies it to the yearly flow of the Nile, where it finds the drop of 1899. How the choice of the step law matters is measured in
[Sect. 10.12](10_poisson_family.md#1012-the-step-law-of-the-segmentation) and [E5](12_synthetic_data.md#128-e5--what-the-steps-can-tell).

## 7.5 Reproducing the results

```bash
python reproduce.py                                 # recompute and compare; see chapter 13
python reproduce.py --level full
```

[Chapter 13](13_reproducibility.md) has the levels, the tolerances and the list of all steps. The single scripts, when you want new results in place of the old ones:

```bash
dwt-hdpcpp fetch                                    # T91, Set5, Set14, BSD100, Urban100 -> data/external/
python python/scripts/train_models.py               # the four bundled models
python python/scripts/run_experiments.py all        # results/*.csv
python python/scripts/run_poisson.py all            # results/poisson/*.csv: scenarios and studies
python python/scripts/run_synthetic.py all          # data/synthetic, results/synthetic/*.csv, models/hdpcpp_syn_*
python python/scripts/make_figures.py               # docs/figures
python python/scripts/figures_poisson.py            # docs/figures/poisson
python python/scripts/figures_synthetic.py          # docs/figures/synthetic
python python/scripts/make_animation.py             # the animation of the README
python python/scripts/make_diagrams.py              # docs/diagrams (Graphviz)
python python/scripts/make_tables.py                # the tables of README and docs from results/
python python/scripts/export_matlab.py              # models/*.mat and MATLAB golden vectors
python web/build.py                                 # the browser demo with the models inside
python -m pytest                                    # the test suite
```

Every random draw comes from a generator that is seeded in the configuration (`ModelConfig.seed` = 7), in C as in Python. The same
command gives the same model on Linux, macOS and Windows ([Sect. 13.4](13_reproducibility.md#134-where-it-was-checked)). The
experiments use one thread per process for the linear algebra, so the reported times are single-thread times.
