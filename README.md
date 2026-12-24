# HDP-CPP: image super-resolution with a learned wavelet

*Single-image super-resolution based on hierarchical Dirichlet process using compound Poisson process*

**Abdolvahab Khalili Sadaghiani** · Department of Electrical Engineering, Linköping University ·
[ORCID 0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768)

[![tests](https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process/actions/workflows/tests.yml/badge.svg)](https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process/actions/workflows/tests.yml)
[![reproduce](https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process/actions/workflows/reproduce.yml/badge.svg)](https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process/actions/workflows/reproduce.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process/blob/main/notebooks/quickstart.ipynb)
[![article](https://img.shields.io/badge/article-10.1142%2FS0219467826500270-blue)](https://doi.org/10.1142/S0219467826500270)
[![Python 3.9 to 3.14](https://img.shields.io/badge/python-3.9%20to%203.14-blue)](pyproject.toml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

**HDP-CPP enlarges images ×2 and ×3 with a wavelet filter bank that it learns from 28 pictures, in five minutes on one CPU core.** The complete model is a file of
136 kB. It needs NumPy, SciPy and Pillow, no GPU and no deep-learning framework, and every number in it can be looked at, explained and computed again.

![The filter being learned, sweep by sweep, and the picture it gives](docs/figures/learning.gif)

*A Gibbs sampler learns the filter that doubles the size of a picture. Grey dots: the best filter coefficients of each of the 28 training pictures. Red: one draw of the
model, a few levels that hold over random lengths. Blue: the filter, the mean of the draws. Middle: the picture this filter gives; the last frame adds the predicted details.*

**[Try it in your browser](https://htmlpreview.github.io/?https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process/blob/main/docs/demo/index.html)** (your picture stays on your computer) ·
[notebook in Colab](https://colab.research.google.com/github/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process/blob/main/notebooks/quickstart.ipynb) · [examples](examples) · [documentation](#documentation) ·
[reproduce the results](docs/13_reproducibility.md)

```bash
pip install "git+https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process.git"
dwt-hdpcpp upscale photo.jpg                  # writes photo_x2.png
```

```python
from dwt_hdpcpp import Model, load_rgb, save_rgb, upscale_color

save_rgb("large.png", upscale_color(Model.bundled(2), load_rgb("photo.jpg")))
```

<!-- BEGIN:front -->
| PSNR (dB), images enlarged ×2 | Set5 | Set14 | B100 | U100 |
|---|---|---|---|---|
| bicubic interpolation | 33.65 | 30.23 | 29.55 | 26.87 |
| Lanczos-3 | 34.29 | 30.68 | 29.91 | 27.25 |
| **HDP-CPP** | **35.60** | **31.71** | **30.75** | **28.21** |
| gain over bicubic | +1.95 | +1.48 | +1.20 | +1.34 |
<!-- END:front -->

Mean over the standard test sets with the protocol of the literature, 0.15 to 1.2 seconds per image on one CPU thread; SSIM, ×3, six methods and a second degradation are
[below](#results-measured-in-this-repository). Deep networks reach about 38 dB on Set5. This method is for the cases where a small model, a CPU, a handful of training pictures or an
explanation of every coefficient counts more.

## What you can use it for

![Four uses](docs/figures/uses.png)

* **(a)** The bundled ×3 model on a photograph. The filter restores the frequencies that the shrinking has weakened, and the detail path adds the edges.
* **(b)** A camera with electron multiplication counts every photon with a random gain, so its noise is a compound Poisson process, the same process that ties the coefficients of
  the filter together. `noise="auto"` measures the law of the noise on the picture itself and removes it while enlarging: 25.42 dB instead of 22.12 dB.
* **(c)** The sampler of the filter learning on another signal, 100 yearly flows of the Nile: one change, in 1899 (within two years with probability 1.00), and the level before and after it with its
  uncertainty.
* **(d)** The error of a linear up-scaler follows from the covariance of the images alone. Computed and measured PSNR of 220 cases are 0.04 dB apart on average.

| You want to | Start here |
|---|---|
| enlarge photos, in colour | `dwt-hdpcpp upscale photo.jpg`, [example](examples/upscale_photo.py) |
| score **your own** super-resolution method next to bicubic, Lanczos, DCT and HDP-CPP, on Set5, Set14, B100, U100 or your images | `dwt-hdpcpp benchmark --method mine.py:upscale --banks Set5 Set14`, [example](examples/benchmark_my_method.py) |
| find the change points of any signal, each with its probability | `segment(y)`, [guide](docs/07_python_guide.md#74-change-points-of-a-signal), [example with the Nile data](examples/segment_signal.py) |
| enlarge noisy pictures of low-light cameras: Poisson noise, EMCCD gain, read noise, afterpulses, or noise of unknown strength | `dwt-hdpcpp upscale noisy.png --blind-noise`, [example](examples/denoise_low_light.py) |
| train on your own pictures, in 20 seconds or in five minutes | `dwt-hdpcpp train --images my_photos/ --fast`, [example](examples/train_on_your_images.py) |
| learn or teach the Poisson family: eleven processes with formulas, simulation and figures | [chapter 10](docs/10_poisson_family.md), `dwt_hdpcpp.poisson` |
| test an image algorithm on pictures whose covariance is known exactly | [chapter 12](docs/12_synthetic_data.md), `dwt_hdpcpp.synthetic` |
| compute the error of a linear up-scaler, and the best filter, without any image | [chapter 11](docs/11_mathematics.md), `dwt_hdpcpp.theory.risk` |
| work in MATLAB or GNU Octave, without toolboxes | [`matlab/`](matlab), [guide](docs/08_matlab_guide.md) |
| put the up-scaling on a web page | [`web/engine.js`](web/engine.js), one file without dependencies |

## Reproduce every number with one command

```bash
git clone https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process.git hdpcpp
cd hdpcpp
python -m pip install -r requirements-lock.txt       # the pinned packages of the published run
python reproduce.py                                  # a minute or two; --level full: everything, training included
```

`reproduce.py` computes the published tables, models and figures again in a copy of the repository and compares them with the published files, value by value.
Release 1.2.0 was computed completely on Linux (x86-64 and ARM), macOS and Windows: **no file differs**. Of 218 files with 1.6 million numbers, 169 to 184 are the same to the last digit on
each machine and the others up to rounding ([report](docs/reproduction_report.md)).
Image banks, packages, seeds, fonts and compiler options are fixed; [chapter 13](docs/13_reproducibility.md) says how, and lists the 61 steps. `docker build -t hdpcpp . && docker run --rm hdpcpp` does the same
in a container.

If the repository is useful to you, a star helps others to find it. Forks are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) shows where to add what and has
[ideas to start from](CONTRIBUTING.md#ideas-for-a-fork).

## Contents

* [The method in short](#the-method-in-short) and [at a glance](#at-a-glance)
* [Results measured in this repository](#results-measured-in-this-repository), [published values of the article](#published-values-of-the-article), [ablation study](#ablation-study)
* [Mathematics and synthetic data](#mathematics-and-synthetic-data): 20 results with proofs, twelve experiments
* [The Poisson family](#the-poisson-family-from-the-poisson-process-to-the-hdp-cpp): from the Poisson process to the HDP-CPP
* [Using it from Python and MATLAB](#using-it-from-python-and-matlab), [how the method works](#how-the-method-works), [documentation](#documentation), [repository structure](#repository-structure)
* [Citation](#citation), [license](#license), [change log](CHANGELOG.md)

## The method in short

Python and MATLAB implementation, documentation and experiments for the method of the article

> A. Khalili Sadaghiani, H. Sargolzaei and B. Forouzandeh, **"Novel computation-efficient
> single-image super-resolution based on hierarchical Dirichlet process using compound Poisson
> process"**, *International Journal of Image and Graphics* 26(4), 2650027 (2026).
> [doi:10.1142/S0219467826500270](https://doi.org/10.1142/S0219467826500270)

The method up-scales an image ×2 or ×3 by treating the low-resolution (LR) image as the LL
sub-band of the high-resolution (HR) image and **learning the 2D-DWT filter bank itself** from a
small image bank of 28 LR–HR pairs. The scaling filter starts from Daubechies-8 described by its
frequency-domain coefficients, which the classic two-state wavelet model splits into large
passband (blue) and small stopband (red) coefficients. The **HDP-CPP** ties the coefficients to
clusters whose steps along the frequency axis form a **compound Poisson process** — a hierarchical
Dirichlet process hidden semi-Markov model with Poisson segment lengths — and a blocked Gibbs
sampler learns it sequentially, pair by pair (8000 sweeps per pair). The learned filter bank
decomposes the LR image two levels; an **inter-scale HDP mixture of Gaussian operators**, shared by
the scale relations 2 → 1 (inside the LR image) and 1 → 0 (LR → HR), predicts the missing level-0
detail sub-bands; **self-validation across scales** on relation 2 → 1 sets how much of each
prediction to keep; and the inverse 2D-DWT gives the HR image. The same compound-Poisson model
describes photon-limited image noise, which the method removes in the learned wavelet domain.

![Complete workflow](docs/diagrams/pipeline_overview.png)

## At a glance

* **Every block of the article is implemented** — Daub-8 frequency-domain start, two-state seed of
  Eq. (2), highest-PSNR coefficients of every LR–HR pair, HDP-CPP with Chinese-restaurant seating
  (Eqs. 10–13) and blocked Gibbs sampling (8000 sweeps per pair), sequential learning, symmetrising
  step, two-level 2D-DWT, inter-scale HDP of Gaussian operators, self-validation across scales,
  inverse 2D-DWT, compound-Poisson noise removal and the Gaussian post-filter — in **Python**
  ([`python/`](python)) and **MATLAB** ([`matlab/`](matlab)), for **×2 and ×3** (a 3-band filter
  bank carries the method to ×3).
* **Four trained models** ([`models/`](models)) for ×2 and ×3 and two degradations: the article's
  ideal low-pass at π/s with decimation, and MATLAB bicubic down-sampling (the standard benchmark
  LR images). Training takes 4.4–4.9 min per model on one CPU core.
* **Measured on Set5, Set14, BSD100 and Urban100** with the literature's scoring protocol (the
  bicubic baselines reproduce the published ones to 0.01 dB). Under bicubic degradation HDP-CPP is
  the best of the measured methods on every image bank: **35.60 / 31.71 / 30.75 / 28.21 dB** at ×2,
  +1.20 to +1.95 dB over bicubic interpolation and +0.84 to +1.32 dB over Lanczos-3; +0.65 to
  +1.16 dB over bicubic at ×3. Under the ideal degradation the exact DCT interpolation is the best
  of the measured linear methods; HDP-CPP comes within 0.03–0.20 dB of it at ×2, exceeds it in SSIM on Set5 and
  Urban100, and exceeds it by up to 1.5 dB on edge images. Up-scaling takes 0.09–1.27 s per image
  on one CPU thread.
* **The article's published values are not reproduced:** they lie 1.49–4.70 dB above the
  measurements, at the level of the deep networks of the article's comparison
  ([details](#published-values-of-the-article)).
* **A 12-variant ablation study** isolates each block (ideal / bicubic degradation, ×2):
  symmetrising the Daub-8 filter (+12.2 dB), the learned filter bank (+0.45 / +0.40 dB over the
  Daub-8 start), the nonparametric clusters against the two-state model (+0.91 / +0.74 dB), the
  inter-scale detail path (+0.17 / +0.22 dB; nothing with a single Gaussian operator) and
  self-validation (+0.05 / −0.01 dB on the mean, and it removes the per-image losses of the detail
  path). With 28 training pairs the prior of the filter does not change the result: least squares,
  HDP-HMM and HDP-CPP filters agree to within 0.005 dB.
* **Studies of the method's parts:** the learned filter needs one or two training images and 100
  sweeps per pair (the article's 8000 sweeps give the same filter, to 0.0005 dB); the detail path
  improves up to 28 images; the prior of the filter does not improve on least squares at any bank
  size; the compound-Poisson denoising inside the up-scaling gains 0.85–3.20 dB over bicubic
  interpolation of noisy images; the Gaussian post-filter helps only on noisy inputs
  ([chapter 5](docs/05_experiments_and_ablation.md)).
* **The Poisson family, from the Poisson process to the method** ([section](#the-poisson-family-from-the-poisson-process-to-the-hdp-cpp),
  [chapter 10](docs/10_poisson_family.md)): eleven scenarios — homogeneous, inhomogeneous and spatial
  Poisson processes, superposition, thinning and marking, the CPP with six mark families, mixed Poisson
  and Cox processes, shot noise, the Lévy view that ends at the Dirichlet process, the Hawkes process,
  the renewal steps of the segmentation, six image-noise models — with 146 closed-form checks that all
  hold and a smoke test per scenario; a **negative-binomial step law** for the HDP-CPP (Python and
  MATLAB) between the HDP-HMM (r = 1) and the HDP-CPP (r → ∞), with a learnable shape; and two studies:
  the step law matters on long noisy segmentations (the learned negative-binomial step is the most
  robust) but not for the learned filter, and the transform matched to each noise model gains up to
  2.54 dB over the Poisson assumption.
* **The mathematics, with proofs** ([section](#mathematics-and-synthetic-data),
  [chapter 11](docs/11_mathematics.md)): 20 results, each with its proof, a function and a check. The
  error of every linear up-scaler can be *computed* from the covariance of the image, without an image;
  the filter learned from photographs is within 0.012 dB of the best 16-tap filter for images with
  edges, because photographs have the spectrum of edges; no detail path can gain anything on a Gaussian
  image; a Gibbs sweep that leaves the posterior exactly invariant; a theorem on self-validation that
  says when its gains are right and gives two corrections when they are not (one of
  them, a single number learned from the training pairs, adds 0.02 to 0.07 dB on all four image banks at ×2
  under bicubic degradation).
* **Tagged synthetic data and twelve experiments** ([chapter 12](docs/12_synthetic_data.md)): 68 images
  and random fields whose covariance is known in closed form, among them **Gaussian twins** that share
  the covariance of a mosaic but have no edges. Every data file, table row, model and figure of the
  repository is tagged `synthetic`, `real`, `real+synthetic-noise` or `mixed`. A model trained on
  synthetic images alone loses at most 0.20 dB against the same model trained on photographs.
* **Three defects found by these experiments and corrected:** in release 1.0 the update of the
  concentrations biased the posterior (the learned filters are unchanged), and an image without an edge
  got an infinite weight in the learning (no such image is in the bank of the bundled models); until
  release 1.1 the noise removal subtracted the noise more than once, because the learned filter bank
  amplifies ([Proposition 20](docs/11_mathematics.md#1120-the-tight-frame-next-to-the-learned-bank)).
  With the tight frame closest to the learned bank it gains up to 0.5 dB more with the models for the
  ideal degradation and 0.8 to 6.2 dB more with those for bicubic LR images.
* **Found by the reproduction on other machines and corrected:** three places where rounding decided, so
  that a long chain took another path on another processor
  ([Sect. 13.4](docs/13_reproducibility.md#134-where-it-was-checked)), and a digamma function of GNU
  Octave that counts up to its argument, which could stop the MATLAB sampler.
* **Fully documented:** the methodology with every equation of the article, a figure-by-figure
  walkthrough, the compound Poisson process from the ground up, the mapping from the article to the
  code, 245 Python tests including end-to-end smoke tests, and a MATLAB/Octave suite with a smoke
  test and 180 parity checks against Python (HR images agree to 2.3e-13 grey levels).
* **Reproducible:** [`reproduce.py`](reproduce.py) computes every table, model and figure again and compares
  it with the published one ([chapter 13](docs/13_reproducibility.md)). GitHub does so for every release. For every
  change of the code it computes the main tables and all studies without training again, and runs the
  tests on Linux, macOS and Windows.

## Results measured in this repository

PSNR (dB) on the luma channel, mean over each image bank; left half: the article's ideal
degradation, right half: bicubic degradation (the standard benchmark LR images); HDP-CPP column:
PSNR and below it SSIM; "gain" = HDP-CPP − bicubic. Protocol in
[chapter 5](docs/05_experiments_and_ablation.md#51-protocol).

<!-- BEGIN:main_compact -->
| Scale | Image bank | *ideal degr.:* bicubic | ideal (DCT) | HDP-CPP LL | **HDP-CPP** | gain | *bicubic degr.:* bicubic | ideal (DCT) | HDP-CPP LL | **HDP-CPP** | gain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ×2 | Set5 | 34.19 | 35.54 | 35.15 | 35.34<br>0.940 | +1.15 | 33.65 | 34.51 | 35.21 | 35.60<br>0.948 | +1.95 |
| ×2 | Set14 | 30.56 | 31.61 | 31.28 | 31.50<br>0.890 | +0.93 | 30.23 | 30.81 | 31.40 | 31.71<br>0.899 | +1.48 |
| ×2 | B100 | 29.84 | 30.74 | 30.46 | 30.63<br>0.871 | +0.79 | 29.55 | 29.99 | 30.55 | 30.75<br>0.880 | +1.20 |
| ×2 | U100 | 27.16 | 28.10 | 27.81 | 28.07<br>0.860 | +0.91 | 26.87 | 27.33 | 27.91 | 28.21<br>0.874 | +1.34 |
| ×3 | Set5 | 30.72 | 31.61 | 31.34 | 31.37<br>0.872 | +0.64 | 30.39 | 30.92 | 31.42 | 31.55<br>0.884 | +1.16 |
| ×3 | Set14 | 27.76 | 28.45 | 28.24 | 28.34<br>0.789 | +0.58 | 27.54 | 27.92 | 28.32 | 28.44<br>0.802 | +0.90 |
| ×3 | B100 | 27.35 | 27.86 | 27.71 | 27.79<br>0.760 | +0.44 | 27.20 | 27.44 | 27.78 | 27.85<br>0.771 | +0.65 |
| ×3 | U100 | 24.63 | 25.20 | 25.02 | 25.12<br>0.747 | +0.50 | 24.46 | 24.73 | 25.09 | 25.19<br>0.763 | +0.74 |
<!-- END:main_compact -->

![PSNR gain over bicubic interpolation](docs/figures/fig12_benchmarks.png)

All methods with PSNR and SSIM, per scale and degradation, are in
[chapter 5](docs/05_experiments_and_ablation.md#52-results-on-the-four-image-banks); per-image values
in [`results/`](results). With the optional calibrated gains of
[Theorem 19](docs/11_mathematics.md#1119-self-validation-across-scales) the ×2 results under bicubic degradation become
35.62 / 31.75 / 30.78 / 28.28 dB ([E11](docs/12_synthetic_data.md#1214-e11--self-validation-across-scales)).

**What the numbers show.** Under bicubic degradation, 77–89 % of the gain comes from the learned
filter alone (the LL path): it learns the inverse of the bicubic down-sampler's attenuation — its
response rises to 1.32 at 3π/8 — which the fixed bicubic and Lanczos kernels do not. The inter-scale detail path
adds 0.20–0.40 dB at ×2 and 0.08–0.12 dB at ×3. Under the ideal degradation the pass band of the
LR image is exact, so the DCT interpolation recovers it perfectly; the learned 16-tap filter comes
within 0.27–0.39 dB of it and the detail path closes half to nine tenths of that gap at ×2. On
images made of sharp edges the detail path passes the ideal interpolation:

![horse, x2](docs/figures/fig10_zoom_horse.png)
![siemens star, x2](docs/figures/fig10_zoom_siemens.png)

More zooms (coins, astronaut, text, chelsea with bicubic degradation, rocket at ×3) are in
[chapter 3](docs/03_algorithm_walkthrough.md).

## Published values of the article

Tables 1 and 2 of the article, transcribed in [`paper_results/`](paper_results), against the
measurements of this repository on the same image banks (PSNR dB / SSIM; seconds per image):

<!-- BEGIN:published_vs_measured -->
| Scale | Image bank | article: proposed | article: HDP-HMM [3] | measured HDP-CPP, bicubic degr. | measured bicubic, bicubic degr. | measured HDP-CPP, ideal degr. | measured bicubic, ideal degr. | article: s / image | measured: s / image |
|---|---|---|---|---|---|---|---|---|---|
| ×2 | Set5 | 38.14 / 0.959 | 38.13 / 0.952 | 35.60 / 0.948 | 33.65 | 35.34 / 0.940 | 34.19 | 0.64 | 0.17 |
| ×2 | Set14 | 33.97 / 0.920 | 33.95 / 0.913 | 31.71 / 0.899 | 30.23 | 31.50 / 0.890 | 30.56 | 0.65 | 0.33 |
| ×2 | B100 | 33.48 / 0.900 | 33.42 / 0.897 | 30.75 / 0.880 | 29.55 | 30.63 / 0.871 | 29.84 | 0.62 | 0.23 |
| ×2 | U100 | 32.77 / 0.935 | 32.72 / 0.931 | 28.21 / 0.874 | 26.87 | 28.07 / 0.860 | 27.16 | 0.63 | 1.24 |
| ×3 | Set5 | 34.48 / 0.926 | 34.46 / 0.923 | 31.55 / 0.884 | 30.39 | 31.37 / 0.872 | 30.72 | 1.53 | 0.10 |
| ×3 | Set14 | 30.78 / 0.850 | 30.76 / 0.846 | 28.44 / 0.802 | 27.54 | 28.34 / 0.789 | 27.76 | 1.55 | 0.21 |
| ×3 | B100 | 29.34 / 0.803 | 29.33 / 0.801 | 27.85 / 0.771 | 27.20 | 27.79 / 0.760 | 27.35 | 1.51 | 0.14 |
| ×3 | U100 | 28.76 / 0.863 | 28.75 / 0.860 | 25.19 / 0.763 | 24.46 | 25.12 / 0.747 | 24.63 | 1.52 | 0.77 |
<!-- END:published_vs_measured -->

The method as implemented here measures 2.26–4.56 dB below the published values at ×2 under
bicubic degradation and 2.47–4.70 dB below them under the article's ideal degradation; at ×3 the
differences are 1.49–3.57 dB and 1.55–3.64 dB. The scoring protocol reproduces the literature's
bicubic values (33.65 / 30.23 / 29.55 / 26.87 dB at ×2 against 33.66 / 30.24 / 29.56 / 26.88), so
the difference does not come from the protocol. The published values are those of the deep
networks of the comparison (37.79–38.26 dB on Set5 ×2); the measured method — 7 free filter
coefficients (×2) and 32 local Gaussian operators, trained on 28 images — gains 1.2–2.0 dB over
bicubic interpolation at ×2.

## Ablation study

Set14 + BSD100 (114 images), ×2; Δ against the Daub-8 start (A2).

<!-- BEGIN:ablation -->
| Variant (Set14 + B100, ×2) | PSNR ideal | Δ vs A2 | SSIM | PSNR bicubic | Δ vs A2 | SSIM |
|---|---|---|---|---|---|---|
| A1 Daub-8, extremal phase (no symmetrising) | 17.923 | -12.195 | 0.3685 | 18.087 | -12.174 | 0.3802 |
| A2 Daub-8 start (symmetrised) | 30.119 | +0.000 | 0.8596 | 30.261 | +0.000 | 0.8666 |
| A3 least-squares filter (no HDP) | 30.565 | +0.447 | 0.8714 | 30.661 | +0.400 | 0.8796 |
| A4 HDP-HMM filter (geometric steps) | 30.564 | +0.445 | 0.8714 | 30.656 | +0.396 | 0.8793 |
| A5 HDP-CPP filter, two states (K = 2) | 29.656 | -0.463 | 0.8454 | 29.920 | -0.341 | 0.8540 |
| A6 HDP-CPP filter, equal weights, no CRP | 30.564 | +0.446 | 0.8714 | 30.658 | +0.398 | 0.8794 |
| A7 HDP-CPP filter (LL path) | 30.564 | +0.445 | 0.8714 | 30.656 | +0.395 | 0.8792 |
| A8 + details, one Gaussian operator | 30.564 | +0.445 | 0.8714 | 30.658 | +0.397 | 0.8792 |
| A9 + details, relation 1->0 only | 30.728 | +0.610 | 0.8733 | 30.873 | +0.612 | 0.8823 |
| A10 + details, no self-validation | 30.690 | +0.571 | 0.8724 | 30.885 | +0.624 | 0.8824 |
| A11 full HDP-CPP | 30.738 | +0.620 | 0.8735 | 30.871 | +0.610 | 0.8821 |
| A12 oracle level-0 sub-bands | 42.965 | +12.846 | 0.9900 | 46.868 | +16.608 | 0.9961 |
| R  ideal (DCT) interpolation | 30.844 | +0.725 | 0.8759 | 30.089 | -0.172 | 0.8567 |
| R  bicubic | 29.927 | -0.192 | 0.8534 | 29.637 | -0.624 | 0.8460 |
<!-- END:ablation -->

![Ablation](docs/figures/fig13_ablation.png)

Learning the filter and the detail path are the two blocks that add PSNR; with the clusters
restricted to the two states of the seed (A5) the learned filter is worse than the Daub-8 start.
The prior of the filter (A3, A4, A6, A7) and the second scale relation in training (A9 against
A11) change the PSNR by at most 0.01 dB. The true level-0 sub-bands (A12) set the bound for any
detail predictor at +12.4 / +16.2 dB over the LL path. Every variant is described in
[Sect. 5.6](docs/05_experiments_and_ablation.md#56-ablation-study).

## Mathematics and synthetic data

[Chapter 11](docs/11_mathematics.md) proves 20 results about the method, from the Poisson limit to the
self-validation across scales, each with its proof and a function in [`dwt_hdpcpp.theory`](python/dwt_hdpcpp/theory).
[Chapter 12](docs/12_synthetic_data.md) checks them on **synthetic data**: images and sequences drawn from known laws, for which the right
answer is computed and not estimated. This section shows what came out.

### Synthetic data, tagged

![The synthetic image set](docs/figures/synthetic/s00_image_set.png)

[`data/synthetic`](data/synthetic) holds 68 images: line mosaics, grid mosaics, dead leaves, Boolean discs, shot noise, cluster noise, two **Gaussian
twins** (Gaussian fields with exactly the covariance of a mosaic, but no edges), a power law, and four charts. The first six families are built
from Poisson processes, and all nine have a covariance or a spectrum in closed form ([proofs](docs/12_synthetic_data.md#122-the-families-and-their-covariances)).

**Nothing synthetic can be mistaken for a measurement.** Every file with data, results, trained parameters or a figure has a tag, and the tag travels with it: in the registry
[`data/TAGS.csv`](data/TAGS.csv), in the name (`syn_*`), inside the PNG, in a column `data_tag` of every result table, and as a coloured chip on every figure. A
test fails when a file has no tag.

<!-- BEGIN:syn_tags -->
| Tag | Meaning | Images | Tables | Models | Figures |
|---|---|---|---|---|---|
| `synthetic` | generated by a program from a known law or formula | 70 | 28 | 8 | 16 |
| `real` | photographs or scans, or measured on them | 21 | 23 | 12 | 21 |
| `real+synthetic-noise` | real images with noise drawn by a program |  | 5 |  | 2 |
| `mixed` | several tags: see the column data_tag (tables) or the panels (figures) |  | 7 |  | 9 |
| `none` | diagrams and formulas without data |  |  |  | 8 |
<!-- END:syn_tags -->

![Families and their covariances](docs/figures/synthetic/s01_families.png)

### What the experiments answer

<!-- BEGIN:syn_summary -->
|  | Question | Answer |
|---|---|---|
| [E0](docs/12_synthetic_data.md#122-the-families-and-their-covariances) | Do the random fields have the covariances derived for them? | Yes: 90 comparisons, largest deviation 2.3 standard errors. |
| [E1](docs/12_synthetic_data.md#124-e1--laws-of-the-compound-poisson-process) | Do the limit theorems hold at the sizes of image noise? | Yes. Tail probabilities down to 2·10⁻¹⁰ are estimated to 1.8 % from 40,000 draws of a tilted process. |
| [E2](docs/12_synthetic_data.md#125-e2--the-transform-matched-to-the-marks) | Does the offset matched to the marks help the noise removal? | It repairs the variance (0.86 → 0.98 for EMCCD noise at 5 grey levels) and hardly changes the PSNR (−0.01 to +0.33 dB). |
| [E3](docs/12_synthetic_data.md#126-e3--the-sampler-against-exact-answers) | Does the Gibbs sampler draw from the posterior? | The new sweep does (smallest of 15 p-values 0.06). That of release 1.0 did not: E[α] 0.11 too large. The learned filters are the same. |
| [E4](docs/12_synthetic_data.md#127-e4--the-price-of-a-boundary-and-the-worth-of-the-prior) | What is the compound Poisson prior worth against a Gaussian one? | An error 2.8 times smaller at low noise; nothing (1.0) when the noise hides the segments. |
| [E5](docs/12_synthetic_data.md#128-e5--what-the-steps-can-tell) | Can the data tell Poisson from geometric steps? | Not from clusters visited once. It takes 7 segments of one cluster at λ = 4; the filters have one. |
| [E6](docs/12_synthetic_data.md#129-e6--exact-risk-and-the-best-filter) | Is the learned filter the best one, and can it be computed? | The exact risk matches 220 measurements to 0.2 % (median). The filter learned from photographs is within 0.012 dB of the best one for images with edges; the one computed for a line mosaic, from no image, loses at most 0.003 dB on T91. |
| [E7](docs/12_synthetic_data.md#1210-e7--learning-curves) | How many images does the filter need? | The loss with the 28 images of T91 is 0.0004 to 0.0024 dB, as the formula says. Line mosaics need 6 to 9 times the images of a Gaussian field with the same covariance. |
| [E8](docs/12_synthetic_data.md#1211-e8--edges-against-gaussian-twins) | Where does the gain of the detail path come from? | From edges alone: +0.16 to +1.53 dB on mosaics, none on Gaussian fields with the same covariance (−0.006 to 0.000 dB). |
| [E9](docs/12_synthetic_data.md#1212-e9--the-noise-of-one-image) | Can the noise be read off the noisy image? | Yes: estimated instead of known noise changes the PSNR by −0.05 dB on synthetic and −0.02 dB on real images. Only fine random textures are taken for noise. |
| [E10](docs/12_synthetic_data.md#1213-e10--benchmark-and-transfer) | Can the method be trained on synthetic images only? | Yes: on Set5, Set14 and B100 the filter path differs by −0.05 to 0.00 dB and the full method by −0.20 to 0.00 dB from training on T91. |
| [E11](docs/12_synthetic_data.md#1214-e11--self-validation-across-scales) | When does self-validation find the right gain? | When the image has no preferred scale (1.37 against 1.43). A blur of w pixels is judged as w/2. Two corrections follow; on the four real image banks at ×2 they add 0.025 dB (a third scale, ideal degradation) and 0.042 dB (one learned factor, bicubic). |
<!-- END:syn_summary -->

### The learned filter is the filter of edges

Zero padding with a symmetric filter looks like a sparse matrix product. In the DCT domain it is a multiplication up to a *folding* of the frequencies
(Theorem 13): with $`y = \mathrm{DCT}(Y)`$ and $`x = s\,\mathrm{DCT}(X)`$,

```math
x_v = \sum_{u \to v} \pm\, g(\omega_{u_1})g(\omega_{u_2})\,y_u, \qquad \hat y_u = \pm\, a(\omega_{u_1})a(\omega_{u_2})\,x_{v(u)} .
```

The same holds for bicubic, Lanczos and DCT interpolation. So the expected error of an up-scaler on an image with a known covariance is a sum that can be
*computed* (Theorem 14), and so can the best filter.

![Exact risk and optimal filters](docs/figures/synthetic/s07_exact_risk.png)

* **(a)** 220 computed errors against errors measured on simulated images: median deviation 0.2 %, none beyond 2.8 standard errors.
* **(b)** The filter learned from photographs is within 0.012 dB of the best 16-tap filter for every image law with edges, and under bicubic degradation within
  0.04 dB of the best linear estimator of any length.
* **(c, d)** Photographs have a spectrum of $`1/\lvert\omega\rvert^3`$ around the band edge, the signature of edges. Minimising the exact risk for the covariance of a line
  mosaic, **without a single image**, gives the filter that the method learns from the 28 images of T91. At the band edge the best amplitude is 1/2. An orthonormal wavelet such as
  Daub-8 has $`1/\sqrt2`$ there: it preserves energy, which is the wrong goal. The method learns 0.47 (×2) and 0.49 (×3).
* **(e)** On the real images the filter of the line mosaic loses 0.0005 to 0.003 dB against least squares, the Daub-8 start 0.36 to 0.50 dB. What the image bank teaches is
  that images have edges.

### Why 28 images are more than enough

An LR–HR pair of any size enters the learning of the filter through 1361 numbers (×2), its sufficient statistics (Theorem 15). So the filter of all 28 pairs is found in
0.05 s, and the error that a finite image bank causes has a formula: the excess over the best filter is

```math
\mathbb E\,R(\hat a_J) - R(a^*) \approx \frac{1}{2J}\,\mathrm{tr}(H^{-1}V),
```

with $`H`$ the curvature of the risk and $`V`$ the scatter of the gradient between images.

![Learning curves](docs/figures/synthetic/s08_learning_curves.png)

* **(a–d)** Least squares (squares) follows the formula (solid line). Images with edges need 3 to 9 times the pairs of a Gaussian field with the same covariance (dotted line), because $`V`$ contains fourth moments. The prior has little variance to
  remove and pays for its ties with a bias.
* **(e)** The weights of the pairs have a meaning. With the residual variance of each pair in its weight, as in the method, the HDP-CPP finds at ×2 the filter with the highest *mean PSNR*; with one common variance, the filter with the
  lowest *pooled error*.
* **(f)** On T91 the formula predicts both learning curves. With the 28 pairs of the method either filter is within 0.003 dB of the best one. With two or four pairs the weights of the method win by both criteria, though the ties of the
  prior then cost more than the weights gain.

### What the detail path can gain: only what is not Gaussian

Theorem 16: on a Gaussian image no method, trained or not, beats the best linear one. So whatever the detail path gains must come from what a spectrum does not show. The test is pure: one model, trained on photographs,
up-scales mosaics and Gaussian fields **with exactly the same covariance**. On the mosaics the details gain 0.16 to 1.53 dB and carry the method past the best linear estimator of any length. On the twins they gain nothing, and the
method notices: self-validation gives them a gain of 0.04 to 0.10 instead of 0.51 to 0.97.

![Edges against Gaussian twins](docs/figures/synthetic/s09_gaussian_twins.png)

### When the gain of the details is right

The predicted details are multiplied by a gain that the method measures inside the LR image, one octave lower, where the truth is known. Theorem 19 says when that is right.

* **(a)** For images without a preferred scale the gain read off the LR image is the best gain: 1.37 against 1.43 for line mosaics, 0.70 against 0.69 for dead leaves.
* **(b)** An image with a blur of $`w`$ pixels is judged as if the blur were $`w/2`$: the crosses, the gain read off drawn at half the blur, fall on the curve of the best gains. Nothing is fitted here. So a soft image gets too much detail.
* **(c)** The best gain falls like a Gaussian in $`w`$, so a third scale is enough to extrapolate it: $`\rho^* = \hat\rho\,(\hat\rho/\hat\rho')^{s^2}`$. `upscale(X, gains="three-scales")` takes the loss on line mosaics blurred by 1.5 pixels from 4.57 to 0.18 dB.
* **(e)** On real images (×2, ideal degradation) the third scale adds 0.09 dB on Set5, which has soft images, and 0.00 to 0.01 dB on the other banks.
* **(f)** After bicubic down-sampling every gain comes out too small, because the LR image is not filtered like its LL band. One number learned from the 28 training pairs repairs that: `gains="calibrated"` adds 0.02 / 0.05 / 0.03 / 0.07 dB on
  Set5 / Set14 / B100 / U100 at ×2. At ×3 neither correction helps. The default stays the method of the article.

![Self-validation across scales](docs/figures/synthetic/s12_self_validation.png)

### A sampler that draws from the posterior, and a correction

The rows of a semi-Markov chain have no self-transitions, which breaks the conjugacy of the hierarchical Dirichlet process. The usual remedy draws how many self-transitions were
skipped, a number without a scale. Theorem 11 gives a sweep that never needs it: $`w_k \sim \mathrm{Beta}(\alpha(1 - \beta_k), n_k)`$, then a Poisson number of tables
$`m_{kk} \sim \mathrm{Poisson}(-\alpha\beta_k\log w_k)`$, then $`\gamma, \beta, \alpha`$ and only then the transition laws. Theorem 10 gives the exact posterior of short sequences by summation over all
paths, so the sampler can be compared with the truth.

![The sampler against exact answers](docs/figures/synthetic/s04_exact_sampler.png)

* **The new sweep draws from the posterior.** It passes Geweke's test, 100,000 independent runs per step law that start at the truth and must reproduce the prior, and the exact posteriors of 45 random problems, in Python and in C.
* **The update of release 1.0 did not.** It drew the weights before the concentrations that they belong to; its $`\mathbb E[\alpha]`$ is 0.11 too large and weakly supported boundaries are off by up to 0.03. The filters learned from T91 are the same
  under both updates, to 0.0003 in every coefficient, so the bundled models and the tables of chapters 5 and 10 stay as they were. `exact_hyper=False` keeps the old update.

### When a cluster is opened

![The price of a boundary](docs/figures/synthetic/s05_price_of_a_boundary.png)

* **(a, b)** A boundary between two groups of coefficients has a price (Theorem 12): it is opened when their difference exceeds about 2.5 to 3.2 standard errors, and the threshold *rises* slowly with
  the number of observations. The formula agrees with simulation and with the exact posterior of the complete model.
* **(c)** Every boundary of the learned filters in the pass band and the transition has a log Bayes factor of 18 to 155. In the stop band it is at most 1.6: those coefficients are zero and tied.
* **(d–f)** Against the best *linear* estimate, which is told the exact covariance of the prior, the HDP-CPP divides the error by 2 to 3 at low noise: that coefficients are *equal* within a
  segment is worth more than their covariance. When the noise hides the segments the advantage is gone.

### The noise: its marks, its transform, its size

The noise is a compound Poisson count, and the size law of its events (the marks) decides about the transform that stabilises it. With $`a = \mathbb E D^2/\mathbb E D`$ and
$`a_3 = \mathbb E D^3/\mathbb E D`$ the best offset of the square root is

```math
c^* = \frac{7a}{8} - \frac{a_3}{2a},
```

the usual $`3a/8`$ when all events have one size, and something else for every other law (Theorem 6).

![The transform matched to the marks](docs/figures/synthetic/s03_matched_transform.png)

* **(a–c)** It repairs the variance: at a mean of 5 grey levels, from 0.860 to 0.979 for the EMCCD gain. **(d)** It can be read off a flat field without knowing the marks.
* **(e, f)** The PSNR of the denoising changes little, by −0.01 to +0.33 dB, most in very dark images. The generalised Anscombe transform stays the default.

![Blind noise](docs/figures/synthetic/s10_blind_noise.png)

The size of the noise can be read off the noisy image itself: blocks of 4 × 4 pixels are chosen by some of their DCT coefficients, and the noise is measured on the others, which are independent of the choice (Proposition 17).
`upscale(X, noise="auto")` does this. Estimating the noise instead of knowing it costs 0.01 to 0.06 dB on average, removing it gains 2.2 to 3.5 dB (c). Fine random textures are taken for noise, so it is an option and not the default.

### The laws behind it

![Laws of the compound Poisson process](docs/figures/synthetic/s02_compound_poisson_laws.png)

Rare events make Poisson counts, with an error that is bounded from both sides (a). The marks can be read back from the sum, but only from dark fields: the standard errors grow like $`e^{\lambda/2}`$ (b).
A sum that occurs once in 26 million draws is simulated by a *tilted* compound Poisson process in which it is typical (c). Sums become normal at a rate that the skewness of the marks fixes (d). And a wavelet
coefficient of a compound Poisson path is exactly zero with probability $`e^{-\lambda(L-1)}`$ and heavy-tailed otherwise (e, f): the red and the blue state of Eq. (2) of the article, derived rather than assumed.

### A model that has never seen a photograph

Four models were trained on the 28 synthetic training images alone, with the settings of the bundled ones. On Set5, Set14 and B100 (real images) their filter is within 0.05 dB of the one trained on T91 and the full method within 0.20 dB;
at ×2 under bicubic degradation it is still 1.75 dB above bicubic interpolation on Set5. They are in [`models/`](models) as `hdpcpp_syn_*`.

![Synthetic benchmark and transfer](docs/figures/synthetic/s11_benchmark_and_transfer.png)

<!-- BEGIN:syn_e10_transfer -->
| Real test images |  | bicubic | *LL path:* trained on T91 | on synthetic images | *full method:* bundled (T91) | T91, exact updates | **synthetic images** | synthetic − T91 |
|---|---|---|---|---|---|---|---|---|
| ×2 ideal | Set5 | 34.19 | 35.15 | 35.12 | 35.34 | 35.30 | **35.19** | −0.11 |
|  | Set14 | 30.56 | 31.28 | 31.26 | 31.50 | 31.49 | **31.40** | −0.10 |
|  | B100 | 29.84 | 30.46 | 30.46 | 30.63 | 30.62 | **30.57** | −0.06 |
| ×2 bicubic | Set5 | 33.65 | 35.21 | 35.16 | 35.60 | 35.61 | **35.41** | −0.20 |
|  | Set14 | 30.23 | 31.40 | 31.38 | 31.71 | 31.73 | **31.64** | −0.09 |
|  | B100 | 29.55 | 30.55 | 30.55 | 30.75 | 30.77 | **30.72** | −0.05 |
| ×3 ideal | Set5 | 30.72 | 31.34 | 31.34 | 31.37 | 31.34 | **31.26** | −0.09 |
|  | Set14 | 27.76 | 28.24 | 28.23 | 28.34 | 28.33 | **28.29** | −0.04 |
|  | B100 | 27.35 | 27.71 | 27.71 | 27.79 | 27.78 | **27.75** | −0.03 |
| ×3 bicubic | Set5 | 30.39 | 31.42 | 31.42 | 31.55 | 31.55 | **31.53** | −0.02 |
|  | Set14 | 27.54 | 28.32 | 28.32 | 28.44 | 28.45 | **28.44** | −0.01 |
|  | B100 | 27.20 | 27.78 | 27.78 | 27.85 | 27.85 | **27.85** | 0.00 |
<!-- END:syn_e10_transfer -->

## The Poisson family: from the Poisson process to the HDP-CPP

The compound Poisson process of the article is one member of a family. This section — and
[chapter 10](docs/10_poisson_family.md) in full — starts at the homogeneous Poisson process and builds
every variant that leads to the CPP or on from it as eleven **scenarios** of
[`dwt_hdpcpp.poisson`](python/dwt_hdpcpp/poisson): each is a simulation with closed-form checks, a
figure and a smoke test. Two studies then carry the family back into the method: the step law of the
segmentation, and six noise models of the family through the up-scaling. Both halves of the HDP-CPP
are Poisson constructions — the cluster weights are a normalised limit of compound Poisson processes
(the Dirichlet process), the cluster boundaries a renewal process with Poisson steps — and the noise
the method removes is a compound Poisson count.

![The Poisson family and where its members enter the method](docs/diagrams/poisson_family.png)

<!-- BEGIN:poisson_scenarios -->
|  | Scenario | closed-form checks that hold (full size) | smoke test (¼ size) | figure |
|---|---|---|---|---|
| **S1** | homogeneous Poisson process | 9 / 9 | `test_s01_homogeneous_poisson_process` | p01 (a–c) |
| **S2** | inhomogeneous Poisson process | 7 / 7 | `test_s02_inhomogeneous_poisson_process` | p01 (d–f) |
| **S3** | spatial Poisson process, photon-limited images | 5 / 5 | `test_s03_spatial_poisson_process_and_photon_imaging` | p02 (a–f) |
| **S4** | superposition, thinning, marking | 12 / 12 | `test_s04_superposition_thinning_marking` | p02 (g–h) |
| **S5** | compound Poisson process, six mark families | 36 / 36 | `test_s05_compound_poisson_mark_families` | p03 |
| **S6** | mixed Poisson laws, Cox processes | 9 / 9 | `test_s06_mixed_poisson_and_cox_processes` | p04 (a–d) |
| **S7** | shot noise (filtered Poisson process) | 9 / 9 | `test_s07_shot_noise` | p04 (e–h) |
| **S8** | Lévy view: gamma process, Dirichlet process | 10 / 10 | `test_s08_levy_gamma_process_and_dirichlet_process` | p05 |
| **S9** | Hawkes self-exciting process | 10 / 10 | `test_s09_hawkes_process` | p06 |
| **S10** | discrete renewal steps of the segmentation | 17 / 17 | `test_s10_renewal_steps` | p07 |
| **S11** | image-formation noise models | 22 / 22 | `test_s11_imaging_noise_models` | p08 |
|  | **all scenarios** | **146 / 146** | `python -m pytest python/tests/test_poisson_family.py` |  |
<!-- END:poisson_scenarios -->

Every check compares a simulated quantity with its closed form, at five to six standard errors (or
the 0.01 % point of the Kolmogorov–Smirnov statistic) for the sample size used; exact identities
hold to 1e-12. The smoke tests run each scenario at a quarter of its size and require every check to
hold; the list of all 146 checks is in [Sect. 10.14](docs/10_poisson_family.md#1014-every-check).

### From the Poisson process to the compound Poisson process

![Poisson processes](docs/figures/poisson/p01_poisson_processes.png)

**S1 – S2.** A homogeneous Poisson process of rate λ has independent Poisson increments,
exponential gaps, and — given the number of points — uniformly scattered points; the two
constructions of `processes.py` (exponential gaps, uniform order statistics) both give E N(T) = Var
N(T) = λT = 10 (10.00 / 10.04 and 10.02 / 10.17 over 4000 paths, panels a–c). With a varying intensity
λ(t) the counts are Poisson with mean Λ(t) = ∫λ. Thinning (Lewis and Shedler) keeps the points of a
faster process under the curve (panel d, acceptance 0.5727 against Λ(T)/(λmax T) = 0.5714), the time
change maps a unit-rate process through Λ⁻¹, and the arrival times follow λ(t)/Λ(T) (panel e,
120,294 arrivals). Conversely the **time-rescaling theorem** turns the gaps of any intensity back into
Exp(1) gaps (panel f), the basis of goodness-of-fit tests for models of event times.

![Spatial processes and operations](docs/figures/poisson/p02_spatial_and_operations.png)

**S3 – S4.** In the image plane the counts of disjoint pixels are independent Poisson variables: a
photon-limited image is one realisation (panels a–d, 0.1 to 100 photons per pixel at full
brightness — the noise model of the method in its rawest form). A homogeneous planar pattern has mean
nearest-neighbour distance 1/(2√ρ) (0.7090 measured for 0.7071, panels e–f). Superposition adds rates,
independent thinning splits a process into **independent** processes, and marking gives independent
colour classes; the independence is special to the Poisson count — splitting a fixed number of points
makes the parts exactly anti-correlated (panel h: −0.002 against −1.000). Marking and adding the marks
gives the compound Poisson process.

![Compound Poisson families](docs/figures/poisson/p03_compound_families.png)

**S5.** For $`Y = \sum_{i \le N} D_i`$ every cumulant is $`\lambda\,\mathbb E[D^m]`$ and the characteristic function is
$`\exp(\lambda(\varphi_D(u) - 1))`$ (panel h). The mark law decides the law of $`Y`$: degenerate marks give the
scaled Poisson law of the noise model, Gaussian marks the article's CPP (a Poisson mixture of
Gaussians with an atom $`e^{-\lambda}`$ at 0), gamma marks the Tweedie law (the gain of an EMCCD register),
geometric marks the Pólya–Aeppli law, logarithmic marks the negative binomial and ±1 marks the Skellam
law. The Panjer recursion reproduces the Pólya–Aeppli and negative-binomial closed forms to 1.4e-16, the
FFT of the characteristic function reproduces the recursion to 4e-17 and the Skellam law to 1.1e-16,
and 100,000 draws of each family match their law (all 36 checks).

### Random intensity, filtering, infinite activity, self-excitation

![Mixed, Cox and shot noise](docs/figures/poisson/p04_mixed_cox_and_shot_noise.png)

**S6 – S7.** A random mean over-disperses the counts: a gamma-distributed mean gives the negative
binomial with the quadratic variance m + m²/L (100.08 measured for 100, panel a), and a log-Gaussian
intensity field (a Cox process) clusters the points (panels b–c), so that the variance-to-mean ratio of
the counts grows with the window — 2.0 for a pixel, 48.6 for 8 × 8 windows (46.3 measured, panel
d) — where a Poisson process keeps 1. Filtering marked impulses gives **shot noise**: Campbell's theorem gives
every cumulant, λ E[Dᵐ] ∫hᵐ, and the autocorrelation (panels e–f); the skewness falls as λ^(−1/2) and
the noise becomes Gaussian at high rates (panel g). Photon noise blurred after detection is not white
(panel h: neighbour correlation 0.582) — the case the method's denoiser has to be told about (below).

![Levy view](docs/figures/poisson/p05_levy_and_dirichlet.png)

**S8 — from the CPP to the Dirichlet process.** A Lévy process with a finite Lévy measure is a CPP;
the gamma process, with the infinite measure a x⁻¹e^(−bx) dx, is the limit of the CPPs of its jumps
larger than ε (panels a–b: at ε = 10⁻³ Γ(1) has mean 1.996 and variance 1.923 for 2 and 2).
**Normalising its jumps gives the Dirichlet process** (Ferguson 1973): the ranked weights agree with
stick breaking (panel c), E Σw² = 1/(1 + α) (0.5039 and 0.5032 for 0.5) and the expected largest weight is the
Golomb–Dickman constant 0.6243 (0.6282 and 0.6261). The weak-limit prior of the HDP-CPP,
β ~ Dir(γ/K, …, γ/K), is this normalised gamma process observed on K = 12 cells (E Σβ² = 0.5417,
measured 0.5417, panel d): the cluster weights of the method are a normalised limit of compound Poisson
processes.

![Hawkes process](docs/figures/poisson/p06_hawkes.png)

**S9.** In a Hawkes process every event raises the intensity (panel a). Every immigrant starts a
cluster whose size has the Borel law (panel c), so on long windows the count is a **compound Poisson
count with Borel marks**: rate μ/(1 − n) = 2 (2.007 by Ogata's thinning, 2.005 by the branching
construction) and Fano factor 1/(1 − n)² = 4, reached along the exact curve of the exponential kernel
(panel b). In a single-photon detector the offspring are afterpulses: the noise model "afterpulse"
below, with variance x/(1 − n)².

### Back to the method: the steps of the segmentation and the noise of the image

![Renewal steps](docs/figures/poisson/p07_renewal_steps.png)

**S10 — the steps of the segmentation.** Along the frequency bins of the filter the HDP-CPP places its
cluster boundaries by a discrete renewal process. Three step laws with the same mean: the article's
1 + Poisson(λ), the geometric step of the HDP-HMM, and the **negative binomial** 1 + NB(r, r/(r + λ)),
which connects them (r = 1 is geometric, r → ∞ Poisson). Their hazards show the difference (panel b):
the geometric step forgets how long a segment has lasted, the Poisson step ends it more and more
surely, so the Poisson step segments most regularly (standard deviation of the number of segments on
60 bins 1.70 against 3.33, panel d). The negative-binomial step is now part of the model —
`HDPCPPConfig(duration="negbin", nb_shape=r)` in Python, `hc_hdpcpp_config('duration', 'negbin')` in
MATLAB — in the duration tables of the backward messages (checked against the sum over all paths and
against MATLAB to 1.8e-14), the completion of the censored last segment and the conjugate update; with
`nb_learn_shape=True` the shape of every cluster is sampled with p integrated out, so the data choose
between memoryless and CPP-like steps.

![Duration study](docs/figures/poisson/p10_duration_study.png)

**What the step law changes.** On synthetic noisy segmentations of 100 bins (60 data sets per true
law) the step law matters: every prior over-segments, the Poisson step most when the segments have no
typical width (16.1 segments too many on geometric steps), and the negative-binomial step with a
learned shape is the best or within 0.0006 of the best Brier score for every true law:

<!-- BEGIN:poisson_durations_synthetic -->
| true steps | fitted step law | Brier score ± s.e. | boundary F1 | segment-count error | true segments | mean learned r |
|---|---|---|---|---|---|---|
| 1 + Poisson(λ) | Poisson steps (HDP-CPP) | 0.0447 ± 0.0024 | 0.901 | +6.46 | 13.2 |  |
|  | NB steps, r = 4 | 0.0392 ± 0.0020 | 0.899 | +2.84 | 13.2 |  |
|  | NB steps, r learned | **0.0376** ± 0.0020 | 0.894 | +1.88 | 13.2 | 15.4 |
|  | geometric steps (HDP-HMM) | 0.0594 ± 0.0025 | 0.870 | +9.65 | 13.2 |  |
| 1 + NB(r = 4) | Poisson steps (HDP-CPP) | 0.0645 ± 0.0031 | 0.845 | +10.48 | 13.2 |  |
|  | NB steps, r = 4 | 0.0463 ± 0.0026 | 0.849 | +3.02 | 13.2 |  |
|  | NB steps, r learned | **0.0457** ± 0.0027 | 0.847 | +2.09 | 13.2 | 12.8 |
|  | geometric steps (HDP-HMM) | 0.0617 ± 0.0028 | 0.845 | +8.55 | 13.2 |  |
| geometric | Poisson steps (HDP-CPP) | 0.0932 ± 0.0048 | 0.803 | +16.11 | 13.7 |  |
|  | NB steps, r = 4 | **0.0529** ± 0.0037 | 0.826 | +2.48 | 13.7 |  |
|  | NB steps, r learned | 0.0535 ± 0.0037 | 0.823 | +1.60 | 13.7 | 11.8 |
|  | geometric steps (HDP-HMM) | 0.0638 ± 0.0045 | 0.836 | +7.31 | 13.7 |  |
<!-- END:poisson_durations_synthetic -->

In the learning of the filters (panels d–f) the step law does not matter: the 28 training pairs fix
every boundary of the pass band and the transition, and the four laws learn the same filter (mean
LL-path PSNRs within 0.0002 dB at ×2; at ×3 one stop-band boundary is uncertain and the spread between seeds,
0.006 dB, exceeds the difference between the laws). [Sect. 10.12](docs/10_poisson_family.md#1012-the-step-law-of-the-segmentation)
has the table.

![Imaging noise models](docs/figures/poisson/p08_imaging_noise.png)

**S11 — the noise of the image.** Six members of the family as image noise: Poisson, Poisson with
Gaussian read noise, the EMCCD gain (compound Poisson–exponential), a gamma-mixed Poisson count
(negative binomial, quadratic variance), afterpulsing (CPP with Borel marks) and shot noise filtered by
a Gaussian h (correlated across pixels). For the compound laws only the dispersion E[D²]/E[D] enters
the variance, so the generalised Anscombe transform with that dispersion stabilises them; the mixed
law needs Anscombe's negative-binomial transform, here with an exact unbiased inverse tabulated from
its pmf (panel b: unit variance for the matched transforms; panel c: the Poisson transform (a = 1)
leaves variance 2 for the EMCCD and afterpulsing models and up to 5.4 for the mixed law).

![Noise study](docs/figures/poisson/p09_noise_study.png)

**The six noise models through the up-scaling** (Set5 + Set14, ×2, ideal model; PSNR / SSIM against
the clean HR image):

<!-- BEGIN:poisson_noise -->
| Noise on the LR image (Set5 + Set14, ×2) | LR PSNR | bicubic | HDP-CPP, no denoising | HDP-CPP + Poisson GAT (a = 1) | HDP-CPP + matched transform | matched transform |
|---|---|---|---|---|---|---|
| Poisson | 27.60 | 27.00 / 0.671 | 26.34 / 0.633 | **28.52** / 0.768 | **28.52** / 0.768 | GAT a = 1 |
| Poisson–Gaussian, σr = 4 | 27.02 | 26.64 / 0.650 | 25.93 / 0.609 | 28.17 / 0.745 | **28.28** / 0.760 | GAT a = 1, σr = 4 |
| EMCCD: compound Poisson–exponential, g = 1 | 24.60 | 25.02 / 0.573 | 24.09 / 0.527 | 26.14 / 0.629 | **27.24** / 0.721 | GAT a = 2 |
| mixed Poisson (gamma), L = 50 | 21.87 | 22.97 / 0.499 | 21.88 / 0.455 | 23.41 / 0.518 | **25.95** / 0.670 | NB VST L = 50 |
| afterpulsing: Hawkes / Borel clusters, n = 0.3 | 24.51 | 24.95 / 0.569 | 24.01 / 0.523 | 26.05 / 0.624 | **27.22** / 0.719 | GAT a = 2.04 |
| filtered shot noise, a = 4, Gaussian h of σ = 0.7 px | 29.28 | 27.19 / 0.734 | 27.28 / 0.733 | 27.23 / 0.743 | **28.11** / 0.785 | GAT a = 0.67 |
<!-- END:poisson_noise -->

<!-- BEGIN:poisson_noise_white -->
Filtered shot noise with the matched variance but the white-noise sub-band power: 27.49 dB / 0.753, against 28.11 dB with the sub-band power of its covariance and 27.28 dB without denoising.
<!-- END:poisson_noise_white -->

The matched transform beats the Poisson assumption wherever the two differ — by 1.11 dB for the EMCCD
gain, 1.18 dB for afterpulsing and 2.54 dB for the mixed law — and raises the PSNR by 2.18–4.07 dB
over the up-scaling without denoising for the five models with independent pixels. Two compound laws
with different marks and the same dispersion (EMCCD 2, afterpulsing 2.04) gain the same (3.16 and
3.22 dB). Correlated noise needs its covariance: with the sub-band noise power that Campbell's theorem
gives, the filtered shot noise gains 0.83 dB; with the white-noise power, 0.21 dB.

**A correction from this study.** The closed-form inverse of the Anscombe transform grows without
bound below $`D = 2\sqrt{3/8}`$, and denoised dark pixels can fall there; the earlier implementation
returned large values for them. The inverse is now held at zero below that point (no mean has a
smaller expected transform), in Python and MATLAB; the noise results of
[chapter 5](docs/05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter) were
measured again and rose by 0.06–0.08 dB at a = 0.25 and a = 1.

## Using it from Python and MATLAB

**Python** (3.9 or newer, NumPy, SciPy, Pillow). In a clone of the repository, `python -m pip install .` installs the package, `-e ".[experiments]"` a version to work on with
Matplotlib and pytest.

```bash
dwt-hdpcpp upscale photo.jpg --scale 3                                   # colour stays colour; --gray for the luma only
dwt-hdpcpp evaluate data/test_images/camera.png                          # shrink, up-scale, PSNR / SSIM of five methods
dwt-hdpcpp benchmark --banks test_images synthetic                       # the same for whole image banks
dwt-hdpcpp train --images my_photos/ --fast --output my_model.npz        # your own model
python -m pytest                                                         # the tests
```

```python
from dwt_hdpcpp import Model, psnr, quantize, segment
from dwt_hdpcpp.datasets import example_image, lr_hr

model = Model.bundled(2, "ideal")                     # or Model.load("my_model.npz")
X, Y = lr_hr(example_image("camera"), 2, "ideal")     # HR luma -> LR image (ideal LPF, decimation)
out = quantize(model.upscale(X))                       # HDP-CPP
print(psnr(Y, out, 2), model.last_rho)                 # PSNR; share of every detail band that the image confirmed

s = segment([1.1, 0.9, 1.0, 1.2, 0.8, 5.1, 4.9, 5.0, 5.2, 4.8])      # the same sampler on any signal
print(s.changes())                                                   # where it changes, and how surely
```

The notebook [`quickstart.ipynb`](notebooks/quickstart.ipynb) shows these with pictures, [`examples/`](examples) has five short scripts.

**MATLAB / Octave** (no toolbox needed):

```matlab
cd matlab; setup_paths
model = hc_load_model('../models/hdpcpp_ideal_x2.mat');
Y = double(imread('../data/test_images/camera.png'));
[X, Y] = hc_lr_hr(Y, 2, 'ideal');
out = hc_quantize(hc_upscale(model, X));
fprintf('%.2f dB\n', hc_psnr(Y, out, 2));
run_all_tests                                        % parity with Python and the smoke test
```

Use the model whose degradation matches how the LR image was made: the learned filter inverts that
degradation. Guides: [Python](docs/07_python_guide.md), [MATLAB](docs/08_matlab_guide.md).

## How the method works

| Stage | Article | Python ([`dwt_hdpcpp`](python/dwt_hdpcpp)) | MATLAB ([`matlab/core`](matlab/core)) |
|---|---|---|---|
| Image formation: ideal LPF at π/s and decimation; LR image = LL sub-band of the HR image | Fig. 1, Sect. 2 | `degradation`, `dwt.wzp` | `hc_degrade`, `hc_wzp` |
| Symmetric s-band filter bank described by its frequency-domain coefficients | Fig. 2, steps 3–4 | `filters.FilterSpec`, `filters.modulated_bank` | `hc_filter_spec`, `hc_modulated_bank` |
| Daub-8 start and two-state seed, N_BLUE(9, 8) / N_RED(9, 21) | Fig. 2 (beginning stage), Fig. 3(c), Eq. (2) | `filters.daub8_start`, `filters.two_state_seed` | `hc_daub8_start`, `hc_two_state_seed` |
| 2D-DWT, inverse 2D-DWT, two-level decomposition as sparse operators | Fig. 2, steps 1–2 | `dwt` | `hc_dwt2`, `hc_idwt2` |
| Highest-PSNR coefficients of each LR–HR pair (Levenberg–Marquardt, Laplace precision) | Fig. 2, steps 5–8 | `filter_learning.lm_fit` | `hc_lm_fit` |
| HDP-CPP: clusters tied by a compound Poisson process; blocked Gibbs sampling; CRP seating | Eqs. (1)–(13), Fig. 2 steps 8–9, Fig. 6 | `hdpcpp`, `hdp` | `hc_hdpcpp_*`, `hc_crp_seat`, `hc_crt` |
| Sequential learning over the image bank, symmetrising step | Fig. 2 step 10, Fig. 7 | `filter_learning.learn_filter` | `hc_learn_filter` |
| Inter-scale HDP: mixture of Gaussian operators shared by relations 2 → 1 and 1 → 0 | Sect. 2, Fig. 8 | `interscale` | `hc_train_interscale`, `hc_interscale_predict` |
| Level-0 sub-bands, self-validation across scales, inverse 2D-DWT | Fig. 8, Fig. 2 (end stage) | `model.Model.upscale` | `hc_upscale` |
| Corrected gains for soft images and for bicubic LR images (optional) | [Theorem 19](docs/11_mathematics.md#1119-self-validation-across-scales) | `upscale(gains=…)`, `Model.calibrate` | `hc_validated_gains`, `hc_calibrate` |
| Compound-Poisson noise removal; Gaussian post-filter | Sect. 2–3, Eq. (2) | `denoise` | `hc_denoise`, `hc_post_filter` |
| The Poisson family: scenarios S1–S11, negative-binomial steps, noise models and matched transforms | [chapter 10](docs/10_poisson_family.md) | `poisson`, `hdpcpp` (`duration="negbin"`), `denoise.denoise_vst` | `hc_hdpcpp_*` (`'negbin'`) |
| Exact risk, best filters, sufficient statistics, exact sweep, transforms matched to the marks, blind noise estimate | [chapter 11](docs/11_mathematics.md) | `theory`, `native` (sampler in C) | `hc_exact_risk`, `hc_pair_statistics`, `hc_ls_filter`, `hc_sample_weights`, `hc_matched_vst`, `hc_estimate_noise` |
| Tagged synthetic images and random fields with known covariance | [chapter 12](docs/12_synthetic_data.md) | `synthetic` | images in `data/synthetic` |

The [methodology](docs/02_methodology.md) derives every step;
[the walkthrough](docs/03_algorithm_walkthrough.md) follows one image through the method with the
trained model:

![Filter learning](docs/figures/fig04_filter_learning.png)

*Learning the ×2 filter. (a, b) The highest-PSNR coefficients of the 28 pairs (grey), the
Daub-8 start and the HDP-CPP posterior mean; vertical lines are the segment boundaries of the
compound Poisson process (height = posterior probability). (c, d) The posterior mean after every
pair of the sequential learning.*

![Inter-scale atoms](docs/figures/fig08_interscale_atoms.png)

*The inter-scale HDP. (a) Mean coarse-scale pattern of each atom and its share of the training
pixels; (b) both scale relations use the same atoms; (c) strength of each atom's Gaussian operator
per detail band.*

## Documentation

| Chapter | Contents |
|---|---|
| [1. Problem and overview](docs/01_problem_and_overview.md) | super-resolution as sub-band estimation, the method in one paragraph, target regime, vocabulary |
| [2. Methodology](docs/02_methodology.md) | every equation: filter bank, start and seed, sparse 2D-DWT, highest-PSNR coefficients, HDP-CPP, blocked Gibbs sampling, sequential learning, inter-scale HDP, self-validation, noise, complexity |
| [3. Algorithm walkthrough](docs/03_algorithm_walkthrough.md) | one image through every step, with figures from the trained models |
| [4. Implementation details](docs/04_implementation_details.md) | article → code mapping, design decisions, hyper-parameters, numerics, Python–MATLAB parity |
| [5. Experiments and ablation](docs/05_experiments_and_ablation.md) | protocol, results on the four image banks, published values, test images, self-validation, ablation, image-bank size and prior, Gibbs budget, noise, run time |
| [6. The compound Poisson process](docs/06_compound_poisson_process.md) | definition, moments, Poisson steps along the coefficients, the CPP as prior and as noise model |
| [7. Python guide](docs/07_python_guide.md) | installation, command line, library, training, reproduction |
| [8. MATLAB guide](docs/08_matlab_guide.md) | quick start, functions, training, tests |
| [9. Tests and smoke tests](docs/09_tests.md) | what every test checks |
| [10. The Poisson family](docs/10_poisson_family.md) | from the Poisson process to the HDP-CPP: eleven scenarios with closed-form checks, figures and smoke tests; negative-binomial steps; the step-law and noise-model studies |
| [11. The mathematics of the method](docs/11_mathematics.md) | 20 results with proofs: compound Poisson laws, matched transforms, prior and exact posterior, an exact Gibbs sweep, exact risk and best filters, learning curves, blind noise, truncation, self-validation, the closest tight frame |
| [12. Synthetic data](docs/12_synthetic_data.md) | the data tags, the random fields with their covariances, the image set, and experiments E0–E11 |
| [13. Reproducibility](docs/13_reproducibility.md) | one command that computes everything again and compares; levels, tolerances, what is fixed, the systems it was checked on, all steps |

Block diagrams of the complete workflow, the sequential learning, the blocked Gibbs sweep, the
graphical model, the inter-scale HDP and the level-0 generation are in
[`docs/diagrams`](docs/diagrams).

## Repository structure

```
python/dwt_hdpcpp/     library: filters, dwt, hdp, hdpcpp, filter_learning, interscale, denoise, model, segmentation,
                       evaluation, fetch, cli
python/dwt_hdpcpp/poisson/  the Poisson family: processes, compound, mixed, shot_noise, levy, hawkes, renewal,
                       imaging, scenarios (S1-S11), studies
python/dwt_hdpcpp/theory/   the theorems as functions: laws, stabilise, prior, exact, detect, risk, noise, scales
python/dwt_hdpcpp/synthetic/  random fields, the synthetic image set, data tags, experiments E0-E11
python/dwt_hdpcpp/native/   the sampler in C, compiled on first use
python/scripts/        fetch_data, train_models, run_experiments, make_figures, make_diagrams, make_tables, export_matlab,
                       run_poisson, figures_poisson, run_synthetic, figures_synthetic, make_animation
python/tests/          unit tests, end-to-end smoke tests, tests of the tools, the examples, the demo and the documents (pytest)
reproduce.py           computes the published results again and compares them; requirements-lock.txt, Dockerfile
examples/              five short scripts; notebooks/quickstart.ipynb: the same with pictures
web/                   the up-scaling in JavaScript and the page of the demo; docs/demo/index.html: the built page
matlab/core/           MATLAB / Octave implementation (hc_*.m)
matlab/demos/          quick start, walkthrough, training
matlab/tests/          parity with Python, smoke test
models/                four trained models (.npz for Python, .mat for MATLAB), filter-learning traces;
                       hdpcpp_syn_*: the same trained on synthetic images only
data/test_images/      16 redistributable grey test images and 7 colour images
data/synthetic/        68 synthetic images with a known law, manifest.csv
data/TAGS.csv          data tag of every file: synthetic, real, real+synthetic-noise, mixed, none
paper_results/         Tables 1-2 of the article, transcribed
results/               every measurement of chapter 5 (CSV); results/poisson: chapter 10; results/synthetic: chapter 12
docs/                  chapters 1-13, figures, block diagrams
.github/               tests and reproduction on GitHub machines, forms for issues
```

## Reproducing the results

`python reproduce.py` ([above](#reproduce-every-number-with-one-command), [chapter 13](docs/13_reproducibility.md)) computes the published results again in a copy and compares
them; the single scripts that write `results/`, `models/` and the figures are listed in [Sect. 7.5](docs/07_python_guide.md#75-reproducing-the-results).

The tables of this README and of chapters [5](docs/05_experiments_and_ablation.md),
[10](docs/10_poisson_family.md) and [12](docs/12_synthetic_data.md) are written by `make_tables.py` from `results/`; no number in
them is typed by hand. The rows of `results/synthetic` with the tag `synthetic` need no download at all.

## Citation

This repository — code, documentation, figures and experiments — is the work of
**Abdolvahab Khalili Sadaghiani**, its sole author. To cite it (GitHub: *Cite this repository*,
from [CITATION.cff](CITATION.cff)):

```bibtex
@software{KhaliliSadaghiani_HDPCPP_SR_2026,
  author  = {Khalili Sadaghiani, Abdolvahab},
  title   = {Single-image super-resolution based on hierarchical {Dirichlet} process using compound {Poisson} process: {Python} and {MATLAB} implementation},
  year    = {2026},
  url     = {https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process},
  license = {MIT}
}
```

The method itself is published in the article (its published author list):

```bibtex
@article{KhaliliSadaghiani2026HDPCPP,
  author  = {Khalili Sadaghiani, AbdolVahab and Sargolzaei, Hamid and Forouzandeh, Behjat},
  title   = {Novel computation-efficient single-image super-resolution based on hierarchical {Dirichlet} process using compound {Poisson} process},
  journal = {International Journal of Image and Graphics},
  volume  = {26},
  number  = {4},
  pages   = {2650027},
  year    = {2026},
  doi     = {10.1142/S0219467826500270}
}
```

## License

[MIT](LICENSE) © 2026 Abdolvahab Khalili Sadaghiani. The benchmark images (Set5, Set14, BSD100,
Urban100) and the T91 training images are not redistributed; `dwt-hdpcpp fetch` downloads them. The
test images of [`data/test_images`](data/test_images) are listed with their sources in
[data/README.md](data/README.md).

## Author

**Abdolvahab Khalili Sadaghiani** (sole author of this repository) — Department of Electrical
Engineering, Linköping University, Linköping, Sweden ·
[ORCID 0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768)
