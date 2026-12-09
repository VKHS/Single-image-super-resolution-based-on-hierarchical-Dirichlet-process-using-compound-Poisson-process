# Single-image super-resolution based on hierarchical Dirichlet process using compound Poisson process

**Abdolvahab Khalili Sadaghiani** · Department of Electrical Engineering, Linköping University ·
[ORCID 0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768)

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
  size; the compound-Poisson denoising inside the up-scaling gains 0.77–2.68 dB over bicubic
  interpolation of noisy images; the Gaussian post-filter helps only on noisy inputs
  ([chapter 5](docs/05_experiments_and_ablation.md)).
* **Fully documented:** the methodology with every equation of the article, a figure-by-figure
  walkthrough, the compound Poisson process from the ground up, the mapping from the article to the
  code, 53 Python tests including end-to-end smoke tests, and a MATLAB/Octave suite with a smoke
  test and 92 parity checks against Python (largest difference 3.3e-12 grey levels).

## Results measured in this repository

PSNR (dB) on the luma channel, mean over each image bank; left half: the article's ideal
degradation, right half: bicubic degradation (the standard benchmark LR images); HDP-CPP column:
PSNR / SSIM; "gain" = HDP-CPP − bicubic. Protocol in
[chapter 5](docs/05_experiments_and_ablation.md#51-protocol).

<!-- BEGIN:main_compact -->
| Scale | Image bank | *ideal degr.:* bicubic | ideal (DCT) | HDP-CPP LL | **HDP-CPP** | gain | *bicubic degr.:* bicubic | ideal (DCT) | HDP-CPP LL | **HDP-CPP** | gain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ×2 | Set5 | 34.19 | 35.54 | 35.15 | 35.34 / 0.940 | +1.15 | 33.65 | 34.51 | 35.21 | 35.60 / 0.948 | +1.95 |
| ×2 | Set14 | 30.56 | 31.61 | 31.28 | 31.50 / 0.890 | +0.93 | 30.23 | 30.81 | 31.40 | 31.71 / 0.899 | +1.48 |
| ×2 | B100 | 29.84 | 30.74 | 30.46 | 30.63 / 0.871 | +0.79 | 29.55 | 29.99 | 30.55 | 30.75 / 0.880 | +1.20 |
| ×2 | U100 | 27.16 | 28.10 | 27.81 | 28.07 / 0.860 | +0.91 | 26.87 | 27.33 | 27.91 | 28.21 / 0.874 | +1.34 |
| ×3 | Set5 | 30.72 | 31.61 | 31.34 | 31.37 / 0.872 | +0.64 | 30.39 | 30.92 | 31.42 | 31.55 / 0.884 | +1.16 |
| ×3 | Set14 | 27.76 | 28.45 | 28.24 | 28.34 / 0.789 | +0.58 | 27.54 | 27.92 | 28.32 | 28.44 / 0.802 | +0.90 |
| ×3 | B100 | 27.35 | 27.86 | 27.71 | 27.79 / 0.760 | +0.44 | 27.20 | 27.44 | 27.78 | 27.85 / 0.771 | +0.65 |
| ×3 | U100 | 24.63 | 25.20 | 25.02 | 25.12 / 0.747 | +0.50 | 24.46 | 24.73 | 25.09 | 25.19 / 0.763 | +0.74 |
<!-- END:main_compact -->

![PSNR gain over bicubic interpolation](docs/figures/fig12_benchmarks.png)

All methods with PSNR and SSIM, per scale and degradation, are in
[chapter 5](docs/05_experiments_and_ablation.md#52-results-on-the-four-image-banks); per-image values
in [`results/`](results).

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

## Quick start

**Python** (3.9+, NumPy, SciPy, Pillow):

```bash
git clone https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process.git
cd Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process
python -m pip install -e python

python -m dwt_hdpcpp upscale lr.png hr.png --scale 2 --degradation bicubic
python -m dwt_hdpcpp evaluate data/test_images/camera.png --scale 2      # degrade, up-scale, PSNR / SSIM
python -m pytest python/tests -q                                         # tests and smoke tests
```

```python
from dwt_hdpcpp import Model, psnr, quantize
from dwt_hdpcpp.datasets import example_image, lr_hr

model = Model.load("models/hdpcpp_ideal_x2.npz")
X, Y = lr_hr(example_image("camera"), 2, "ideal")     # HR luma -> LR image (ideal LPF, decimation)
out = quantize(model.upscale(X))                       # HDP-CPP
print(psnr(Y, out, 2))
```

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
| Compound-Poisson noise removal; Gaussian post-filter | Sect. 2–3, Eq. (2) | `denoise` | `hc_denoise`, `hc_post_filter` |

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

Block diagrams of the complete workflow, the sequential learning, the blocked Gibbs sweep, the
graphical model, the inter-scale HDP and the level-0 generation are in
[`docs/diagrams`](docs/diagrams).

## Repository structure

```
python/dwt_hdpcpp/     library: filters, dwt, hdp, hdpcpp, filter_learning, interscale, denoise, model, cli
python/scripts/        fetch_data, train_models, run_experiments, make_figures, make_diagrams, make_tables, export_matlab
python/tests/          unit tests and end-to-end smoke tests (pytest)
matlab/core/           MATLAB / Octave implementation (hc_*.m)
matlab/demos/          quick start, walkthrough, training
matlab/tests/          parity with Python, smoke test
models/                four trained models (.npz for Python, .mat for MATLAB), filter-learning traces
data/test_images/      16 redistributable grey test images and 7 colour images
paper_results/         Tables 1-2 of the article, transcribed
results/               every measurement of chapter 5 (CSV)
docs/                  chapters 1-9, figures, block diagrams
```

## Reproducing everything

```bash
python python/scripts/fetch_data.py               # T91 and Set5 / Set14 / BSD100 / Urban100 -> data/external/
python python/scripts/train_models.py             # the four models (about 19 min on one core)
python python/scripts/run_experiments.py all      # results/*.csv (about 80 min on one core)
python python/scripts/make_figures.py             # docs/figures
python python/scripts/make_diagrams.py            # docs/diagrams (Graphviz)
python python/scripts/make_tables.py              # every table of README and docs, from results/
python python/scripts/export_matlab.py            # models/*.mat and the MATLAB golden vectors
```

The tables of this README and of [chapter 5](docs/05_experiments_and_ablation.md) are written by
`make_tables.py` from `results/*.csv`; no number is typed by hand.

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
Urban100) and the T91 training images are not redistributed; `fetch_data.py` downloads them. The
test images of [`data/test_images`](data/test_images) are listed with their sources in
[data/README.md](data/README.md).

## Author

**Abdolvahab Khalili Sadaghiani** (sole author of this repository) — Department of Electrical
Engineering, Linköping University, Linköping, Sweden ·
[ORCID 0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768)
