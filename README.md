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
  size; the compound-Poisson denoising inside the up-scaling gains 0.84–2.68 dB over bicubic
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
  2.20 dB over the Poisson assumption.
* **Fully documented:** the methodology with every equation of the article, a figure-by-figure
  walkthrough, the compound Poisson process from the ground up, the mapping from the article to the
  code, 77 Python tests including end-to-end smoke tests, and a MATLAB/Octave suite with a smoke
  test and 96 parity checks against Python (largest difference 3.3e-12 grey levels).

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

**What the step law changes.** On synthetic noisy segmentations of 100 bins (ten data sets per true
law) the step law matters: every prior over-segments, the Poisson step most when the segments have no
typical width (18.1 segments too many on geometric steps), and the negative-binomial step with a
learned shape is the best or within 0.001 of the best Brier score for every true law:

<!-- BEGIN:poisson_durations_synthetic -->
| true steps | fitted step law | Brier score | boundary F1 | segment-count error | true segments | mean learned r |
|---|---|---|---|---|---|---|
| 1 + Poisson(λ) | Poisson steps (HDP-CPP) | 0.0428 | 0.917 | +5.63 | 12.6 |  |
|  | NB steps, r = 4 | 0.0398 | 0.870 | +3.05 | 12.6 |  |
|  | NB steps, r learned | **0.0357** | 0.880 | +1.29 | 12.6 | 15.2 |
|  | geometric steps (HDP-HMM) | 0.0535 | 0.859 | +7.51 | 12.6 |  |
| 1 + NB(r = 4) | Poisson steps (HDP-CPP) | 0.0763 | 0.737 | +12.25 | 12.3 |  |
|  | NB steps, r = 4 | 0.0469 | 0.822 | +3.02 | 12.3 |  |
|  | NB steps, r learned | **0.0461** | 0.811 | +2.36 | 12.3 | 12.3 |
|  | geometric steps (HDP-HMM) | 0.0657 | 0.753 | +8.67 | 12.3 |  |
| geometric | Poisson steps (HDP-CPP) | 0.0950 | 0.759 | +18.11 | 12.1 |  |
|  | NB steps, r = 4 | **0.0444** | 0.806 | +2.94 | 12.1 |  |
|  | NB steps, r learned | 0.0449 | 0.782 | +1.63 | 12.1 | 11.4 |
|  | geometric steps (HDP-HMM) | 0.0555 | 0.828 | +5.87 | 12.1 |  |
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
| Poisson | 27.60 | 27.00 / 0.671 | 26.34 / 0.633 | **28.39** / 0.753 | **28.39** / 0.753 | GAT a = 1 |
| Poisson–Gaussian, σr = 4 | 27.02 | 26.64 / 0.650 | 25.93 / 0.609 | 28.00 / 0.729 | **28.13** / 0.742 | GAT a = 1, σr = 4 |
| EMCCD: compound Poisson–exponential, g = 1 | 24.60 | 25.02 / 0.573 | 24.09 / 0.527 | 25.93 / 0.618 | **26.97** / 0.691 | GAT a = 2 |
| mixed Poisson (gamma), L = 50 | 21.87 | 22.97 / 0.499 | 21.88 / 0.455 | 23.25 / 0.511 | **25.45** / 0.625 | NB VST L = 50 |
| afterpulsing: Hawkes / Borel clusters, n = 0.3 | 24.51 | 24.95 / 0.569 | 24.01 / 0.523 | 25.84 / 0.613 | **26.93** / 0.687 | GAT a = 2.04 |
| filtered shot noise, a = 4, Gaussian h of σ = 0.7 px | 29.28 | 27.19 / 0.734 | 27.28 / 0.733 | 27.33 / 0.743 | **28.04** / 0.778 | GAT a = 0.67 |
<!-- END:poisson_noise -->

<!-- BEGIN:poisson_noise_white -->
Filtered shot noise with the matched variance but the white-noise sub-band power: 27.50 dB / 0.751, against 28.04 dB with the sub-band power of its covariance and 27.28 dB without denoising.
<!-- END:poisson_noise_white -->

The matched transform beats the Poisson assumption wherever the two differ — by 1.03 dB for the EMCCD
gain, 1.09 dB for afterpulsing and 2.20 dB for the mixed law — and raises the PSNR by 2.04–3.57 dB
over the up-scaling without denoising for the five models with independent pixels. Two compound laws
with different marks and the same dispersion (EMCCD 2, afterpulsing 2.04) gain the same (2.88 and
2.92 dB). Correlated noise needs its covariance: with the sub-band noise power that Campbell's theorem
gives, the filtered shot noise gains 0.76 dB; with the white-noise power, 0.22 dB.

**A correction from this study.** The closed-form inverse of the Anscombe transform grows without
bound below $`D = 2\sqrt{3/8}`$, and denoised dark pixels can fall there; the earlier implementation
returned large values for them. The inverse is now held at zero below that point (no mean has a
smaller expected transform), in Python and MATLAB; the noise results of
[chapter 5](docs/05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter) were
measured again and rose by 0.06–0.08 dB at a = 0.25 and a = 1.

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
| The Poisson family: scenarios S1–S11, negative-binomial steps, noise models and matched transforms | [chapter 10](docs/10_poisson_family.md) | `poisson`, `hdpcpp` (`duration="negbin"`), `denoise.denoise_vst` | `hc_hdpcpp_*` (`'negbin'`) |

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

Block diagrams of the complete workflow, the sequential learning, the blocked Gibbs sweep, the
graphical model, the inter-scale HDP and the level-0 generation are in
[`docs/diagrams`](docs/diagrams).

## Repository structure

```
python/dwt_hdpcpp/     library: filters, dwt, hdp, hdpcpp, filter_learning, interscale, denoise, model, cli
python/dwt_hdpcpp/poisson/  the Poisson family: processes, compound, mixed, shot_noise, levy, hawkes, renewal,
                       imaging, scenarios (S1-S11), studies
python/scripts/        fetch_data, train_models, run_experiments, make_figures, make_diagrams, make_tables, export_matlab,
                       run_poisson, figures_poisson
python/tests/          unit tests and end-to-end smoke tests (pytest)
matlab/core/           MATLAB / Octave implementation (hc_*.m)
matlab/demos/          quick start, walkthrough, training
matlab/tests/          parity with Python, smoke test
models/                four trained models (.npz for Python, .mat for MATLAB), filter-learning traces
data/test_images/      16 redistributable grey test images and 7 colour images
paper_results/         Tables 1-2 of the article, transcribed
results/               every measurement of chapter 5 (CSV); results/poisson: chapter 10
docs/                  chapters 1-10, figures, block diagrams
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
python python/scripts/run_poisson.py all          # results/poisson/*.csv: the Poisson family (about 20 min)
python python/scripts/figures_poisson.py          # docs/figures/poisson
```

The tables of this README and of chapters [5](docs/05_experiments_and_ablation.md) and
[10](docs/10_poisson_family.md) are written by `make_tables.py` from `results/`; no number in them is
typed by hand.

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
