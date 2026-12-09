# 1. Problem and overview

## 1.1 Super-resolution as sub-band estimation

Single-image super-resolution (SISR) reconstructs a high-resolution (HR) image from one
low-resolution (LR) image. "By assuming LR, a coarsely sampled image of the low pass filter (LPF)
operation follows by decimation … the decisive factor here is the ability to estimate the missing
data with the original HR signal by obtaining the detail signal" (Sect. 1, Fig. 1). In wavelet
terms: the LR image is the LL sub-band of the HR image's one-level DWT, and SISR is the estimation
of the three missing detail sub-bands LH-0, HL-0 and HH-0, followed by the inverse DWT.

![Problem definition](figures/fig01_problem_definition.png)

Two things decide the quality of the result:

1. **the filter bank** that maps the LL sub-band (the LR image) back to the HR grid — it decides how
   well the frequencies that the LR image does contain are restored;
2. **the detail sub-bands** — the frequencies the LR image does not contain.

The HDP-CPP method learns both from a small image bank, with two Bayesian nonparametric models.

## 1.2 The method in one paragraph

The frequency-domain coefficients of a symmetric 2D-DWT filter bank start from Daubechies-8 and a
two-state (blue / red) seed. For every LR–HR pair of a bank of 28 images, the highest-PSNR
coefficients of the pair are found; a hierarchical Dirichlet process ties the coefficients to
clusters whose spacing along the frequency axis is a compound Poisson process (HDP-CPP), and a
blocked Gibbs sampler (8000 sweeps per pair) learns the clusters, their values, the Poisson rates
and the hyper-parameters, pair after pair. The learned filter bank decomposes the LR image two
levels; an HDP mixture of Gaussian operators, shared by the two scale relations of the
decomposition (2 → 1 inside the LR image, 1 → 0 from LR to HR), predicts the level-0 detail
sub-bands; the inverse 2D-DWT with the LR image as the LL sub-band gives the HR image. Poisson
(compound-Poisson) noise is removed in the same wavelet domain.

## 1.3 Target regime

| Property | Value |
|---|---|
| Scales | ×2 (2-band filter bank, 16 taps) and ×3 (3-band filter bank, 23 taps) |
| Degradation | ideal low-pass at π/s + decimation (the article's protocol); MATLAB bicubic (standard benchmark) |
| Training data | an image bank of 28 LR–HR pairs (T91 images) — no large training set, no GPU |
| Learned parameters | 7 (×2) or 10 (×3) filter coefficients; 32 Gaussian operators (5 × 5 patch → each detail sub-band) with their gating laws |
| Test image banks | Set5, Set14, BSD100 (B-100), Urban100 (U-100) |
| Noise | optional compound-Poisson (Poisson–Gaussian) noise on the LR image |

## 1.4 Vocabulary: article ↔ code

| Article | Meaning in this implementation | Code |
|---|---|---|
| frequency-domain wavelet coefficients | amplitude samples $`A_k = A(\pi k/M)`$ of the symmetric scaling filter | `FilterSpec.half_to_amplitude` |
| 8-tap Daubechies (Daub-8), "predefined filter-banks" | start: Daub-8 magnitude on the grid (warped to π/s for ×3) | `filters.daub8_start` |
| two-state model, red / blue states (Eq. 2, Fig. 3) | seed of the clusters by Bayes' rule with $`N_\mathrm{BLUE}(9, 8)`$, $`N_\mathrm{RED}(9, 21)`$ | `filters.two_state_seed` |
| image-bank, "dual LR and HR images" | gallery of $`J = 28`$ LR–HR pairs | `datasets.gallery` |
| highest PSNR of the rebuilt HR image (Fig. 2 steps 6–8) | Levenberg–Marquardt fit of the coefficients of each pair | `filter_learning.lm_fit` |
| CPP, $`Y(n) = \sum_{i \le N(n)} D_i`$ | segment lengths $`1 + \mathrm{Poisson}(\lambda_k)`$ along the frequency axis; jumps between Gaussian cluster values | `hdpcpp.HDPCPP` |
| HDP, $`G_\mathrm{Red}`$, $`G_\mathrm{Blue}`$ \| $`G_0`$ (Eq. 6) | weak-limit HDP over the segment states, $`K = 12`$ | `hdpcpp.HDPCPP` |
| blocked Gibbs sampling, 8000 samples per iteration | 8000 sweeps per pair; segmentation sampled as one block | `HDPCPP.sweep`, `learn_filter` |
| update $`(\alpha, G)`$, $`(\mu, \sigma)`$, λ rate of CPP | steps 4–5, 2 and 3 of a sweep | `HDPCPP.sample_params` |
| CRP seating (Eqs. 10–13) | initial assignment of the first pair | `HDPCPP.crp_seat` |
| symmetrising the extracted filter | posterior coefficients → symmetric FIR filter, DC and alias zeros held | `FilterSpec.from_normalised` |
| decomposing the LR image two levels | two-level decomposition with the learned bank | `dwt.wavedec2`, `interscale.coarse_of` |
| mixture of Gaussian operators, inter-scale dependencies | HDP mixture of linear-Gaussian operators shared by the relations 2 → 1 and 1 → 0 | `interscale.train_interscale` |
| LH-0, HL-0, HH-0 sub-bands | level-0 detail coefficients of the residual (least squares) | `interscale.fit_detail_targets`, `InterscaleModel.predict` |
| inverse 2D-DWT to the HR image | synthesis with $`LL_0 = sX`$ | `model.Model.upscale` |
| Poisson noise, its removal | compound-Poisson image formation; Anscombe transform + two-state shrinkage | `degradation.compound_poisson_noise`, `denoise.denoise` |
| post-processing Gaussian filter | optional output low-pass, σ in HR pixels | `denoise.post_filter` |

## 1.5 Reading guide

* [Chapter 2](02_methodology.md) — the mathematics of every stage.
* [Chapter 3](03_algorithm_walkthrough.md) — the algorithm step by step on real images, figure by figure.
* [Chapter 4](04_implementation_details.md) — how the article maps to the code, and every design decision.
* [Chapter 5](05_experiments_and_ablation.md) — protocol, measured results, ablation and studies.
* [Chapter 6](06_compound_poisson_process.md) — the compound Poisson process from the ground up.
* [Chapters 7–9](07_python_guide.md) — Python and MATLAB guides, tests.
