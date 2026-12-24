# Measured results

All files are written by [`python/scripts/run_experiments.py`](../python/scripts/run_experiments.py)
with the bundled models of [`models/`](../models). Protocol: HR luma (BT.601 of MATLAB `rgb2ycbcr`,
rounded; single-channel files on raw intensity), cropped to a multiple of the scale $`s`$; LR image =
degradation rounded to 8 bits; outputs rounded to 8 bits; PSNR and SSIM on the luma with an
$`s`$-pixel border excluded; `seconds` = wall-clock time of one up-scaling on one CPU thread
(training excluded).

`python reproduce.py --level full` computes all of them again and compares ([chapter 13](../docs/13_reproducibility.md)).

The last column of every table, `data_tag`, says what a row was measured on: `real`, `synthetic`, `real+synthetic-noise` or, for a mean over
several, `mixed` ([data/TAGS.csv](../data/TAGS.csv), [Sect. 12.1](../docs/12_synthetic_data.md#121-the-tags)).

| File | Part | Contents |
|---|---|---|
| `main_results.csv` | `main` | per image: Set5, Set14, B100, U100 × (×2, ×3) × (ideal, bicubic degradation) × 6 methods: PSNR, SSIM, seconds, mean ρ |
| `main_results_x2.csv`, `main_results_x3.csv` | `main` | the same, per scale |
| `main_summary.csv` | `main`, `summary` | means per image bank, scale, degradation and method |
| `test_images.csv`, `test_images_summary.csv` | `testimages` | the 16 redistributable test images of `data/test_images`, all scales and degradations |
| `ablation_results.csv`, `ablation.csv` | `ablation` | 12 variants and 2 reference methods on Set14 + B100 (×2, both degradations): per image and mean |
| `gallery_size_results.csv`, `gallery_size.csv` | `gallery` | image-bank size J = 1 … 91: per image and mean, learned coefficients |
| `gibbs_budget.csv` | `budget` | 10 … 8000 sweeps per pair, 3 seeds: PSNR of the LL path, coefficients, posterior s.d., boundary probabilities |
| `prior_vs_bank_size.csv` | `prior` | prior of the filter (pooled least squares, HDP-CPP, HDP-HMM) × image-bank size J = 1 … 28, 3 seeds: PSNR of the LL path, coefficients |
| `noise_results.csv`, `noise.csv` | `noise` | compound-Poisson noise on the LR image (four settings) × five pipelines |
| `noise_bank.csv` | `noisebank` | noise removal with the learned bank and with its closest tight frame: four models × three noise settings, Set5 + Set14, mean per setting |
| `post_filter.csv` | `noise` | Gaussian post-filter σ on clean and noisy inputs |
| `self_validation.csv` | `selfval` | per image and band: ρ of relation 2 → 1, best ρ of relation 1 → 0, gain with and without self-validation |

The Poisson family ([chapter 10](../docs/10_poisson_family.md)) is written by
[`python/scripts/run_poisson.py`](../python/scripts/run_poisson.py) to [`poisson/`](poisson):

| File | Part | Contents |
|---|---|---|
| `poisson/scenarios.csv` | `scenarios` | every closed-form check of the scenarios S1–S11 at full size: quantity, theory, measured value, error, tolerance, holds |
| `poisson/scenario_summary.csv` | `scenarios` | checks and checks that hold per scenario, run time |
| `poisson/durations_filter.csv` | `filter` | filter learning (×2 ideal, ×2 bicubic, ×3 ideal) × four step laws × 3 seeds: PSNR of the LL path on Set5 + Set14, segments, states, shapes and rates of the occupied clusters, boundary probabilities, coefficients |
| `poisson/noise_family.csv`, `poisson/noise_family_summary.csv` | `noise` | six noise models on the LR images of Set5 + Set14 × four (five) up-scalings: per image and mean |

The experiments on synthetic data ([chapter 12](../docs/12_synthetic_data.md)) are written by
[`python/scripts/run_synthetic.py`](../python/scripts/run_synthetic.py) to [`synthetic/`](synthetic); the names end in `_real` where the
images are real:

| File | Study | Contents |
|---|---|---|
| `synthetic/e00_covariance.csv` | E0 | covariance of ten random fields at nine displacements: measured, closed form, standard error |
| `synthetic/e01_*.csv` | E1 | Poisson limit and its bounds; marks recovered from the sum; tails by tilting; normal limit; Haar coefficients |
| `synthetic/e02_stabilised_variance.csv`, `e02_offset_from_flat_field.csv`, `e02_low_count_denoising.csv` | E2 | variance after the square-root transform with both offsets, exact and simulated; the matched offset from flat fields; PSNR of the denoising at low counts |
| `synthetic/e03_geweke.csv`, `e03_restart_test.csv`, `e03_exact_posterior.csv` | E3 | the sampler against the prior (one long chain; independent runs with histograms of the prior distribution function) and against posteriors computed by enumeration; exact updates and those of release 1.0 |
| `synthetic/e03_truncation.csv`, `e03_atoms_real.csv` | E3 | distance between the model with K atoms and the Dirichlet process, exact; T91 filters learned with 4 to 48 atoms |
| `synthetic/e03_filters_real.csv`, `e03_speed.csv` | E3 | T91 filters under both updates; time per sweep in Python and C |
| `synthetic/e04_*.csv` | E4 | detection of a step: closed form, simulation, exact posterior of the full model; Bayes factors of the learned filters (real); HDP-CPP against the best linear estimate |
| `synthetic/e05_*.csv` | E5 | step laws fitted to 180 synthetic segmentations; information per step; law of a segment visited once |
| `synthetic/e06_exact_risk.csv`, `e06_optimal_filters.csv`, `e06_t91_spectrum_real.csv` | E6 | exact and measured error of five up-scalers on eleven fields; filters computed from covariances and their loss on T91; spectrum of the T91 images |
| `synthetic/e07_learning_curves.csv`, `e07_learning_rates.csv` | E7 | excess error of five estimators of the filter from 1 to 64 pairs; the rates of Theorem 15 |
| `synthetic/e07_gallery_rate_real.csv`, `e07_pair_weights_real.csv` | E7 | the learning curve on T91; T91 filters with both weightings of the pairs, judged by pooled error and by mean PSNR |
| `synthetic/e08_gaussian_twins.csv` | E8 | errors on images with edges and on Gaussian fields with the same covariance |
| `synthetic/e09_*.csv` | E9 | dispersion and read noise estimated from one image; blind up-scaling of synthetic and real images |
| `synthetic/e10_benchmark.csv`, `e10_transfer_to_real_images.csv` | E10 | the synthetic test set; models trained on synthetic or real pairs, on Set5, Set14 and B100 |
| `synthetic/e11_self_validation.csv`, `e11_self_validation_real.csv` | E11 | gain found by self-validation, best gain and PSNR change per image and band, with the two corrections of the gains: synthetic fields at five blurs; Set5, Set14, B100 and U100 (×2, ×3, both degradations) |

Methods: `bicubic`, `lanczos3` (MATLAB `imresize`), `ideal` (DCT zero padding, the exact inverse of
the ideal degradation on its pass band), `start` (wavelet zero padding with the Daub-8 start),
`hdpcpp_ll` (LL path with the learned filter), `hdpcpp` (full method).
