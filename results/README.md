# Measured results

All files are written by [`python/scripts/run_experiments.py`](../python/scripts/run_experiments.py)
with the bundled models of [`models/`](../models). Protocol: HR luma (BT.601 of MATLAB `rgb2ycbcr`,
rounded; single-channel files on raw intensity), cropped to a multiple of the scale $`s`$; LR image =
degradation rounded to 8 bits; outputs rounded to 8 bits; PSNR and SSIM on the luma with an
$`s`$-pixel border excluded; `seconds` = wall-clock time of one up-scaling on one CPU thread
(training excluded).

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
| `post_filter.csv` | `noise` | Gaussian post-filter σ on clean and noisy inputs |
| `self_validation.csv` | `selfval` | per image and band: ρ of relation 2 → 1, best ρ of relation 1 → 0, gain with and without self-validation |

The Poisson family ([chapter 10](../docs/10_poisson_family.md)) is written by
[`python/scripts/run_poisson.py`](../python/scripts/run_poisson.py) to [`poisson/`](poisson):

| File | Part | Contents |
|---|---|---|
| `poisson/scenarios.csv` | `scenarios` | every closed-form check of the scenarios S1–S11 at full size: quantity, theory, measured value, error, tolerance, holds |
| `poisson/scenario_summary.csv` | `scenarios` | checks and checks that hold per scenario, run time |
| `poisson/durations_synthetic.csv` | `synthetic` | three true step laws × 10 synthetic data sets × four fitted step laws: Brier score, boundary F1, segment-count error, mean learned shape, seconds |
| `poisson/durations_filter.csv` | `filter` | filter learning (×2 ideal, ×2 bicubic, ×3 ideal) × four step laws × 3 seeds: PSNR of the LL path on Set5 + Set14, segments, states, shapes and rates of the occupied clusters, boundary probabilities, coefficients |
| `poisson/noise_family.csv`, `poisson/noise_family_summary.csv` | `noise` | six noise models on the LR images of Set5 + Set14 × four (five) up-scalings: per image and mean |

Methods: `bicubic`, `lanczos3` (MATLAB `imresize`), `ideal` (DCT zero padding, the exact inverse of
the ideal degradation on its pass band), `start` (wavelet zero padding with the Daub-8 start),
`hdpcpp_ll` (LL path with the learned filter), `hdpcpp` (full method).
