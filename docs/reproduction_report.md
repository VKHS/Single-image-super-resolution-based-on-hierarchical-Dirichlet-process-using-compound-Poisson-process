# Reproduction report, release 1.2.0

All 61 steps of `python reproduce.py --level full` on five machines of GitHub, 24 December 2026, made with `python reproduce.py --combine`. [Chapter 13](13_reproducibility.md) explains the words
*identical*, *equal* and *of the tolerance*, the levels and the steps. The steps `e09-blind`, `e09-estimation`, `animation` and `figures-synthetic` come from a second run on the same kinds of machines, after the correction of
the noise estimate that the first run had asked for ([Sect. 13.4](13_reproducibility.md#134-where-it-was-checked)). "SSE only" is an x86-64 machine whose linear algebra was restricted to the instructions of a processor
of 2008 (`OPENBLAS_CORETYPE=Nehalem`). The published files were computed on a sixth machine, an Intel Xeon with OpenBLAS for AVX2.

|  | Linux x86-64 | Linux x86-64, SSE only | Linux ARM | macOS ARM | Windows x86-64 |
| --- | --- | --- | --- | --- | --- |
| identical | 184 | 178 | 173 | 169 | 178 |
| equal | 34 | 40 | 45 | 49 | 40 |
| DIFFERENT | 0 | 0 | 0 | 0 | 0 |
| largest deviation of an equal file | 10 % of its tolerance | 10 % of its tolerance | 10 % of its tolerance | 10 % of its tolerance | 10 % of its tolerance |
| numbers compared | 1,621,271 | 1,621,271 | 1,621,271 | 1,621,271 | 1,621,271 |
| system | Linux-7.0.0-1018-aws-x86_64-with-glibc2.39 | Linux-7.0.0-1020-azure-x86_64-with-glibc2.39 | Linux-7.0.0-1020-azure-aarch64-with-glibc2.39 | macOS-15.8.3-arm64-arm-64bit-Mach-O | Windows-2025Server-10.0.26100-SP0 |
| C compiler | cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 | cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 | cc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0 | Apple clang version 17.0.0 (clang-1700.0.13.5) | cc (x86_64-posix-seh-rev1, Built by MinGW-Builds project) 15.2.0 |
| versions | Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pillow 13.0.0, matplotlib 3.11.2 | Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pillow 13.0.0, matplotlib 3.11.2 | Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pillow 13.0.0, matplotlib 3.11.2 | Python 3.13.17, numpy 2.5.3, scipy 1.18.1, pillow 13.0.0, matplotlib 3.11.2 | Python 3.13.17, numpy 2.5.3, scipy 1.18.1, pillow 13.0.0, matplotlib 3.11.2 |
| cores | 4 | 4 | 4 | 3 | 4 |
| minutes | 108 | 181 | 57 | 133 | 96 |

| Step | File | Numbers | Linux x86-64 | Linux x86-64, SSE only | Linux ARM | macOS ARM | Windows x86-64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tables` | the tables of README.md and docs/ are those of results/*.csv |  | yes | yes | yes | yes | yes |
| `synthetic-images` | `data/synthetic/**/*.png`, 68 files |  | 68 identical | 68 identical | 68 identical | 68 identical | 68 identical |
|  | `data/synthetic/manifest.csv` | 468 | identical | identical | equal | equal | identical |
| `matlab-files` | `models/*.mat`, 8 files | 207,148 | 8 identical | 8 identical | 8 identical | 8 identical | 8 identical |
|  | `matlab/tests/golden/*.mat`, 21 files | 361,020 | 7 identical, 14 equal | 1 identical, 20 equal | 1 identical, 20 equal | 21 equal | 1 identical, 20 equal |
| `test-images` | `results/test_images.csv` | 1,216 | identical | identical | identical | identical | identical |
|  | `results/test_images_summary.csv` | 96 | identical | identical | identical | identical | identical |
| `poisson-checks` | `results/poisson/scenarios.csv` | 730 | equal | equal | equal | equal | equal |
|  | `results/poisson/scenario_summary.csv` | 22 | identical | identical | identical | identical | identical |
| `benchmarks` | `results/main_results_x2.csv` | 8,322 | identical | identical | identical | identical | identical |
|  | `results/main_results_x3.csv` | 8,322 | identical | identical | identical | identical | identical |
|  | `results/main_results.csv` | 16,644 | identical | identical | identical | identical | identical |
|  | `results/main_summary.csv` | 384 | identical | identical | identical | identical | identical |
| `noise` | `results/noise_results.csv` | 1,140 | identical | identical | identical | identical | identical |
|  | `results/noise.csv` | 60 | identical | identical | identical | identical | identical |
|  | `results/post_filter.csv` | 24 | identical | identical | identical | identical | identical |
| `noise-bank` | `results/noise_bank.csv` | 144 | identical | identical | identical | identical | identical |
| `self-validation` | `results/self_validation.csv` | 1,368 | identical | identical | identical | identical | identical |
| `poisson-noise` | `results/poisson/noise_family.csv` | 1,425 | identical | identical | identical | identical | identical |
|  | `results/poisson/noise_family_summary.csv` | 100 | identical | identical | identical | identical | identical |
| `ablation` | `results/ablation_results.csv` | 9,576 | identical | identical | identical | identical | identical |
|  | `results/ablation.csv` | 84 | identical | identical | identical | identical | identical |
| `bank-size` | `results/gallery_size_results.csv` | 6,688 | identical | identical | identical | identical | identical |
|  | `results/gallery_size.csv` | 352 | identical | identical | identical | identical | identical |
| `gibbs-budget` | `results/gibbs_budget.csv` | 672 | identical | identical | identical | identical | identical |
| `prior` | `results/prior_vs_bank_size.csv` | 924 | identical | identical | identical | identical | identical |
| `poisson-filter` | `results/poisson/durations_filter.csv` | 1,268 | identical | identical | identical | identical | identical |
| `train-ideal-x2` | `models/hdpcpp_ideal_x2.npz` | 17,246 | equal | equal | equal | equal | equal |
|  | `models/filter_learning_ideal_x2.npz` | 113,332 | equal (10 % of the tolerance) | equal (10 % of the tolerance) | equal (10 % of the tolerance) | equal (10 % of the tolerance) | equal (10 % of the tolerance) |
| `train-bicubic-x2` | `models/hdpcpp_bicubic_x2.npz` | 17,246 | equal | equal | equal | equal | equal |
|  | `models/filter_learning_bicubic_x2.npz` | 113,332 | equal (10 % of the tolerance) | equal (10 % of the tolerance) | equal (10 % of the tolerance) | equal (10 % of the tolerance) | equal (10 % of the tolerance) |
| `train-ideal-x3` | `models/hdpcpp_ideal_x3.npz` | 34,541 | equal | equal | equal | equal | equal |
|  | `models/filter_learning_ideal_x3.npz` | 113,709 | equal (8 % of the tolerance) | equal (8 % of the tolerance) | equal (8 % of the tolerance) | equal (8 % of the tolerance) | equal (8 % of the tolerance) |
| `train-bicubic-x3` | `models/hdpcpp_bicubic_x3.npz` | 34,541 | equal | equal | equal | equal | equal |
|  | `models/filter_learning_bicubic_x3.npz` | 113,709 | equal (8 % of the tolerance) | equal (8 % of the tolerance) | equal (8 % of the tolerance) | equal (8 % of the tolerance) | equal (8 % of the tolerance) |
| `train-synthetic` | `models/hdpcpp_syn_*.npz`, 4 files | 103,574 | 4 equal | 4 equal | 4 equal | 4 equal | 4 equal |
| `transfer` | `results/synthetic/e10_transfer_to_real_images.csv` | 11,424 | equal | equal | equal | equal | equal |
| `e00` | `results/synthetic/e00_covariance.csv` | 630 | identical | identical | identical | identical | identical |
| `e01-limit` | `results/synthetic/e01_poisson_limit.csv` | 80 | identical | identical | identical | identical | identical |
| `e01-decompounding` | `results/synthetic/e01_decompounding.csv` | 1,176 | identical | identical | identical | identical | identical |
| `e01-tails` | `results/synthetic/e01_tails.csv` | 288 | identical | identical | identical | identical | identical |
| `e01-normal` | `results/synthetic/e01_normal_limit.csv` | 165 | identical | identical | identical | identical | identical |
| `e01-haar` | `results/synthetic/e01_haar_coefficients.csv` | 90 | identical | identical | identical | identical | identical |
| `e02-variance` | `results/synthetic/e02_stabilised_variance.csv` | 3,780 | identical | identical | identical | identical | identical |
| `e02-flat` | `results/synthetic/e02_offset_from_flat_field.csv` | 70 | identical | identical | identical | identical | identical |
| `e02-denoising` | `results/synthetic/e02_low_count_denoising.csv` | 13,824 | identical | identical | identical | identical | identical |
| `e03-geweke` | `results/synthetic/e03_geweke.csv` | 270 | identical | identical | identical | identical | identical |
| `e03-exact` | `results/synthetic/e03_exact_posterior.csv` | 1,485 | identical | identical | identical | identical | identical |
| `e03-restart` | `results/synthetic/e03_restart_test.csv` | 3,000 | identical | identical | identical | identical | identical |
| `e03-truncation` | `results/synthetic/e03_truncation.csv` | 240 | identical | identical | identical | identical | identical |
| `e03-atoms` | `results/synthetic/e03_atoms_real.csv` | 408 | identical | identical | identical | identical | identical |
| `e03-speed` | `results/synthetic/e03_speed.csv` |  | times, not compared | times, not compared | times, not compared | times, not compared | times, not compared |
| `e03-filters` | `results/synthetic/e03_filters_real.csv` | 636 | identical | identical | identical | identical | identical |
| `e04-detection` | `results/synthetic/e04_detection.csv` | 1,260 | identical | identical | identical | identical | identical |
| `e04-posterior` | `results/synthetic/e04_posterior_boundary.csv` | 546 | identical | identical | identical | identical | identical |
| `e04-filters` | `results/synthetic/e04_filter_boundaries_real.csv` | 270 | identical | identical | identical | identical | identical |
| `e04-twin` | `results/synthetic/e04_prior_against_gaussian_twin.csv` | 4,800 | identical | identical | identical | identical | identical |
| `e05-durations` | `results/synthetic/e05_step_laws.csv` | 5,040 | identical | identical | identical | identical | identical |
| `e05-information` | `results/synthetic/e05_step_information.csv` | 210 | identical | identical | identical | identical | identical |
| `e05-marginal` | `results/synthetic/e05_marginal_step.csv` | 252 | identical | identical | identical | identical | identical |
| `e06-risk` | `results/synthetic/e06_exact_risk.csv` | 1,980 | identical | identical | identical | identical | identical |
| `e06-filters` | `results/synthetic/e06_optimal_filters.csv` | 560 | equal | equal | equal | equal | equal |
| `e06-spectrum` | `results/synthetic/e06_t91_spectrum_real.csv` | 60 | identical | identical | equal | equal | equal |
| `e07-learning` | `results/synthetic/e07_learning_curves.csv` | 147,000 | equal | equal | equal | equal | equal |
| `e07-theory` | `results/synthetic/e07_learning_rates.csv` | 54 | identical | identical | identical | identical | identical |
| `e07-weights` | `results/synthetic/e07_pair_weights_real.csv` | 512 | equal (1 % of the tolerance) | equal (1 % of the tolerance) | equal (1 % of the tolerance) | equal (1 % of the tolerance) | equal (1 % of the tolerance) |
| `e07-gallery` | `results/synthetic/e07_gallery_rate_real.csv` | 616 | equal | equal | equal | equal | equal |
| `e08` | `results/synthetic/e08_gaussian_twins.csv` | 5,760 | identical | identical | identical | identical | identical |
| `e09-estimation` | `results/synthetic/e09_noise_estimation.csv` | 18,000 | identical | equal | equal | equal | equal |
| `e09-blind` | `results/synthetic/e09_blind_upscaling.csv` | 3,960 | identical | identical | identical | identical | identical |
| `e10-benchmark` | `results/synthetic/e10_benchmark.csv` | 3,360 | identical | identical | identical | identical | identical |
| `e11-synthetic` | `results/synthetic/e11_self_validation.csv` | 22,950 | identical | identical | identical | identical | identical |
| `e11-real` | `results/synthetic/e11_self_validation_real.csv` | 77,088 | identical | identical | identical | identical | identical |
| `figures` | `docs/figures/fig*.png`, 24 files |  | 23 identical | 23 identical | 23 identical | 23 identical | 23 identical |
|  | `docs/diagrams/hdpcpp_graphical_model.png` |  | identical | identical | equal | equal | identical |
| `animation` | `docs/figures/learning.gif` |  | identical | identical | identical | identical | identical |
|  | `docs/figures/uses.png` |  | identical | identical | identical | identical | identical |
|  | `docs/figures/social_preview.png` |  | identical | identical | identical | identical | identical |
| `figures-poisson` | `docs/figures/poisson/*.png`, 10 files |  | 10 identical | 9 identical, 1 equal | 9 identical, 1 equal | 8 identical, 2 equal | 10 identical |
| `figures-synthetic` | `docs/figures/synthetic/*.png`, 13 files |  | 11 identical, 2 equal | 13 identical | 11 identical, 2 equal | 9 identical, 4 equal | 13 identical |
