# 13. Reproducibility

Every number, model and figure of this repository comes from a script, and one command runs the scripts and compares what they give with what is
published here:

```bash
git clone https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process.git hdpcpp
cd hdpcpp
python -m pip install -r requirements-lock.txt      # Python 3.12 or newer; the exact packages of the published run
python reproduce.py                                 # recompute and compare
```

The last argument of `git clone` gives the folder a short name; the long one can exceed the limit for file names on Windows.

## 13.1 Three levels

<!-- BEGIN:levels -->
| Level | Steps | Files compared | Fetches | Minutes of computing |
|---|---|---|---|---|
| `quick` | 5 | 102 | nothing | 1 |
| `standard` | 32 | 135 | T91, Set5, Set14, B100, U100 | 63 |
| `full` | 61 | 218 | T91, Set5, Set14, B100, U100 | 418 |
<!-- END:levels -->

*Each level contains the one above. Minutes: sum over the steps on a GitHub machine with x86-64 and four threads, which runs four steps at a time and finishes the full level in 1 h 48 min; the ARM machine needs 57 min. `--jobs` sets
the number of steps at a time, by default one per thread.*

```bash
python reproduce.py --level standard        # with the image banks: the main tables and every study that trains nothing
python reproduce.py --level full            # training, all studies, all figures
python reproduce.py benchmarks noise        # only these steps
python reproduce.py --list                  # the steps, what they make, what they need
```

The scripts run on a copy of the repository in `reproduced/`; nothing in your checkout is overwritten. A step first deletes its published files from the copy, so that a
result cannot be right because it was never computed. `reproduced/REPORT.md` lists every compared file, `reproduced/logs/` has the output of every step
(`tail -f reproduced/logs/benchmarks.out`), and the exit status is 1 if anything differs.

Without Python on the machine, the container does the same:

```bash
docker build -t hdpcpp .
docker run --rm hdpcpp                                                                                    # quick level
docker run --rm -v "$PWD/reproduced:/repo/reproduced" hdpcpp python reproduce.py --level standard         # the report stays in reproduced/
```

## 13.2 What is compared, and how

| Result | Meaning |
|---|---|
| identical | the same text in every cell, the same bits in every array, the same value of every pixel |
| equal | the same up to rounding: PSNR within 0.001 dB, SSIM within 0.0001, other numbers within 0.1 %, arrays of a model within 10⁻⁶ of their largest entry, a drawing within one grey level on average |
| DIFFERENT | anything else, also a missing row or a changed word; the report gives the place and the size of the largest deviation |

Data images have no tolerance: one pixel that differs by one grey level counts as different. A value that is missing or infinite on one side only is different. Run times are never
compared. The figure of the run times (`fig17`) and the table of the times of one sweep are marked as such; the times of your machine are in `reproduced/results/synthetic/e03_speed_here.csv`.

"Equal" is needed because sums in floating-point arithmetic depend on their order, and the order depends on the processor, on the libraries and even on where an array lies in memory. Two runs on the same machine
can differ in the 16th digit. The samplers make discrete choices, so such a difference can send a chain on another path. In release 1.1 it did
([Sect. 13.4](#134-where-it-was-checked)); it no longer does.

## 13.3 What is fixed

| Source of variation | How it is fixed |
|---|---|
| packages | [`requirements-lock.txt`](../requirements-lock.txt): exact versions with the checksums of all files on PyPI; pip refuses anything else |
| random numbers | every task has its own generator with its own seed, derived from the name of the experiment and the number of the repetition; the number of processes and their order change nothing |
| image banks | fixed commits of two public repositories; size and SHA-256 of all 310 files in [`image_banks.csv`](../python/dwt_hdpcpp/image_banks.csv) |
| synthetic images | drawn by the program; seed, parameters and SHA-256 in [`manifest.csv`](../data/synthetic/manifest.csv) |
| C sampler | compiled with options that keep the arithmetic of the C standard and without fused multiply-add, which some processors have and others not; one random draw per statement, because C leaves the order of two calls in one expression to the compiler |
| decisions of the samplers | an accept-reject test must not hang on rounding: the tests for gamma and Poisson variates keep their relative precision for parameters up to 10²⁰⁰, and a test of the repository runs a chain with an error in the last digit of every logarithm and exponential next to one without ([below](#134-where-it-was-checked)) |
| end of a least-squares fit | a test "is the error smaller?" is decided by rounding near the minimum; the last steps are taken without it, until the 14th digit ([below](#134-where-it-was-checked)) |
| threads of the linear algebra | one per process |
| figures | fonts and settings come with the repository ([`python/scripts/fonts`](../python/scripts/fonts)); a personal `matplotlibrc` is ignored |
| tables of the documents | written from the results by `make_tables.py`; the step `tables` and the tests check that they agree |
| MATLAB | 180 results computed in Python are compared in GNU Octave; the largest difference is 3·10⁻¹¹ ([Sect. 8.4](08_matlab_guide.md#84-tests)) |

## 13.4 Where it was checked

All 61 steps ran on five machines of GitHub on 24 December 2026, with the packages of `requirements-lock.txt`, from a copy that did not contain the results. The four steps that
use the noise estimate ran a second time, after the last of the corrections below.

|  | Linux x86-64 | Linux x86-64, SSE only | Linux ARM | macOS ARM | Windows x86-64 |
|---|---|---|---|---|---|
| identical files | 184 | 178 | 173 | 169 | 178 |
| equal up to rounding | 34 | 40 | 45 | 49 | 40 |
| **different** | **0** | **0** | **0** | **0** | **0** |
| linear algebra | OpenBLAS, AVX-512 | OpenBLAS, SSE4.2 | OpenBLAS, Neoverse V2 | Accelerate | OpenBLAS, AVX-512 |
| C compiler | gcc 13.3 | gcc 13.3 | gcc 13.3 | Apple clang 17 | gcc 15.2 (MinGW) |
| time for the 61 steps | 108 min | 181 min | 57 min | 133 min | 96 min |

**No file differs.** 218 files with 1.6 million numbers are compared. Most of them are the same to the last digit; in the others the largest deviation of a number is 10 % of the tolerance. The published
files come from a sixth machine, an Intel Xeon with OpenBLAS for AVX2. The machines differ in the compiler, in the mathematical library or in the instructions of the linear algebra, and so in the order in which every long sum is
added. In the column "SSE only" the linear algebra was restricted to the instructions of a processor of 2008.

The complete list, file by file, is in [reproduction_report.md](reproduction_report.md). `python reproduce.py --combine linux/report.json mac/report.json` makes such a table from the reports of
several machines. The quick level also agrees with Python 3.9 and the oldest packages that are supported, and with Python 3.14 and the newest; GitHub tests that with every push, the standard level
with every change of the code and the full level with every release.

**What the first runs found.** With the code of release 1.1 the same steps gave other numbers in 1 of the 59 tables on another x86-64 machine with Linux, in 9 on Windows and in 10 on ARM and macOS. They were
equally valid draws from the same distributions, but not the published ones. A sampler decides millions of times by comparing two numbers. If both carry an error of 10⁻¹⁶, practically no
decision changes. The runs parted at three places where the error was much larger:

| Where rounding decided | Its error | What happened | Now |
|---|---|---|---|
| accept-reject tests for gamma and Poisson variates, whose parameters reach 10²⁰⁰ in the exact update | as large as the parameter times 10⁻¹⁶ | two machines parted after 1,000 to 8,000 sweeps | the tests are written without differences of large numbers; twelve chains of a million sweeps stay together to nine digits, with an artificial error in the last digit of every logarithm, exponential and log-gamma |
| end of the least-squares fit of a training pair: "is the squared error smaller?" | 10⁻⁸ to 5·10⁻⁷ in the coefficients | on ARM, macOS and Windows, in one of 28 trainings, one of the 48 million labels of the second phase changed, and from there on the chain | the last steps are taken without the test; the coefficients agree to 14 digits on four instruction sets, from two starts, and between the two engines |
| noise estimated from an image without noise | as large as the estimate, 10⁻⁵ | another estimate of almost zero for one image, on macOS and with SSE only | an estimate below the rounding of an image to grey levels is zero |

The details are in [Sect. 4.4](04_implementation_details.md#44-numerics). The filters and models trained on photographs, the main tables and the ablation had agreed from the start. If you write a sampler that has to give the same chain on
every machine, look at these places first: a difference of large numbers in an acceptance test, and an optimiser that stops when the objective stops falling.

## 13.5 If a number differs on your machine

1. Look at the third line of the report: are the pinned versions installed? NumPy may draw other random numbers after a major release.
2. Look at the size of the deviation. A PSNR that moves by 0.002 dB is rounding that passed the tolerance; one that moves by 0.1 dB is not.
3. Open an issue with the form [*A number is different on my machine*](https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process/issues/new/choose)
   and paste the report.

## 13.6 If you change the method

The same command is a test of your change: `python reproduce.py` names every published number that moved, and by how much. If the new numbers are the ones you want, copy
the tables from `reproduced/results/` to `results/` and run `python python/scripts/make_tables.py`, which writes them into the README and the chapters.

## 13.7 The steps

Which step makes which file; the figures and tables of the chapters are drawn from these files. Names without a folder are in `results/`, names that begin with `synthetic/` or `poisson/`
in the folder of that name in `results/`. `python reproduce.py <step>` runs one of them.

**Quick**

<!-- BEGIN:steps_quick -->
| Step | What it computes | Files | Image banks | Minutes |
|---|---|---|---|---|
| `tables` | the tables of README.md and docs/ are those of results/*.csv |  |  | 0.1 |
| `synthetic-images` | the 68 synthetic images | `data/synthetic/**/*.png`<br>`data/synthetic/manifest.csv` |  | 0.1 |
| `matlab-files` | the models for MATLAB and the reference values of its tests | `models/*.mat`<br>`matlab/tests/golden/*.mat` |  | 0.1 |
| `test-images` | six methods on the 16 test images, x2 and x3 | `test_images.csv`<br>`test_images_summary.csv` |  | 0.6 |
| `poisson-checks` | 146 closed-form checks of the Poisson family | `poisson/scenarios.csv`<br>`poisson/scenario_summary.csv` |  | 0.2 |
<!-- END:steps_quick -->

**Standard**

<!-- BEGIN:steps_standard -->
| Step | What it computes | Files | Image banks | Minutes |
|---|---|---|---|---|
| `benchmarks` | the main tables: Set5, Set14, B100, U100, x2 and x3, two degradations | `main_results_x2.csv`<br>`main_results_x3.csv`<br>`main_results.csv`<br>`main_summary.csv` | Set5, Set14, B100, U100 | 16.0 |
| `noise` | compound-Poisson noise and the post-filter | `noise_results.csv`<br>`noise.csv`<br>`post_filter.csv` | Set5, Set14 | 3.4 |
| `noise-bank` | noise removal with the learned bank and with its tight frame | `noise_bank.csv` | Set5, Set14 | 4.6 |
| `self-validation` | gains across scales on Set14 and B100 | `self_validation.csv` | Set14, B100 | 2.2 |
| `poisson-noise` | six noise models through the up-scaling | `poisson/noise_family.csv`<br>`poisson/noise_family_summary.csv` | Set5, Set14 | 2.6 |
| `e00` | E0: covariances of the random fields | `synthetic/e00_covariance.csv` |  | 0.9 |
| `e01-limit` | E1: Poisson limit | `synthetic/e01_poisson_limit.csv` |  | 0.1 |
| `e01-decompounding` | E1: decompounding | `synthetic/e01_decompounding.csv` |  | 0.1 |
| `e01-tails` | E1: tail probabilities | `synthetic/e01_tails.csv` |  | 0.1 |
| `e01-normal` | E1: normal limit | `synthetic/e01_normal_limit.csv` |  | 0.1 |
| `e01-haar` | E1: Haar coefficients | `synthetic/e01_haar_coefficients.csv` |  | 0.1 |
| `e02-variance` | E2: variance after the matched transform | `synthetic/e02_stabilised_variance.csv` |  | 0.1 |
| `e02-flat` | E2: the offset from one flat field | `synthetic/e02_offset_from_flat_field.csv` |  | 1.7 |
| `e02-denoising` | E2: denoising at low light | `synthetic/e02_low_count_denoising.csv` |  | 2.6 |
| `e04-detection` | E4: detection of a boundary | `synthetic/e04_detection.csv` |  | 0.1 |
| `e04-filters` | E4: boundaries of the learned filters | `synthetic/e04_filter_boundaries_real.csv` |  | 0.1 |
| `e05-information` | E5: information of one step | `synthetic/e05_step_information.csv` |  | 0.1 |
| `e05-marginal` | E5: marginal law of a step | `synthetic/e05_marginal_step.csv` |  | 0.1 |
| `e06-risk` | E6: exact against measured risk | `synthetic/e06_exact_risk.csv` |  | 1.0 |
| `e06-filters` | E6: optimal filters of image laws on T91 | `synthetic/e06_optimal_filters.csv` | T91 | 0.1 |
| `e06-spectrum` | E6: spectrum of T91 | `synthetic/e06_t91_spectrum_real.csv` | T91 | 0.1 |
| `e08` | E8: edges against Gaussian twins | `synthetic/e08_gaussian_twins.csv` |  | 0.7 |
| `e09-estimation` | E9: noise estimated from one image | `synthetic/e09_noise_estimation.csv` |  | 1.1 |
| `e09-blind` | E9: blind noise removal | `synthetic/e09_blind_upscaling.csv` | Set5, Set14 | 2.7 |
| `e10-benchmark` | E10: benchmark on synthetic images | `synthetic/e10_benchmark.csv` |  | 1.0 |
| `e11-synthetic` | E11: self-validation of blurred images | `synthetic/e11_self_validation.csv` |  | 1.5 |
| `e11-real` | E11: self-validation on the image banks | `synthetic/e11_self_validation_real.csv` | Set5, Set14, B100, U100 | 19.0 |
<!-- END:steps_standard -->

**Full**

<!-- BEGIN:steps_full -->
| Step | What it computes | Files | Image banks | Minutes |
|---|---|---|---|---|
| `ablation` | 12 variants of the method | `ablation_results.csv`<br>`ablation.csv` | T91, Set14, B100 | 15.0 |
| `bank-size` | 1 to 91 training images | `gallery_size_results.csv`<br>`gallery_size.csv` | T91, Set5, Set14 | 45.0 |
| `gibbs-budget` | 10 to 8000 sweeps per pair, three seeds | `gibbs_budget.csv` | T91, Set5, Set14 | 53.0 |
| `prior` | priors of the filter against the size of the bank | `prior_vs_bank_size.csv` | T91, Set5, Set14 | 20.0 |
| `poisson-filter` | step laws in the filter learning | `poisson/durations_filter.csv` | T91, Set5, Set14 | 36.0 |
| `train-ideal-x2` | the trained model x2, ideal degradation: 28 T91 images, 8000 Gibbs sweeps per pair | `models/hdpcpp_ideal_x2.npz`<br>`models/filter_learning_ideal_x2.npz` | T91 | 11.0 |
| `train-bicubic-x2` | the trained model x2, bicubic degradation: 28 T91 images, 8000 Gibbs sweeps per pair | `models/hdpcpp_bicubic_x2.npz`<br>`models/filter_learning_bicubic_x2.npz` | T91 | 11.0 |
| `train-ideal-x3` | the trained model x3, ideal degradation: 28 T91 images, 8000 Gibbs sweeps per pair | `models/hdpcpp_ideal_x3.npz`<br>`models/filter_learning_ideal_x3.npz` | T91 | 11.0 |
| `train-bicubic-x3` | the trained model x3, bicubic degradation: 28 T91 images, 8000 Gibbs sweeps per pair | `models/hdpcpp_bicubic_x3.npz`<br>`models/filter_learning_bicubic_x3.npz` | T91 | 11.0 |
| `train-synthetic` | four models from synthetic images, four from T91 with the exact updates | `models/hdpcpp_syn_*.npz` | T91 | 20.0 |
| `transfer` | E10: the models from synthetic images on photographs | `synthetic/e10_transfer_to_real_images.csv` | T91, Set5, Set14, B100 | 8.1 |
| `e03-geweke` | E3: Geweke's test | `synthetic/e03_geweke.csv` |  | 3.1 |
| `e03-exact` | E3: sampler against exact posteriors | `synthetic/e03_exact_posterior.csv` |  | 19.0 |
| `e03-restart` | E3: independent runs | `synthetic/e03_restart_test.csv` |  | 7.0 |
| `e03-truncation` | E3: truncation of the Dirichlet process | `synthetic/e03_truncation.csv` |  | 1.1 |
| `e03-atoms` | E3: number of atoms | `synthetic/e03_atoms_real.csv` | T91 | 11.0 |
| `e03-speed` | E3: speed of one sweep (times, not compared) | `synthetic/e03_speed.csv` |  | 0.3 |
| `e03-filters` | E3: filters with both concentration updates | `synthetic/e03_filters_real.csv` | T91 | 4.8 |
| `e04-posterior` | E4: exact posterior of a boundary | `synthetic/e04_posterior_boundary.csv` |  | 11.0 |
| `e04-twin` | E4: the prior against its Gaussian twin | `synthetic/e04_prior_against_gaussian_twin.csv` |  | 5.1 |
| `e05-durations` | E5: step laws on synthetic segmentations | `synthetic/e05_step_laws.csv` |  | 13.0 |
| `e07-learning` | E7: learning curves | `synthetic/e07_learning_curves.csv` |  | 18.0 |
| `e07-theory` | E7: rates of the learning curves | `synthetic/e07_learning_rates.csv` |  | 2.5 |
| `e07-weights` | E7: weights of the training pairs | `synthetic/e07_pair_weights_real.csv` | T91, Set5, Set14 | 2.4 |
| `e07-gallery` | E7: learning curves on T91 | `synthetic/e07_gallery_rate_real.csv` | T91 | 14.0 |
| `figures` | figures of chapters 1 to 5 | `docs/figures/fig*.png`<br>`docs/diagrams/hdpcpp_graphical_model.png` |  | 0.2 |
| `animation` | the pictures at the top of the README | `docs/figures/learning.gif`<br>`docs/figures/uses.png`<br>`docs/figures/social_preview.png` |  | 0.2 |
| `figures-poisson` | figures of chapter 10 | `docs/figures/poisson/*.png` |  | 0.5 |
| `figures-synthetic` | figures of chapters 11 and 12 | `docs/figures/synthetic/*.png` |  | 0.3 |
<!-- END:steps_full -->

The block diagrams in `docs/diagrams` are drawn by `python/scripts/make_diagrams.py` with Graphviz; their sources are the `.dot` files next to them. `paper_results/` holds the tables of the
article, typed from the article. `data/test_images/` are photographs from public collections ([sources](../data/README.md)).
