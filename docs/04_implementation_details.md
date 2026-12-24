# 4. Implementation details

## 4.1 From the article to the code

| Article | Python | MATLAB |
|---|---|---|
| Fig. 1, problem definition | `dwt.wzp`, `dwt.detail_synthesis` | `hc_wzp`, `hc_detail_synthesis` |
| Fig. 2, beginning stage: Daub-8, two-state model | `filters.daub8_start`, `filters.two_state_seed` | `hc_daub8_start`, `hc_two_state_seed` |
| Fig. 2, training steps 1–2: image bank, two-level decomposition | `datasets.gallery`, `dwt.wavedec2`, `interscale.coarse_of` | `demo_train`, `hc_dwt2`, `hc_coarse_of` |
| Fig. 2, steps 3–4: default filter bank, coefficients as cluster means, CPP sequence | `FilterSpec`, `HDPCPP.init_from_path` | `hc_filter_spec`, `hc_hdpcpp_init` |
| Fig. 2, steps 5–8: level-0 sub-bands, inverse DWT, PSNR, training | `filter_learning.lm_fit`, `wzp_and_jacobian` | `hc_lm_fit`, `hc_wzp_jacobian` |
| Fig. 2, step 8: updates of $`(\alpha, G)`$, $`(\mu, \sigma)`$, λ | `HDPCPP.sample_params` | `hc_hdpcpp_sweep` |
| Fig. 2, step 9: Gibbs sampling of the cluster posterior | `HDPCPP.sweep`, `backward`, `sample_segments` | `hc_hdpcpp_sweep`, `hc_hdpcpp_backward` |
| Fig. 2, step 10: symmetrising | `FilterSpec.from_normalised` | `hc_learn_filter` |
| Fig. 2, end stage | `model.Model.upscale` | `hc_upscale` |
| Eq. (1), DP mixture; Eqs. (4)–(5), stick breaking | weak-limit Dirichlet draws, `hdp.dirichlet` | `hc_rand_dirichlet` |
| Eq. (2), two-state pdf | `two_state_seed`; `denoise.two_state_shrink` | `hc_two_state_seed`, `hc_two_state_shrink` |
| Eq. (3), cluster assignments and emissions | `HDPCPP.node_loglik` | `hc_hdpcpp_sweep` |
| Eq. (6), $`G_0`$, $`G_\mathrm{Red}`$, $`G_\mathrm{Blue}`$ | `HDPCPPState.beta`, `pibar` | `st.beta`, `st.pibar` |
| Eqs. (7)–(9), conditionals given the neighbours | `HDPCPP.backward` (exact block conditional) | `hc_hdpcpp_backward` |
| Eqs. (10)–(13), CRP seating | `HDPCPP.crp_seat` | `hc_crp_seat` |
| Fig. 6, Poisson steps of the CPP | `HDPCPP.duration_tables`, `_complete_duration` | `hc_hdpcpp_durations` |
| Fig. 7, HDP-CPP operational diagram | `learn_filter` | `hc_learn_filter` |
| Fig. 8, generation of the level-0 sub-bands | `interscale.InterscaleModel.predict`, `Model.predict_details` | `hc_interscale_predict`, `hc_upscale` |
| Sect. 2, inter-scale mixture of Gaussian operators | `interscale.train_interscale` | `hc_train_interscale` |
| Sect. 2–3, Poisson noise, post-processing | `denoise.denoise`, `denoise.post_filter` | `hc_denoise`, `hc_post_filter` |
| Sect. 3, image banks Set5, Set14, B-100, U-100 | `datasets.benchmark`, `scripts/fetch_data.py` | — |
| Tables 1–2 | `scripts/run_experiments.py main` | — |

## 4.2 Design decisions

The article describes the method at the level of its blocks; turning it into code requires
choosing the concrete form of each block. Every choice below is the reading that is consistent
with all statements of the article about that block; where an alternative is plausible, it is
measured in the ablation study.

1. **Frequency-domain coefficients.** The learned quantities are the amplitude samples of a
   symmetric filter, $`A_k = A(\pi k/M)`$ — the 16-point grid of Fig. 3c (DC at position 9) for ×2.
   The map to the taps is an invertible DCT, so every coefficient vector is a valid filter, and
   symmetry ("symmetrizing the extracted filter to make sure it is FIR") holds by construction.
2. **Fixed bins.** DC is held at $`\sqrt s`$ and the alias frequencies $`2\pi j/s`$ at zero: the LR image
   stays a valid LL sub-band and flat regions are reproduced exactly. The learned bins are the
   remaining ones (7 for ×2, 10 for ×3).
3. **The seed parameters.** $`N_\mathrm{RED}(9, 21)`$, $`N_\mathrm{BLUE}(9, 8)`$ (text) and
   $`(\mu{:}\,9, \sigma{:}\,10)`$, $`(\mu{:}\,9, \sigma{:}\,17)`$ (Fig. 2) are centred on the DC position, so
   they are laws over the grid position; read as (mean, variance) both give the same blue/red split
   (crossover 3.53 and 3.59 positions from DC), read as standard deviations both make every bin
   blue. The seed sets the initial clusters; the sampler then re-learns everything.
4. **The CPP as a segmentation prior.** "The Poisson steps of CPP's λ_k represent the distances
   between HMM states", "the next cluster … can be efficiently modeled", "update λ rate of CPP":
   the clusters are runs of consecutive coefficients whose lengths are $`1 + \mathrm{Poisson}(\lambda_k)`$,
   and the coefficient profile is the CPP path $`\sum_{i \le N(t)} D_i`$. This is a hierarchical
   Dirichlet process hidden semi-Markov model with Poisson durations; replacing the Poisson by a
   geometric law gives the HDP-HMM of the earlier article [3] (ablation A4).
5. **Blocked Gibbs.** The block is the whole segmentation of the frequency axis, sampled exactly by
   backward messages and forward sampling — "the Gibbs sampler independently samples each
   cluster" becomes: each segment's state and length are drawn from their exact conditional. The
   rows of a semi-Markov chain have no self-transitions, which breaks the conjugacy of the HDP; a
   Beta and a Poisson variable per row restore it exactly
   ([Theorem 11](11_mathematics.md#1111-an-exact-sweep)). Release 1.0 used the geometric counts of
   Johnson and Willsky (2013) in an order that left the posterior not quite invariant
   ([E3](12_synthetic_data.md#126-e3--the-sampler-against-exact-answers)).
6. **Precision weights.** Each pair's coefficients enter with their Laplace precision. Pairs whose
   images have little energy near a frequency carry little weight there (ablation A6 removes the
   weights). The residual variance in this precision is the pair's own, which makes the mean PSNR the
   criterion; `pair_variance="common"` makes it the pooled error
   ([Theorem 15 d](11_mathematics.md#1115-sufficient-statistics-and-the-learning-curve)). An image without an
   edge has no residual and no curvature and is left out (release 1.0 gave it an infinite weight; the
   28 photographs of the bundled models have no such image).
7. **8000 sweeps per pair** ("sampled 8000 times using a blocked Gibbs sampler"), burn-in half; the
   posterior mean of the kept sweeps is the filter; the sampler state carries over to the next pair.
   [Sect. 5.8](05_experiments_and_ablation.md#58-gibbs-sampling-budget) measures the effect of the budget.
8. **×3.** A dyadic DWT cannot up-scale by 3; the method is carried to $`s = 3`$ with a 3-band
   symmetric scaling filter (23 taps, type I) on the same frequency-domain grid construction, the
   Daub-8 transition warped from π/2 to π/3, and a modulated 3-band bank $`(h, g^{\cos}, g^{\sin})`$
   that reduces to the article's quadrature-mirror pair for $`s = 2`$.
9. **Least-squares sub-band targets.** The learned bank is not a tight frame (the ×3 bank is not
   even alias-cancelling), so the level-0 coefficients of the training pairs are fitted by conjugate
   gradients to the residual $`Y - \mathrm{WZP}(X)`$ rather than read off the analysis; the oracle row of
   the ablation study (A12) is the bound these targets give.
10. **Two scale relations as the two data sets of the HDP.** "The primary foundation of the HDP
    involves a single prior distribution and two distinct sets of data" and "to acquire … level-0 …
    it becomes imperative to trace the additional frequency details present in the two-level
    sub-band decomposition of the input image": relation 2 → 1 (inside the LR image) and relation
    1 → 0 (LR to HR) are the two groups of one HDP mixture; they share the Gaussian operators and
    keep their own weights. Ablation A9 trains on relation 1 → 0 alone.
11. **Operators on 5 × 5 coarse patches.** A single operator from the coarse sub-band to the fine one
    explains almost nothing (frequency bands of a stationary image are uncorrelated, so any linear
    shift-invariant predictor of the missing band is zero on average; ablation A8). The mixture
    gates on the normalised coarse pattern, so each atom covers one local structure and its operator
    can extrapolate it. $`K = 32`$ atoms, all initialised by k-means++ and pruned by the sampler,
    measured better than 16 initial atoms and than 64 atoms on the redistributable test images.
12. **Self-validation across scales.** The prediction is scaled per band by
    $`\rho_b = \mathrm{clip}(\langle P_b, T_b\rangle/\langle P_b, P_b\rangle, 0, 1)`$ measured on relation
    2 → 1 of the same image. Without it, 40 of the 114 images of Set14 + B100 lose PSNR against the
    LL path (up to 0.16 dB); with it, 3 do, by at most 0.013 dB ([Sect. 5.5](05_experiments_and_ablation.md#55-self-validation-across-scales); ablation A10, [Sect. 5.6](05_experiments_and_ablation.md#56-ablation-study)).
13. **Degradation in the DCT domain.** The ideal low-pass at π/s with pixel-centre decimation is
    exact in the DCT-II domain (symmetric extension); the same transform gives the ideal (DCT)
    interpolation baseline, the minimum-mean-square linear reconstruction under a stationary image
    model.
14. **Noise removal inside the up-scaling** uses the variance-stabilising transform of the
    compound-Poisson model and the two-state shrinkage of Eq. (2) on a two-level decomposition, and
    subtracts the synthesis of the removed part. The decomposition uses the tight frame closest to the
    learned bank ([Proposition 20](11_mathematics.md#1120-the-tight-frame-next-to-the-learned-bank)):
    the learned bank itself is made to amplify, and would subtract the noise more than once
    (`tight=False` in `denoise` and `denoise_vst` gives the behaviour of releases 1.0 and 1.1).
15. **Post-filter** is optional and off by default: on clean images σ = 0.25 leaves the PSNR unchanged and every larger σ lowers it
    ([Sect. 5.9](05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter)).

## 4.3 Hyper-parameters

| Stage | Parameter | Value |
|---|---|---|
| filter | taps (×2 / ×3) | 16 / 23 ($`M`$ = 8 / 12) |
| seed | blue / red law on the grid | $`\mathcal N(9, 8)`$ / $`\mathcal N(9, 21)`$, $`P(\mathrm{blue}) = 0.5`$ |
| LM | iterations, $`\lambda_0`$ | 8, $`10^{-3}`$ (×4 / ÷3) |
| HDP-CPP | truncation $`K`$ | 12 |
| | base measure $`H`$ | NIG($`m_0 = 0.5`$, $`\kappa_0 = 10^{-3}`$, $`a_0 = 2`$, $`b_0 = 4\cdot10^{-4}`$) |
| | CPP rate prior | $`\lambda_k \sim \mathrm{Ga}(1, 0.5)`$ (mean 2) |
| | $`\alpha, \gamma`$ | initial 1, priors Ga(1, 1), resampled |
| | sweeps per pair, burn-in | 8000, 4000 |
| inter-scale | atoms $`K`$, patch, ε | 32, 5 × 5, 4 grey levels |
| | operator prior | $`\lambda_0 = 1`$, $`c_0 = 2`$, $`d_0 = 0.02`$ (normalised units) |
| | gating prior | NG(0, 0.01, 2, 0.5) on standardised features |
| | pixels per relation, sweeps, burn-in, kept samples | 200,000, 120, 60, 4 |
| | CG iterations for the targets | 20 (training), 10 (self-validation) |
| self-validation | clip range of ρ | [0, 1] |
| | gain factor of the bundled models, used by `gains="calibrated"` only | 0.941 (×2 ideal), 1.447 (×2 bicubic), 1.153 (×3 ideal), 1.084 (×3 bicubic) |
| post-filter | σ | 0 (off) |
| image bank | $`J`$, seed | 28 T91 images, seed 7 |

## 4.4 Numerics

* All operators are sparse matrices (`scipy.sparse`); the 2D-DWT is two sparse products per band.
* The HDP-CPP messages are computed in log space; the right-censored last segment uses the
  regularised incomplete gamma function for the Poisson survival function, and the regularised
  incomplete beta function, $`P(D \ge d) = I_{1-p}(d - 1, r)`$, for the negative-binomial step
  (`duration="negbin"`, [Sect. 10.10](10_poisson_family.md#1010-discrete-renewal-steps-the-segmentation-of-the-hdp-cpp-s10)).
* The closed-form inverse of the generalised Anscombe transform is held at zero for
  $`D \le 2\sqrt{3/8}`$, where the approximation would turn negative and then grow without bound
  ([Sect. 10.13](10_poisson_family.md#1013-noise-models-of-the-poisson-family-in-the-up-scaling)).
  `denoise.denoise_vst` runs the same denoiser with any variance-stabilising transform and, for noise
  correlated across pixels, with the sub-band noise power of its covariance
  (`denoise.subband_noise_power`).
* CRT counts are exact for the first 2000 customers of a restaurant and Poisson beyond. The mean of the Poisson part is a difference of two digamma
  functions; the MATLAB code takes them from the asymptotic series, because `psi` of GNU Octave adds $`1/k`$ up to its argument, and that can be $`10^{14}`$.
* Beta and Dirichlet variates are drawn through log-gamma variates, so concentrations of any size, down to
  $`10^{-300}`$, neither underflow nor need a floor. The sweep never draws the number of skipped self-transitions, which has
  no upper scale: their tables are a Poisson variable given a beta variable ([Theorem 11](11_mathematics.md#1111-an-exact-sweep)).
* These tables can be as many as $`10^{200}`$ when all other states have a tiny weight, and then no decision may hang on rounding. The generator of
  [Marsaglia and Tsang (2000)](https://doi.org/10.1145/358407.358414) for the shape $`a`$ accepts $`d v`$, $`d = a - 1/3`$, $`v = (1 + x/\sqrt{9d})^3`$, if
  $`\log u < \tfrac12 x^2 + d - dv + d\log v`$. The right side is of order $`d^{-1/2}`$ but the difference of numbers of size $`d`$, so its rounding error is about $`10^{-16} d`$: from
  $`d \approx 10^{12}`$ on, rounding takes part in the decision, and another processor or another mathematical library draws another chain. The C kernel computes
  $`\tfrac12 x^2 + d\,(\log(1+t) - t)`$ with $`t = v - 1`$ and, for $`|t| \lt 10^{-3}`$, the series of $`\log(1+t) - t`$; the error is then $`10^{-16}`$ for any $`d`$. The Poisson
  generator ([Hörmann, 1993](https://doi.org/10.1016/0167-6687(93)90997-4)) compares with the logarithm of the probability; for large counts the kernel takes it in the deviance form that R uses in `dpois` (C. Loader, 2000).
  The Python and MATLAB samplers use the usual generators up to $`10^9`$; beyond, they take the proposal of Marsaglia and Tsang without the test, which would reject one in $`36a`$, and for Poisson variates the
  normal limit with its correction for skewness.
* The best coefficients of a training pair come from Levenberg–Marquardt, which takes a step if the squared error falls. Close to the minimum the error falls by
  less than its own rounding error, so rounding decided about the last steps, and the coefficients differed by $`10^{-8}`$ (engine `python`) to $`5 \cdot 10^{-7}`$ (engine `native`)
  from processor to processor. For a filter that is nothing. But the second phase of the training draws 48 million labels given this filter, and a change of the filter
  by $`10^{-9}`$ moves one of them now and then; from there on it is another chain. The fit now ends with Gauss–Newton steps without that test (`filter_learning.polish`, `hc_polish.m`). The gradient
  has no such limit: each step is about 100 times smaller than the one before, and all processors, and both engines, find the same coefficients to 14 digits. The expected
  number of labels that rounding moves in a training falls from between 0.02 and 1 to $`3 \cdot 10^{-7}`$.
* The C kernel `dwt_hdpcpp/native/hdpcpp_kernel.c` is the same sweep, compiled on first use with the system's C compiler
  into `~/.cache/dwt_hdpcpp` (or `$DWT_HDPCPP_CACHE`); nothing else in the package needs a compiler. Its messages agree with
  Python to 1e-11 and its draws pass the same tests ([E3](12_synthetic_data.md#126-e3--the-sampler-against-exact-answers)).
* The expectation of the square-root transform under read noise is integrated in closed form up to one smooth integral
  (`theory.stabilise.root_mean`, error 1e-14): Gauss–Hermite quadrature across the kink of $`\sqrt{(\cdot)_+}`$ was wrong by up to 0.05 in the
  variance.
* Rounding follows MATLAB: half away from zero, clipping to 0–255 (`degradation.quantize`).
* Images whose size is not a multiple of $`s`$ are padded symmetrically for the decomposition and the
  output is cropped to $`s`$ times the input size.

## 4.5 Files

| File | Contents |
|---|---|
| `models/hdpcpp_<degradation>_x<s>.npz` | half filter `c`, full filter `h`, Daub-8 start, inter-scale posterior samples (`is_*`), metadata |
| `models/hdpcpp_<degradation>_x<s>.mat` | the same for MATLAB (`hc_load_model`) |
| `models/filter_learning_<degradation>_x<s>.npz` | per-pair coefficients and variances, posterior after every pair, boundary probabilities, co-assignment, sampler traces (every 10th sweep), CPP rates, inter-scale occupancy |
| `models/training_report.json` | training times, learned coefficients, the 28 gallery files |
| `results/*.csv` | measurements (see [results/README.md](../results/README.md)) |
| `results/poisson/*.csv` | the Poisson family: every scenario check, the step-law and noise-model studies ([chapter 10](10_poisson_family.md)) |
| `results/synthetic/*.csv` | the experiments on synthetic data, every row tagged ([chapter 12](12_synthetic_data.md)) |
| `models/hdpcpp_syn_<degradation>_x<s>.npz` | the same models trained on the synthetic gallery only |
| `data/synthetic/`, `data/TAGS.csv` | the synthetic images with their manifest; the data tag of every file |

## 4.6 Parity between Python and MATLAB

`python/scripts/export_matlab.py` exports the models to `.mat` and writes golden vectors;
`matlab/tests/test_parity.m` compares every deterministic stage, up to the complete up-scaling with
each bundled model, with tolerances from $`10^{-12}`$ (filters) to $`10^{-6}`$ (HR output). The two
languages agree to within $`1.1\times10^{-13}`$ grey levels on the HR output of every bundled model
(96 checks, [chapter 8](08_matlab_guide.md#84-tests)). The samplers draw from each language's own random
numbers, so trained models differ by posterior sampling noise only.
