# 8. MATLAB guide

The folder [`matlab/`](../matlab) holds a complete MATLAB implementation: inference with the
bundled models, the intra-scale HDP-CPP filter learning, the inter-scale training, the
degradations, the metrics and the denoising. It runs on base MATLAB (R2016b or newer, implicit
expansion) and on GNU Octave 6+ — no toolbox: the DCT, `imresize`, the random samplers (gamma,
Dirichlet, Poisson, negative binomial, CRT) and k-means++ are written out.

## 8.1 Quick start

```matlab
>> cd matlab
>> setup_paths
>> demo_quickstart
camera x2 (ideal degradation)
  bicubic           30.120 dB
  ideal (DCT)       30.830 dB
  Daub-8 start      30.313 dB
  HDP-CPP           30.749 dB  SSIM 0.8825  (1.33 s, rho = [1 0.95 1])
  wrote /tmp/camera_x2_hdpcpp.png
```

The HDP-CPP output is the Python output to rounding error (30.749 dB in both).

```matlab
model = hc_load_model('../models/hdpcpp_ideal_x2.mat');
Y = double(imread('../data/test_images/camera.png'));
[X, Y] = hc_lr_hr(Y, 2, 'ideal');               % crop, ideal LPF at pi/2, decimation, 8 bits
[out, rho] = hc_upscale(model, X);              % full method; rho = self-validation gains
psnr_db = hc_psnr(Y, hc_quantize(out), 2);
ll = hc_upscale(model, X, struct('details', false));               % LL path only
dn = hc_upscale(model, X, struct('noise_a', 1.0, 'post_sigma', 0.5));  % with denoising + post-filter
dn = hc_upscale(model, X, struct('noise', 'auto'));                % noise estimated from the image
law = hc_compound_noise('exponential', 1.0, 3.0);                  % EMCCD gain 1, read noise 3
dn = hc_upscale(model, X, struct('noise_law', law));               % transform matched to the marks
out = hc_upscale(model, X, struct('gains', 'three-scales'));       % gains corrected for a blur (Theorem 19); or 'calibrated'
```

## 8.2 Functions

| Group | Functions |
|---|---|
| filters | `hc_filter_spec`, `hc_half_to_full`, `hc_daubechies_magnitude`, `hc_daub8_start`, `hc_two_state_seed`, `hc_modulated_bank` |
| 2D-DWT | `hc_analysis_matrix`, `hc_dwt2`, `hc_idwt2`, `hc_wzp`, `hc_detail_keys`, `hc_detail_analysis`, `hc_detail_synthesis`, `hc_fit_detail_targets`, `hc_coarse_of` |
| image formation | `hc_ideal_degrade`, `hc_ideal_upsample`, `hc_dct_matrix`, `hc_resize_matrix`, `hc_imresize`, `hc_degrade`, `hc_lr_hr`, `hc_quantize`, `hc_modcrop`, `hc_rgb2y` |
| metrics | `hc_psnr`, `hc_ssim` |
| HDP-CPP | `hc_hdpcpp_config`, `hc_hdpcpp_state`, `hc_node_stats`, `hc_hdpcpp_init`, `hc_hdpcpp_transitions`, `hc_hdpcpp_durations`, `hc_hdpcpp_backward`, `hc_hdpcpp_sweep`, `hc_sample_weights`, `hc_sample_gamma_weak_limit`, `hc_crp_seat`, `hc_crt`, `hc_sample_concentrations` |
| filter learning | `hc_wzp_jacobian`, `hc_lm_fit`, `hc_polish`, `hc_laplace_covariance`, `hc_learn_filter`; on sufficient statistics: `hc_pair_statistics`, `hc_ls_filter` |
| inter-scale | `hc_interscale_config`, `hc_patches`, `hc_relation_data`, `hc_kmeanspp`, `hc_train_interscale`, `hc_interscale_predict` |
| model | `hc_train`, `hc_load_model`, `hc_upscale`, `hc_validated_gains`, `hc_calibrate` |
| noise | `hc_gat`, `hc_inverse_gat`, `hc_two_state_shrink`, `hc_denoise`, `hc_post_filter`; `hc_compound_noise`, `hc_noise_expect`, `hc_legendre`, `hc_matched_vst`, `hc_denoise_vst`, `hc_estimate_noise`; `hc_tight_bank` (the tight frame of the noise removal) |
| exact risk | `hc_fold`, `hc_amplitude`, `hc_exact_risk` |
| random numbers | `hc_rand_gamma`, `hc_rand_log_gamma`, `hc_rand_neg_log_beta`, `hc_rand_dirichlet`, `hc_rand_dirichlet_log`, `hc_rand_poisson`, `hc_rand_categorical` |

Step laws of the segmentation ([Sect. 10.10](10_poisson_family.md#1010-discrete-renewal-steps-the-segmentation-of-the-hdp-cpp-s10)):
`hc_hdpcpp_config('duration', 'poisson')` (the article), `'geometric'` (HDP-HMM) or `'negbin'` with
`'nb_shape', r` — and `'nb_learn_shape', true` to sample the shape of every cluster from
`'nb_shape_grid'`. `hc_hdpcpp_config('exact_hyper', false)` is the concentration update of release 1.0
([Theorem 11](11_mathematics.md#1111-an-exact-sweep) has the exact one, the default). The scenarios of the Poisson family, the
noise-model study of chapter 10 and the experiments of chapter 12 are in Python (`dwt_hdpcpp.poisson`, `dwt_hdpcpp.synthetic`).

## 8.3 Training in MATLAB

```matlab
pairs = {X1, Y1; X2, Y2; ...};                   % LR-HR pairs
opts.filter = struct('sweeps_per_pair', 8000);   % the article's budget
opts.interscale = hc_interscale_config();        % K = 32, 200,000 pixels per relation, 120 sweeps
model = hc_train(pairs, 2, opts);
[out, rho] = hc_upscale(model, X);
```

`demo_train` builds the T91 image bank exactly as `python/dwt_hdpcpp/datasets.py` does (same 28
images, same crops) and trains with a reduced budget. MATLAB draws its own random numbers, so a
MATLAB-trained model is a different posterior sample from the Python one; every deterministic stage
agrees with Python to rounding error (Sect. 8.4).

## 8.4 Tests

```matlab
>> run_all_tests
parity with Python
  design matrix x2                               max|diff| = 0  (tol 1e-12)  ok
  ...
  hdpcpp_ideal_x3 full HR output                 max|diff| = 1.1e-13  (tol 1e-06)  ok
parity: all passed
smoke test
  messages = sum over all 81 segmentations       max|diff| = 0  (tol 1e-10)  ok
  boundary probabilities: sampler [0 0.036 0.056 0.97 0.027 0.072 0.81]
                          exact   [0 0.036 0.064 0.97 0.026 0.076 0.82]
  tables of 1e14 customers: 17.28, expected 17.10 (0.1 s)
  an image without an edge has no weight
  trained in 10.6 s, learned amplitudes [1;1.004;1.004;1.004;0.4659;0.00221;0.00221;0.00221]
  chelsea crop x2: bicubic 34.784 dB, LL path 35.507 dB, full 35.508 dB
  training pairs: Daub-8 start 30.021 dB, learned filter 30.506 dB
  Poisson noise on the LR image: 27.31 dB -> 31.40 dB after denoising
smoke test: passed
all MATLAB tests passed (33.2 s)
```

`test_parity` compares 180 quantities with the golden vectors that
`python/scripts/export_matlab.py` writes to `matlab/tests/golden/`: design matrices, Daub-8 starts,
seeds, modulated banks, every 2D-DWT band at ×2 and ×3, wavelet zero padding, least-squares
sub-band targets, ideal and bicubic degradations, `imresize`, PSNR, SSIM, patches, the HDP-CPP
duration tables and backward messages (Poisson, geometric and negative-binomial steps), a
Levenberg–Marquardt fit, the sufficient statistics and the exact risk of
[chapter 11](11_mathematics.md), the matched transforms and the blind noise estimate, the tight frame and the noise removal with it, the corrected gains, and
the complete up-scaling with every bundled model (level-0 sub-bands, self-validation gains, LL path,
HR output). `smoke_test` checks the backward messages against the sum over all 81 segmentations of a
four-bin chain, the sampler against an exact posterior and the number of tables of a huge count, trains a small model in MATLAB, and checks that the learned filter improves on the
Daub-8 start and that denoising raises the PSNR. Both run in GNU Octave 8.4 in less than a minute. The HR images
of MATLAB and Python agree to 2.3e-13 grey levels, the learned coefficients of a pair to 1e-14; the largest difference over all
quantities is 3.2e-11 (the exact inverse of a transform, a root found by iteration).
