# 9. Tests and smoke tests

```bash
python -m pytest python/tests -q          # Python: unit, sampler-correctness and smoke tests
```

```matlab
>> cd matlab; setup_paths; run_all_tests  % MATLAB / Octave: parity with Python and smoke test
```

The Python suite — 182 tests, about two minutes on one core — runs with the files of the repository alone (the
redistributable images of `data/test_images` and the bundled models). Two groups of tests are skipped where something is missing:
those of the C kernel of the sampler, which is compiled during the tests, without a C compiler, and seven experiments on real images
without the fetched image banks.

## 9.1 Python

| File | Test | What it checks |
|---|---|---|
| `test_filters.py` | `test_design_matrix_round_trip` | ×2, ×3, ×4: amplitude ↔ half filter ↔ symmetric full filter, continuous amplitude on the grid |
| | `test_daub8_start_is_daub8_on_the_grid` | the ×2 start equals the Daub-8 magnitude at the eight grid frequencies; DC at position 9 of the 16-point grid (Fig. 3c) |
| | `test_start_reproduces_constants_and_alias_zeros` | sum of taps √s, every polyphase component 1/√s, alias zeros at 2πj/s |
| | `test_start_bank_is_power_complementary` | the modulated bank of the start is power complementary to 1 % (×2, ×3) |
| | `test_two_state_seed_matches_both_parameter_sets` | N(9, 8)/N(9, 21) and N(9, 10)/N(9, 17) give the same blue/red split (bins 0–3 blue) |
| | `test_modulated_bank_is_qmf_for_x2` | the ×2 bank is the quadrature mirror pair of the article |
| | `test_extremal_phase_daub8` | spectral factorisation: orthonormal, magnitude equal to the closed form |
| `test_dwt.py` | `test_haar_perfect_reconstruction`, `test_orthonormal_daub8_periodic_perfect_reconstruction` | the operators form a perfect-reconstruction transform with orthonormal filters |
| | `test_synthesis_is_the_adjoint_of_analysis` | ⟨A x, y⟩ = ⟨x, Aᵀ y⟩ for ×2 and ×3 |
| | `test_wzp_reproduces_a_flat_image` | wavelet zero padding of a constant image is exact (×2, ×3, ×4) |
| | `test_wavedec_shapes_and_mosaic`, `test_band_names` | two-level decomposition shapes, mosaic layout, LH/HL naming |
| `test_degradation_and_metrics.py` | `test_ideal_degradation_is_exact_on_its_band` | degrade(ideal_upsample(X)) = X, constants preserved |
| | `test_bicubic_matches_matlab_conventions` | resampling rows sum to 1, symmetric layout, constants preserved, output sizes |
| | `test_quantize_rounds_half_away_from_zero` | MATLAB `uint8` rounding and clipping |
| | `test_compound_poisson_moments` | mean and variance of the compound-Poisson noise model (200,000 draws) |
| | `test_colour_conversions`, `test_metrics` | BT.601 round trip, PSNR and SSIM identities |
| `test_hdpcpp.py` | `test_backward_messages_equal_brute_force_enumeration` | the explicit-duration messages equal the sum over all 3⁵ paths (Poisson, geometric and negative-binomial steps) |
| | `test_geometric_steps_give_the_hmm` | with geometric steps the model's likelihood equals the HMM forward algorithm |
| | `test_negbin_steps_connect_geometric_and_poisson` | negative-binomial steps: r = 1 gives the geometric tables exactly, r = 10⁷ the Poisson ones; pmf sums to 1, survival = tail sum, mean 1 + λ |
| | `test_negbin_shape_is_learned_from_the_steps` | the shape posterior (p integrated out): geometric steps → median r ≤ 2, Poisson steps → median r ≥ 24 |
| | `test_segments_round_trip` | segments ↔ state paths, censoring flag |
| | `test_sampler_recovers_a_piecewise_constant_profile` | the blocked Gibbs sampler recovers a three-segment profile and its two boundaries |
| | `test_crt_mean_and_large_counts` | CRT counts: exact mean, Poisson tail for 10⁹ customers |
| `test_filter_learning.py` | `test_jacobian_matches_finite_differences` | exact Jacobian of the reconstruction |
| | `test_lm_recovers_a_known_filter` | Levenberg–Marquardt recovers a known filter to 10⁻⁶ |
| | `test_learn_filter_improves_on_the_start` | sequential HDP-CPP learning beats the Daub-8 start by more than 0.1 dB and stays within 0.15 dB of pooled least squares; DC and symmetry held |
| | `test_x3_filter_learning` | ×3: DC = √3 and the alias zero at 2π/3 held |
| `test_interscale_and_denoise.py` | `test_least_squares_targets_reproduce_a_synthesised_residual` | conjugate-gradient sub-band targets reproduce a residual (×3, where analysis alone is off by more than 10×) |
| | `test_patches_are_mean_removed_and_centred` | patch extraction |
| | `test_interscale_training_and_storage` | two relations as two groups, prediction shapes, save/load identity |
| | `test_gat_stabilises_and_inverts` | Anscombe transform: unit variance and unbiased inverse |
| | `test_two_state_shrinkage_and_denoising` | two-state shrinkage halves the error; denoising raises the PSNR by more than 2 dB |
| `test_poisson_family.py` | `test_s01_homogeneous_poisson_process` … `test_s11_imaging_noise_models` | **one smoke test per scenario** of [chapter 10](10_poisson_family.md): the scenario at a quarter of its size, every closed-form check must hold (146 checks at full size) |
| | `test_panjer_fft_and_closed_forms_agree` | Panjer recursion = negative binomial and Pólya–Aeppli closed forms = FFT law, to 1e-13 |
| | `test_denoise_vst_with_the_gat_is_the_method_denoiser` | `denoise_vst` with the GAT is bit-identical to `denoise` |
| | `test_negative_binomial_vst_and_unbiased_inverse` | Anscombe's negative-binomial transform: unit variance, unbiased inverse |
| | `test_duration_study_smoke` | the four step laws on a synthetic segmentation: valid boundary probabilities and scores |
| | `test_noise_study_smoke[...]` | each of the six noise models through the up-scaling: the matched transform beats no denoising (and, for the filtered shot noise, the white-noise sub-band power) |
| `test_theory.py` | `test_t1_…` to `test_t5_…` | Poisson limit between its bounds; decompounding inverts the Panjer recursion to 1e-13 and scatters as predicted; tails from the tilted process; first-order error of the normal limit |
| | `test_t6_…` | six noise laws: no $`1/x`$ term is left in the variance at the matched offset, the predicted one with $`3a/8`$; exact inverse; simulated moments; the Poisson case is Anscombe's |
| | `test_t7_…`, `test_t8_…`, `test_t9_…` | zero coefficients, variance and kurtosis of Haar coefficients; constant blocks of a line mosaic; covariance of the prior; marginal step law, closest geometric law |
| | `test_t10_t11_sampler_reproduces_the_exact_posterior` | three step laws: Python and C sampler against the posterior summed over all paths |
| | `test_t11_geweke_test_of_the_python_sweep`, `test_t11_independent_runs_keep_the_prior_law` | the sweep leaves the posterior invariant; the update of release 1.0 fails the second test |
| | `test_native_kernel_messages_match_python` | duration tables and messages of the C kernel, 1e-11 |
| | `test_t12_price_and_detection_probability` | exact Bayes factors against the closed-form detection probability |
| | `test_t13_…` | bicubic, Lanczos and linear interpolation are diagonal up to folding (leakage below 1e-13); the degradations in the DCT domain |
| | `test_t14_…` | covariance of DCT coefficients; exact risk against the error measured on 150 images; the best linear estimator; amplitude 1/2 at the band edge |
| | `test_t15_…` | sufficient statistics give the image-domain error (1e-10), the Levenberg–Marquardt filter and its covariance; learning rate of a Gaussian field; the filters of lowest pooled error and of highest mean PSNR as averages of the single-pair filters, and the pair that decides alone |
| | `test_t16_…`, `test_p17_…` | on a Gaussian field the detail path cannot win; blind noise estimate near the Cramér–Rao bound |
| | `test_t18_…`, `test_t19_…` | ratio of the laws with K atoms and with the Dirichlet process: by hand for three labels, mean 1, first-order distance; error change by the gain of a band; scale-free, blurred and Gaussian fields through self-validation |
| `test_synthetic_data.py` | `test_every_data_result_model_and_figure_file_has_a_tag`, `test_result_tables_carry_the_tag_column` | **the data tags**: no file without a tag, every row of every table tagged as the registry says |
| | `test_synthetic_images_are_named_and_tagged`, `test_a_copied_file_keeps_its_tag` | names, PNG text entries, manifest |
| | `test_the_images_are_reproduced_from_the_manifest` | regenerated images have the stored SHA-256 |
| | `test_covariance_of_the_random_fields[…]` | seven families against their closed-form covariance |
| | `test_every_experiment_runs[…]` | **smoke test of every experiment** of [chapter 12](12_synthetic_data.md) at 1 % of its size |
| | `test_training_on_synthetic_images_only`, `test_blind_and_matched_noise_removal` | a model trained without T91 beats the Daub-8 start on a photograph; noise known, matched and estimated |
| `test_pipeline_smoke.py` | `test_train_and_upscale_end_to_end` | **smoke test**: train (×2 ideal, ×2 bicubic, ×3 ideal), up-scale, ρ in [0, 1], LL path beats bicubic, save/load gives identical outputs |
| | `test_odd_sizes_and_colour` | odd image sizes and colour up-scaling |
| | `test_noisy_input_is_denoised` | the noise removal inside the up-scaling raises the PSNR by more than 1 dB |
| | `test_bundled_models_beat_bicubic` | every bundled model beats bicubic by more than 0.2 dB on a held-out test image |
| | `test_command_line` | `upscale`, `evaluate`, `info` |

## 9.2 MATLAB / Octave

| File | What it checks |
|---|---|
| `tests/test_parity.m` | every deterministic stage against the Python golden vectors (`matlab/tests/golden`): filters, all 2D-DWT bands, wavelet zero padding, least-squares targets, degradations, `imresize`, PSNR, SSIM, patches, HDP-CPP duration tables and messages (Poisson, geometric and negative-binomial steps), Levenberg–Marquardt, the sufficient statistics and exact risk of [chapter 11](11_mathematics.md), matched transforms, blind noise estimate, the corrected gains, and the complete up-scaling with each bundled model (sub-bands, ρ, LL path, output) — 176 checks |
| `tests/smoke_test.m` | messages against the sum over all 81 segmentations; the sampler against the exact posterior; a small model trained in MATLAB improves on the Daub-8 start; denoising raises the PSNR |
| `tests/run_all_tests.m` | runs both |
