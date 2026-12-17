# 9. Tests and smoke tests

```bash
python -m pytest python/tests -q          # Python: unit, sampler-correctness and smoke tests
```

```matlab
>> cd matlab; setup_paths; run_all_tests  % MATLAB / Octave: parity with Python and smoke test
```

The Python suite — 77 tests, about 12 s on one core — needs only the files of the repository (the
redistributable images of `data/test_images` and the bundled models); it does not need the fetched
benchmark images.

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
| `test_pipeline_smoke.py` | `test_train_and_upscale_end_to_end` | **smoke test**: train (×2 ideal, ×2 bicubic, ×3 ideal), up-scale, ρ in [0, 1], LL path beats bicubic, save/load gives identical outputs |
| | `test_odd_sizes_and_colour` | odd image sizes and colour up-scaling |
| | `test_noisy_input_is_denoised` | the noise removal inside the up-scaling raises the PSNR by more than 1 dB |
| | `test_bundled_models_beat_bicubic` | every bundled model beats bicubic by more than 0.2 dB on a held-out test image |
| | `test_command_line` | `upscale`, `evaluate`, `info` |

## 9.2 MATLAB / Octave

| File | What it checks |
|---|---|
| `tests/test_parity.m` | every deterministic stage against the Python golden vectors (`matlab/tests/golden`): filters, all 2D-DWT bands, wavelet zero padding, least-squares targets, degradations, `imresize`, PSNR, SSIM, patches, HDP-CPP duration tables and messages (Poisson, geometric and negative-binomial steps), Levenberg–Marquardt, and the complete up-scaling with each bundled model (sub-bands, ρ, LL path, output) — 96 checks |
| `tests/smoke_test.m` | messages against the sum over all 81 segmentations; a small model trained in MATLAB improves on the Daub-8 start; denoising raises the PSNR |
| `tests/run_all_tests.m` | runs both |
