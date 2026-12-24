# 5. Experiments and ablation

Every number of this chapter is read from `results/*.csv`, written by
`python/scripts/run_experiments.py`, and placed in the tables by `python/scripts/make_tables.py`.

## 5.1 Protocol

* **Image banks.** Set5, Set14, BSD100 (B-100) and Urban100 (U-100, full resolution) — the four
  image banks of Tables 1–2 of the article ([data/README.md](../data/README.md)).
* **Degradations.** *Ideal*: ideal low-pass at π/s and pixel-centre decimation, the article's
  protocol ("LR images are derived using ideal LPF at π/2 then down-sampled by factor of two").
  *Bicubic*: MATLAB `imresize(·, 1/s, 'bicubic')`, the degradation of the standard benchmark LR
  images. A model is trained for each degradation and scale (four bundled models).
* **Training.** 28 T91 images, 8000 blocked Gibbs sweeps per pair (article budget), inter-scale
  HDP with 32 atoms; nothing of the test images is seen in training.
* **Scoring.** HR luma (BT.601, rounded; single-channel files on raw intensity) cropped to a
  multiple of $`s`$; LR rounded to 8 bits; outputs rounded to 8 bits; PSNR and SSIM on the luma with
  an $`s`$-pixel border excluded. This protocol reproduces the bicubic values of the literature: at
  ×2 33.65 / 30.23 / 29.55 / 26.87 dB on Set5 / Set14 / B100 / U100 (literature: 33.66 / 30.24 /
  29.56 / 26.88), at ×3 30.39 / 27.54 / 27.20 / 24.46 dB.
* **Time.** Wall-clock seconds of one up-scaling on one CPU thread (Python, NumPy/SciPy), training
  excluded.
* **Methods.** bicubic and Lanczos-3 (MATLAB `imresize`); ideal (DCT) interpolation — the exact
  inverse of the ideal degradation on its pass band; Daub-8 start (wavelet zero padding with the
  symmetrised Daub-8); HDP-CPP LL path (the learned filter bank alone); HDP-CPP (full method).

## 5.2 Results on the four image banks

PSNR (dB) / SSIM, mean over the image bank; best PSNR in bold.

**×2, ideal degradation (the article's protocol)**

<!-- BEGIN:main_x2_ideal -->
| Image bank | bicubic | Lanczos-3 | ideal (DCT) | Daub-8 start | HDP-CPP, LL path | **HDP-CPP** |
|---|---|---|---|---|---|---|
| Set5 | 34.19 / 0.9316 | 34.82 / 0.9360 | **35.54** / 0.9391 | 34.53 / 0.9289 | 35.15 / 0.9375 | 35.34 / 0.9401 |
| Set14 | 30.56 / 0.8734 | 31.02 / 0.8829 | **31.61** / 0.8914 | 30.76 / 0.8761 | 31.28 / 0.8876 | 31.50 / 0.8898 |
| B100 | 29.84 / 0.8506 | 30.23 / 0.8626 | **30.74** / 0.8738 | 30.03 / 0.8573 | 30.46 / 0.8691 | 30.63 / 0.8712 |
| U100 | 27.16 / 0.8403 | 27.57 / 0.8493 | **28.10** / 0.8556 | 27.37 / 0.8387 | 27.81 / 0.8530 | 28.07 / 0.8598 |
<!-- END:main_x2_ideal -->

**×2, bicubic degradation (standard benchmark)**

<!-- BEGIN:main_x2_bicubic -->
| Image bank | bicubic | Lanczos-3 | ideal (DCT) | Daub-8 start | HDP-CPP, LL path | **HDP-CPP** |
|---|---|---|---|---|---|---|
| Set5 | 33.65 / 0.9296 | 34.29 / 0.9357 | 34.51 / 0.9352 | 34.55 / 0.9395 | 35.21 / 0.9429 | **35.60** / 0.9476 |
| Set14 | 30.23 / 0.8684 | 30.68 / 0.8784 | 30.81 / 0.8776 | 30.93 / 0.8861 | 31.40 / 0.8959 | **31.71** / 0.8992 |
| B100 | 29.55 / 0.8429 | 29.91 / 0.8543 | 29.99 / 0.8538 | 30.17 / 0.8638 | 30.55 / 0.8769 | **30.75** / 0.8797 |
| U100 | 26.87 / 0.8399 | 27.25 / 0.8496 | 27.33 / 0.8439 | 27.50 / 0.8589 | 27.91 / 0.8667 | **28.21** / 0.8738 |
<!-- END:main_x2_bicubic -->

**×3, ideal degradation**

<!-- BEGIN:main_x3_ideal -->
| Image bank | bicubic | Lanczos-3 | ideal (DCT) | Daub-8 start | HDP-CPP, LL path | **HDP-CPP** |
|---|---|---|---|---|---|---|
| Set5 | 30.72 / 0.8652 | 31.13 / 0.8704 | **31.61** / 0.8740 | 30.92 / 0.8587 | 31.34 / 0.8709 | 31.37 / 0.8716 |
| Set14 | 27.76 / 0.7745 | 28.06 / 0.7842 | **28.45** / 0.7931 | 27.89 / 0.7754 | 28.24 / 0.7884 | 28.34 / 0.7890 |
| B100 | 27.35 / 0.7421 | 27.57 / 0.7532 | **27.86** / 0.7641 | 27.45 / 0.7475 | 27.71 / 0.7592 | 27.79 / 0.7601 |
| U100 | 24.63 / 0.7305 | 24.87 / 0.7392 | **25.20** / 0.7461 | 24.75 / 0.7272 | 25.02 / 0.7420 | 25.12 / 0.7465 |
<!-- END:main_x3_ideal -->

**×3, bicubic degradation**

<!-- BEGIN:main_x3_bicubic -->
| Image bank | bicubic | Lanczos-3 | ideal (DCT) | Daub-8 start | HDP-CPP, LL path | **HDP-CPP** |
|---|---|---|---|---|---|---|
| Set5 | 30.39 / 0.8681 | 30.81 / 0.8747 | 30.92 / 0.8715 | 31.01 / 0.8802 | 31.42 / 0.8826 | **31.55** / 0.8838 |
| Set14 | 27.54 / 0.7735 | 27.82 / 0.7824 | 27.92 / 0.7801 | 28.01 / 0.7918 | 28.32 / 0.8015 | **28.44** / 0.8025 |
| B100 | 27.20 / 0.7386 | 27.40 / 0.7478 | 27.44 / 0.7457 | 27.56 / 0.7579 | 27.78 / 0.7703 | **27.85** / 0.7706 |
| U100 | 24.46 / 0.7343 | 24.68 / 0.7424 | 24.73 / 0.7358 | 24.85 / 0.7524 | 25.09 / 0.7591 | **25.19** / 0.7628 |
<!-- END:main_x3_bicubic -->

![Gains over bicubic](figures/fig12_benchmarks.png)

**Reading the results.**

* **Bicubic degradation.** HDP-CPP is the best of the measured methods on every image bank and
  both scales: +1.95 / +1.48 / +1.20 / +1.34 dB over bicubic interpolation at ×2 (Set5 / Set14 /
  B100 / U100) and +1.16 / +0.90 / +0.65 / +0.74 dB at ×3, with the highest SSIM everywhere. Most
  of the gain — 77–83 % at ×2, 86–89 % at ×3 — is the learned filter (LL path): it inverts the
  attenuation of the bicubic down-sampler (at ×2 its response rises to 1.32 at 3π/8), which
  neither bicubic nor Lanczos interpolation can. The inter-scale detail path adds 0.20–0.40 dB at
  ×2 and 0.08–0.12 dB at ×3.
* **Ideal degradation.** The ideal (DCT) interpolation recovers the pass band exactly and is the
  best of the measured linear methods; the learned 16-tap filter comes within 0.4 dB of it at ×2 (the 23-tap filter
  within 0.3 dB at ×3), and the detail path closes half to nine tenths of the remaining gap at ×2:
  on Urban100 ×2 HDP-CPP is 0.03 dB below it in PSNR and above it in SSIM (0.8598 against 0.8556);
  on Set5 ×2 and Urban100 ×3 its SSIM is higher too. On images made of sharp edges the full method
  passes the ideal interpolation by up to 1.5 dB ([Sect. 5.4](#54-the-redistributable-test-images)).
* **Scale.** The learned filter's advantage holds at ×3 (3-band filter bank); the detail path
  adds at most 0.12 dB at ×3, against 0.17–0.40 dB at ×2, with eight detail sub-bands to predict
  instead of three.

## 5.3 The article's published values and this implementation

The article reports (Tables 1–2, transcribed in [`paper_results/`](../paper_results)):

**Table 1 of the article, ×2 — PSNR (dB) / SSIM**

<!-- BEGIN:paper_x2 -->
| Image bank | [3] HDP-HMM | [16] CSFM | [17] SRFBN | [18] CFSRCNN | [19] CERN | [20] MSRN | Proposed (HDP-CPP) |
|---|---|---|---|---|---|---|---|
| Set5 | 38.13 / 0.952 | 38.26 / 0.961 | 38.11 / 0.960 | 37.79 / 0.959 | 38.18 / 0.961 | 38.08 / 0.960 | 38.14 / 0.959 |
| Set14 | 33.95 / 0.913 | 34.07 / 0.921 | 33.82 / 0.919 | 33.51 / 0.916 | 33.88 / 0.919 | 33.74 / 0.917 | 33.97 / 0.920 |
| B100 | 33.42 / 0.897 | 32.37 / 0.902 | 32.29 / 0.901 | 32.11 / 0.898 | 32.30 / 0.901 | 33.23 / 0.901 | 33.48 / 0.900 |
| U100 | 32.72 / 0.931 | 33.12 / 0.936 | 32.62 / 0.932 | 32.07 / 0.927 | 32.66 / 0.933 | 32.22 / 0.932 | 32.77 / 0.935 |
<!-- END:paper_x2 -->

**Table 2 of the article, ×3 — PSNR (dB) / SSIM**

<!-- BEGIN:paper_x3 -->
| Image bank | [3] HDP-HMM | [16] CSFM | [17] SRFBN | [18] CFSRCNN | [19] CERN | [20] MSRN | Proposed (HDP-CPP) |
|---|---|---|---|---|---|---|---|
| Set5 | 34.46 / 0.923 | 34.76 / 0.930 | 34.70 / 0.929 | 34.24 / 0.925 | 34.62 / 0.928 | 34.35 / 0.926 | 34.48 / 0.926 |
| Set14 | 30.76 / 0.846 | 30.63 / 0.847 | 30.51 / 0.846 | 30.27 / 0.841 | 30.51 / 0.845 | 30.34 / 0.839 | 30.78 / 0.850 |
| B100 | 29.33 / 0.801 | 29.30 / 0.810 | 29.24 / 0.808 | 29.03 / 0.803 | 29.21 / 0.805 | 29.08 / 0.804 | 29.34 / 0.803 |
| U100 | 28.75 / 0.860 | 28.98 / 0.868 | 28.73 / 0.864 | 28.04 / 0.849 | 28.61 / 0.861 | 28.08 / 0.855 | 28.76 / 0.863 |
<!-- END:paper_x3 -->

Side by side with the measurements of this implementation on the same image banks:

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

The implementation of this repository does not reach the published values: at ×2 it measures
2.26–4.56 dB below them under the standard bicubic degradation and 2.47–4.70 dB below them under
the article's ideal degradation; at ×3 the gaps are 1.49–3.57 dB and 1.55–3.64 dB. The scoring protocol
reproduces the literature's bicubic baselines to 0.01 dB, so the difference is not a protocol
offset. The published values lie at the level of the deep networks of the comparison
(37.79–38.26 dB on Set5 ×2), while the measured method — a learned 16-tap filter bank (7 free
coefficients) and a mixture of 32 local Gaussian operators trained on 28 images — gains
1.2–2.0 dB over bicubic interpolation at ×2. The measured run time per image
is 0.15–1.27 s at ×2 and 0.09–0.77 s at ×3 (one thread), against the published 0.62–0.65 s and
1.51–1.55 s.

## 5.4 The redistributable test images

Per image, ×2, ideal degradation (PSNR in dB; "details" = full method − LL path; ρ = mean
self-validation gain over the three bands):

<!-- BEGIN:test_images_x2_ideal -->
| Image | bicubic | Lanczos-3 | ideal (DCT) | Daub-8 start | HDP-CPP, LL path | **HDP-CPP** | details | vs bicubic | mean ρ |
|---|---|---|---|---|---|---|---|---|---|
| `camera` | 30.12 | 30.46 | 30.83 | 30.31 | 30.65 | 30.75 | +0.10 | +0.63 | 0.98 |
| `astronaut` | 30.77 | 31.28 | 31.83 | 31.10 | 31.55 | 31.76 | +0.21 | +0.99 | 0.80 |
| `chelsea` | 34.09 | 34.46 | 34.96 | 34.27 | 34.69 | 34.67 | -0.01 | +0.58 | 0.33 |
| `coffee` | 29.71 | 30.12 | 30.66 | 29.92 | 30.37 | 30.43 | +0.06 | +0.73 | 0.90 |
| `text` | 33.44 | 34.28 | 35.10 | 33.91 | 34.71 | 34.66 | -0.05 | +1.22 | 0.41 |
| `horse` | 24.44 | 24.79 | 24.99 | 24.94 | 24.94 | 26.51 | +1.57 | +2.07 | 1.00 |
| `brick` | 36.99 | 37.85 | 38.46 | 37.55 | 38.07 | 37.47 | -0.61 | +0.48 | 0.41 |
| `rocket` | 31.22 | 31.48 | 31.83 | 31.35 | 31.64 | 31.69 | +0.05 | +0.47 | 0.45 |
| `grass` | 23.67 | 24.06 | 24.56 | 23.86 | 24.29 | 24.31 | +0.02 | +0.64 | 0.33 |
| `gravel` | 28.06 | 28.70 | 29.42 | 28.41 | 29.04 | 29.09 | +0.04 | +1.03 | 0.18 |
| `coins` | 27.57 | 27.94 | 28.36 | 27.78 | 28.14 | 28.79 | +0.66 | +1.22 | 1.00 |
| `ihc` | 33.85 | 34.66 | 35.48 | 34.36 | 35.04 | 35.01 | -0.03 | +1.17 | 0.25 |
| `retina` | 51.12 | 51.61 | 52.14 | 51.14 | 51.83 | 51.73 | -0.10 | +0.60 | 0.24 |
| `hubble` | 33.45 | 34.03 | 34.68 | 33.79 | 34.33 | 34.31 | -0.02 | +0.86 | 0.66 |
| `zoneplate` | 10.45 | 10.56 | 10.70 | 10.53 | 10.65 | 10.65 | -0.00 | +0.20 | 0.34 |
| `siemens` | 20.85 | 21.44 | 22.08 | 21.32 | 21.68 | 23.04 | +1.36 | +2.20 | 1.00 |
<!-- END:test_images_x2_ideal -->

Per image, ×2, bicubic degradation:

<!-- BEGIN:test_images_x2_bicubic -->
| Image | bicubic | Lanczos-3 | ideal (DCT) | Daub-8 start | HDP-CPP, LL path | **HDP-CPP** | details | vs bicubic | mean ρ |
|---|---|---|---|---|---|---|---|---|---|
| `camera` | 29.89 | 30.22 | 30.27 | 30.40 | 30.72 | 30.87 | +0.15 | +0.98 | 0.75 |
| `astronaut` | 30.38 | 30.88 | 31.00 | 31.15 | 31.69 | 32.04 | +0.35 | +1.66 | 0.63 |
| `chelsea` | 33.81 | 34.14 | 34.24 | 34.39 | 34.76 | 34.76 | +0.00 | +0.95 | 0.18 |
| `coffee` | 29.33 | 29.73 | 29.88 | 29.99 | 30.48 | 30.61 | +0.13 | +1.28 | 0.63 |
| `text` | 32.69 | 33.54 | 33.92 | 33.81 | 34.69 | 34.88 | +0.19 | +2.19 | 0.39 |
| `horse` | 24.38 | 24.70 | 24.74 | 24.93 | 25.47 | 26.83 | +1.36 | +2.46 | 1.00 |
| `brick` | 36.33 | 37.35 | 37.39 | 37.56 | 38.21 | 38.51 | +0.29 | +2.17 | 0.20 |
| `rocket` | 31.09 | 31.30 | 31.29 | 31.52 | 31.75 | 31.75 | +0.00 | +0.66 | 0.20 |
| `grass` | 23.36 | 23.73 | 23.84 | 23.96 | 24.36 | 24.38 | +0.02 | +1.02 | 0.22 |
| `gravel` | 27.49 | 28.14 | 28.36 | 28.43 | 29.12 | 29.20 | +0.08 | +1.71 | 0.30 |
| `coins` | 27.27 | 27.62 | 27.69 | 27.86 | 28.23 | 28.96 | +0.73 | +1.69 | 0.97 |
| `ihc` | 33.09 | 33.89 | 34.19 | 34.29 | 35.19 | 35.20 | +0.01 | +2.11 | 0.21 |
| `retina` | 50.49 | 51.05 | 51.22 | 51.06 | 51.13 | 51.11 | -0.02 | +0.63 | 0.08 |
| `hubble` | 32.93 | 33.51 | 33.72 | 33.78 | 34.41 | 34.52 | +0.10 | +1.59 | 0.57 |
| `zoneplate` | 10.43 | 10.49 | 10.44 | 10.64 | 10.71 | 10.71 | +0.00 | +0.28 | 0.15 |
| `siemens` | 20.39 | 20.94 | 21.14 | 21.18 | 21.81 | 23.20 | +1.38 | +2.80 | 1.00 |
<!-- END:test_images_x2_bicubic -->

Per image, ×3, ideal and bicubic degradation:

<!-- BEGIN:test_images_x3_ideal -->
| Image | bicubic | Lanczos-3 | ideal (DCT) | Daub-8 start | HDP-CPP, LL path | **HDP-CPP** | details | vs bicubic | mean ρ |
|---|---|---|---|---|---|---|---|---|---|
| `camera` | 27.93 | 28.23 | 28.59 | 28.09 | 28.39 | 28.45 | +0.05 | +0.52 | 0.86 |
| `astronaut` | 27.61 | 27.99 | 28.39 | 27.85 | 28.20 | 28.30 | +0.11 | +0.69 | 0.51 |
| `chelsea` | 31.61 | 31.84 | 32.12 | 31.72 | 31.97 | 31.96 | -0.01 | +0.36 | 0.21 |
| `coffee` | 27.33 | 27.56 | 27.86 | 27.44 | 27.70 | 27.73 | +0.03 | +0.40 | 0.76 |
| `text` | 29.04 | 29.47 | 29.94 | 29.29 | 29.69 | 29.71 | +0.02 | +0.67 | 0.34 |
| `horse` | 22.26 | 22.56 | 22.74 | 22.64 | 22.70 | 23.49 | +0.79 | +1.23 | 0.87 |
| `brick` | 32.25 | 33.26 | 34.44 | 32.74 | 33.79 | 33.96 | +0.16 | +1.71 | 0.31 |
| `rocket` | 29.39 | 29.50 | 29.69 | 29.43 | 29.59 | 29.60 | +0.01 | +0.21 | 0.21 |
| `grass` | 21.24 | 21.48 | 21.79 | 21.35 | 21.62 | 21.62 | -0.00 | +0.38 | 0.14 |
| `gravel` | 24.49 | 24.90 | 25.40 | 24.69 | 25.13 | 25.13 | -0.00 | +0.64 | 0.21 |
| `coins` | 25.08 | 25.34 | 25.63 | 25.21 | 25.49 | 25.93 | +0.44 | +0.85 | 0.54 |
| `ihc` | 29.50 | 29.93 | 30.47 | 29.70 | 30.18 | 30.17 | -0.02 | +0.66 | 0.29 |
| `retina` | 47.43 | 47.92 | 48.43 | 47.58 | 48.17 | 47.95 | -0.21 | +0.52 | 0.34 |
| `hubble` | 30.13 | 30.52 | 30.99 | 30.35 | 30.73 | 30.73 | +0.00 | +0.60 | 0.63 |
| `zoneplate` | 9.62 | 9.67 | 9.74 | 9.65 | 9.70 | 9.69 | -0.01 | +0.07 | 0.75 |
| `siemens` | 17.69 | 18.18 | 18.57 | 18.15 | 18.39 | 18.58 | +0.19 | +0.89 | 0.43 |
<!-- END:test_images_x3_ideal -->

<!-- BEGIN:test_images_x3_bicubic -->
| Image | bicubic | Lanczos-3 | ideal (DCT) | Daub-8 start | HDP-CPP, LL path | **HDP-CPP** | details | vs bicubic | mean ρ |
|---|---|---|---|---|---|---|---|---|---|
| `camera` | 27.67 | 27.96 | 28.09 | 28.13 | 28.44 | 28.53 | +0.09 | +0.86 | 0.60 |
| `astronaut` | 27.36 | 27.72 | 27.81 | 27.91 | 28.31 | 28.50 | +0.20 | +1.15 | 0.52 |
| `chelsea` | 31.44 | 31.66 | 31.69 | 31.81 | 32.01 | 31.97 | -0.04 | +0.53 | 0.28 |
| `coffee` | 27.15 | 27.36 | 27.42 | 27.51 | 27.76 | 27.81 | +0.05 | +0.66 | 0.54 |
| `text` | 28.71 | 29.11 | 29.18 | 29.42 | 29.86 | 30.00 | +0.14 | +1.28 | 0.47 |
| `horse` | 22.23 | 22.51 | 22.56 | 22.66 | 23.09 | 23.80 | +0.71 | +1.57 | 0.73 |
| `brick` | 31.35 | 32.30 | 32.99 | 32.60 | 33.72 | 33.70 | -0.02 | +2.35 | 0.18 |
| `rocket` | 29.39 | 29.46 | 29.42 | 29.58 | 29.65 | 29.61 | -0.04 | +0.22 | 0.22 |
| `grass` | 21.07 | 21.29 | 21.33 | 21.45 | 21.69 | 21.65 | -0.04 | +0.57 | 0.39 |
| `gravel` | 24.15 | 24.55 | 24.69 | 24.78 | 25.21 | 25.15 | -0.06 | +1.00 | 0.45 |
| `coins` | 24.89 | 25.13 | 25.18 | 25.29 | 25.54 | 25.97 | +0.43 | +1.08 | 0.43 |
| `ihc` | 29.19 | 29.59 | 29.70 | 29.83 | 30.27 | 30.19 | -0.07 | +1.00 | 0.45 |
| `retina` | 46.97 | 47.48 | 47.60 | 47.62 | 47.94 | 47.87 | -0.07 | +0.90 | 0.35 |
| `hubble` | 29.82 | 30.19 | 30.32 | 30.40 | 30.82 | 30.85 | +0.03 | +1.02 | 0.48 |
| `zoneplate` | 9.62 | 9.64 | 9.63 | 9.69 | 9.72 | 9.70 | -0.02 | +0.08 | 0.50 |
| `siemens` | 17.34 | 17.78 | 17.90 | 17.99 | 18.52 | 18.64 | +0.12 | +1.30 | 0.54 |
<!-- END:test_images_x3_bicubic -->

## 5.5 Self-validation across scales

The gain ρ of each detail band is measured on relation 2 → 1, inside the LR image, where the
answer is known without the HR image; the question is whether it predicts the gain that would be
best on relation 1 → 0, which needs the HR image. Bundled ideal ×2 model, Set14 + B100 (114 images);
"gain" = PSNR of the full method − PSNR of the LL path.

<!-- BEGIN:self_validation -->
| Set14 + B100, ×2, ideal | without self-validation | with self-validation |
|---|---|---|
| mean gain of the detail path (dB) | +0.126 | +0.175 |
| images with a loss | 40 / 114 | 3 / 114 |
| worst image (dB) | -0.160 | -0.013 |
| best image (dB) | +1.385 | +1.385 |
<!-- END:self_validation -->

<!-- BEGIN:self_validation_corr -->
Correlation of ρ(2→1) with the best ρ(1→0) over 342 image-band pairs: 0.75.
<!-- END:self_validation_corr -->

![Self-validation](figures/fig09_self_validation.png)

ρ measured on relation 2 → 1 follows the best ρ of relation 1 → 0 (panel a). Applied per band, it
turns the detail path from a mixed result — 40 of the 114 images lose PSNR, down to −0.16 dB —
into one where 3 images lose, by at most 0.013 dB, and raises the mean gain from +0.126 to
+0.175 dB; the images where the detail path helps most keep their full gain (up to +1.38 dB,
panel b). [Theorem 19](11_mathematics.md#1119-self-validation-across-scales) says when the gain found one
octave lower is the right one, and what a blur does to it;
[E11](12_synthetic_data.md#1214-e11--self-validation-across-scales) checks it on synthetic images.

## 5.6 Ablation study

Twelve variants and two reference methods on Set14 + B100 (114 images), ×2; Δ against the Daub-8
start (A2). The filter variants A3–A6 are trained on the same 28 pairs with 1000 sweeps per pair
([Sect. 5.8](#58-gibbs-sampling-budget) shows that the budget does not change the filter); A8 and
A9 keep the learned filter of the bundled model and retrain only the inter-scale HDP; A7, A10 and
A11 are the bundled models.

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

![Ablation](figures/fig13_ablation.png)

* **Symmetrising** the extremal-phase Daub-8 filter is indispensable: without it the wavelet zero
  padding shifts and distorts the image (A1, −12.2 dB).
* **Learning the filter** adds 0.45 dB (ideal) and 0.40 dB (bicubic) to the Daub-8 start (A7
  against A2).
* **The prior of the filter does not change the result with 28 pairs.** Pooled least squares (A3),
  the HDP-HMM (A4), the HDP-CPP without precision weights and CRP seating (A6) and the HDP-CPP (A7)
  agree to within 0.005 dB. The highest-PSNR coefficients of single pairs scatter by up to 0.038
  around their mean (in units of √s), but the 28 pairs together fix every free coefficient to a
  posterior s.d. of at most 0.007, where the prior no longer moves it.
  [Sect. 5.7](#57-size-of-the-image-bank-and-the-prior-of-the-filter) measures the prior on
  smaller image banks.
* **Restricting the clusters to the two states of the seed** (A5, K = 2) loses 0.91 dB (ideal) and
  0.74 dB (bicubic) against A7 and falls below the Daub-8 start: two cluster values cannot
  represent the transition band (0.47 at π/2 under ideal degradation; 1.32 at 3π/8 and 0.91 at
  π/2 under bicubic degradation).
* **The detail path** adds 0.17 dB (ideal) and 0.22 dB (bicubic) to the LL path (A11 against A7);
  with a single Gaussian operator (A8) it adds nothing — the gain comes from the mixture of local
  operators.
* **Training the operators on relation 2 → 1 as well** (A11 against A9) changes the PSNR by
  +0.010 dB (ideal) and −0.002 dB (bicubic).
* **Self-validation** (A11 against A10) adds 0.048 dB under ideal degradation and costs 0.014 dB
  under bicubic degradation; per image it removes the losses of the detail path
  ([Sect. 5.5](#55-self-validation-across-scales)).
* **The true level-0 sub-bands** (A12, least-squares fit to the HR image) reach 42.97 dB (ideal)
  and 46.87 dB (bicubic): +12.4 dB and +16.2 dB over the LL path, the bound for any predictor of
  the detail sub-bands.

## 5.7 Size of the image bank and the prior of the filter

Mean PSNR (dB) on Set5 + Set14 (19 images), ×2; image bank = J images evenly spaced through the
sorted T91 list (J = 28 is the bank of the bundled models); filter and inter-scale HDP trained
with 1000 sweeps per pair.

<!-- BEGIN:gallery_size -->
| Degradation | Output | J = 1 | J = 2 | J = 4 | J = 7 | J = 14 | J = 28 | J = 56 | J = 91 |
|---|---|---|---|---|---|---|---|---|---|
| ideal | LL path | 32.268 | 32.284 | 32.284 | 32.296 | 32.298 | 32.298 | 32.298 | 32.298 |
| ideal | full | 32.307 | 32.389 | 32.456 | 32.459 | 32.487 | 32.512 | 32.505 | 32.502 |
| bicubic | LL path | 31.355 | 32.390 | 32.389 | 32.400 | 32.400 | 32.400 | 32.400 | 32.400 |
| bicubic | full | 31.600 | 32.564 | 32.670 | 32.707 | 32.699 | 32.739 | 32.711 | 32.720 |
<!-- END:gallery_size -->

![Image-bank size](figures/fig14_gallery_size.png)

The learned filter needs very few images: under ideal degradation one pair already gives an LL
path within 0.03 dB of the one learned from 91 pairs, and from J = 7 on the LL path is constant to
0.002 dB; under bicubic degradation two pairs come within 0.01 dB. The inter-scale detail path needs more data:
its gain over the LL path grows from 0.04 dB (ideal) and 0.25 dB (bicubic) at J = 1 to 0.21 dB and
0.34 dB at J = 28, and does not grow further with 56 or 91 pairs.

The prior of the filter against the size of the image bank — LL path only; pooled least squares
(no prior), HDP-CPP (Poisson steps) and HDP-HMM (geometric steps), three seeds each, 1000 sweeps
per pair:

<!-- BEGIN:prior_vs_bank_size -->
| Degradation | Prior of the filter | J = 1 | J = 2 | J = 4 | J = 7 | J = 14 | J = 28 |
|---|---|---|---|---|---|---|---|
| ideal | pooled least squares | 32.298 | 32.298 | 32.296 | 32.297 | 32.298 | 32.297 |
| ideal | HDP-CPP (Poisson steps) | 32.268 | 32.284 | 32.285 | 32.294 | 32.298 | 32.298 |
| ideal | HDP-HMM (geometric steps) | 32.271 | 32.283 | 32.285 | 32.296 | 32.298 | 32.298 |
| bicubic | pooled least squares | 32.399 | 32.399 | 32.400 | 32.400 | 32.400 | 32.400 |
| bicubic | HDP-CPP (Poisson steps) | 31.871 | 32.386 | 32.390 | 32.399 | 32.400 | 32.400 |
| bicubic | HDP-HMM (geometric steps) | 32.111 | 32.385 | 32.389 | 32.396 | 32.400 | 32.400 |
<!-- END:prior_vs_bank_size -->

![Prior of the filter](figures/fig18_prior_vs_bank_size.png)

The prior of the filter does not improve on pooled least squares at any bank size measured. Theorem 15
gives the reason ([Sect. 11.15](11_mathematics.md#1115-sufficient-statistics-and-the-learning-curve)): all that a prior can
remove is the variance of the least-squares filter, and with two photographs that variance is worth
0.005 to 0.013 dB. With one or two pairs every bin carries one or two highest-PSNR coefficients, which one cluster with a
wide spread explains nearly as well as separate clusters do, and the prior's preference for longer
segments ties bins that the least-squares solution keeps apart — under
bicubic degradation with one pair it pulls the peak at 3π/8 from 1.33 down to 1.09–1.25 and costs
0.53 dB (Poisson steps) and 0.29 dB (geometric steps) on average over the seeds. From J = 14 on,
the three estimators agree to 0.001 dB.

## 5.8 Gibbs sampling budget

<!-- BEGIN:gibbs_budget -->
| Degradation | Sweeps per pair | PSNR (mean of 3 seeds) | range over seeds | largest s.d. of a coefficient | segments | seconds |
|---|---|---|---|---|---|---|
| ideal | 10 | 32.2952 | 0.0053 | 0.0071 | 5.3 | 2 |
| ideal | 100 | 32.2983 | 0.0003 | 0.0009 | 6.0 | 4 |
| ideal | 1000 | 32.2984 | 0.0001 | 0.0002 | 6.0 | 22 |
| ideal | 8000 | 32.2985 | 0.0000 | 0.0001 | 6.0 | 158 |
| bicubic | 10 | 32.3909 | 0.0129 | 0.0069 | 6.3 | 2 |
| bicubic | 100 | 32.3993 | 0.0005 | 0.0012 | 7.0 | 4 |
| bicubic | 1000 | 32.3996 | 0.0002 | 0.0002 | 7.0 | 21 |
| bicubic | 8000 | 32.3994 | 0.0001 | 0.0001 | 7.0 | 155 |
<!-- END:gibbs_budget -->

![Gibbs budget](figures/fig15_gibbs_budget.png)

The LL path of the ×2 filter learned from the 28 pairs, three seeds per budget. From 100 sweeps per
pair on, the three chains give the same filter (largest seed-to-seed s.d. of a coefficient 0.0012,
in units of √s) and the same PSNR to 0.0005 dB, with 6 (ideal) and 7 (bicubic) segments. With 10
sweeps per pair the segmentation has not settled (5.3 and 6.3 segments on average) and the PSNR
varies by 0.005–0.013 dB. The article's budget of 8000 sweeps per pair is 80 times what the filter
needs; the training time of the filter grows with the budget from 2 s (10 sweeps per pair) to
155–158 s (8000).

## 5.9 Compound-Poisson noise and the post-filter

Noise of the compound-Poisson model ([chapter 6](06_compound_poisson_process.md#66-the-cpp-as-a-model-of-image-formation-poisson-noise))
on the LR images of Set5 + Set14 (ideal ×2 model; one noise draw per image, fixed seeds). "poisson
a" = events worth a grey levels each (variance a·x); "cpp" adds Gaussian marks
(σ_D = 0.5) and read-out noise (σ_r = 2). PSNR (dB) / SSIM against the clean HR image:

<!-- BEGIN:noise -->
| Noise (LR image) | LR PSNR | bicubic | HDP-CPP, no denoising | HDP-CPP + post-filter 0.7 | HDP-CPP + CPP denoising | HDP-CPP + CPP denoising + post-filter 0.5 |
|---|---|---|---|---|---|---|
| poisson a=0.25 | 33.62 | 29.73 / 0.807 | 29.77 / 0.793 | 30.09 / 0.826 | 30.58 / 0.840 | 30.50 / 0.844 |
| poisson a=1 | 27.60 | 27.00 / 0.671 | 26.34 / 0.633 | 27.71 / 0.709 | 28.52 / 0.768 | 28.51 / 0.775 |
| poisson a=4 | 21.58 | 22.68 / 0.462 | 21.56 / 0.414 | 23.70 / 0.510 | 25.89 / 0.666 | 25.92 / 0.673 |
| cpp a=1, sD=0.5, sr=2 | 26.51 | 26.33 / 0.636 | 25.56 / 0.595 | 27.10 / 0.678 | 28.07 / 0.752 | 28.07 / 0.759 |
<!-- END:noise -->

Up-scaling a noisy image without denoising enlarges the noise with the image: HDP-CPP then falls
below bicubic interpolation from a = 1 on. The compound-Poisson denoising inside the up-scaling
(generalised Anscombe transform, two-state shrinkage of a two-level decomposition)
reverses this: +0.85 to +3.20 dB over bicubic interpolation of the noisy image, +0.81 to
+4.33 dB over HDP-CPP without denoising, and higher SSIM in every setting; the gain grows with the
noise. A Gaussian post-filter alone recovers part of the loss (+0.36 to +1.02 dB over bicubic);
after denoising a post-filter of σ = 0.5 changes the PSNR by −0.08 to +0.04 dB and raises the SSIM a little.

**The filter bank of the noise removal.** The learned filters amplify the frequencies that the down-sampling has weakened. A denoiser that decomposes the image with them subtracts
the noise more than once ([Proposition 20](11_mathematics.md#1120-the-tight-frame-next-to-the-learned-bank)); releases 1.0 and 1.1 did so. The noise removal now uses the
tight frame closest to the learned bank. PSNR (dB) on Set5 + Set14 for the four models (`run_experiments.py noisebank`):

<!-- BEGIN:noise_bank -->
| Model | Noise | bicubic | HDP-CPP, no denoising | bank as learned (release 1.1) | tight frame | difference |
|---|---|---|---|---|---|---|
| ×2, ideal | poisson a = 0.25 | 29.73 | 29.77 | 30.57 | **30.58** | +0.01 |
| ×2, ideal | poisson a = 1 | 27.00 | 26.34 | 28.39 | **28.52** | +0.13 |
| ×2, ideal | poisson a = 4, σ_r = 3 | 22.61 | 21.48 | 25.31 | **25.84** | +0.53 |
| ×2, bicubic | poisson a = 0.25 | 29.46 | 28.55 | 28.85 | **30.12** | +1.27 |
| ×2, bicubic | poisson a = 1 | 26.85 | 24.38 | 24.77 | **28.01** | +3.24 |
| ×2, bicubic | poisson a = 4, σ_r = 3 | 22.55 | 19.11 | 19.35 | **25.55** | +6.20 |
| ×3, ideal | poisson a = 0.25 | 27.52 | 27.62 | **27.98** | 27.97 | -0.01 |
| ×3, ideal | poisson a = 1 | 25.61 | 25.15 | 26.44 | **26.48** | +0.04 |
| ×3, ideal | poisson a = 4, σ_r = 3 | 21.95 | 20.97 | 24.03 | **24.35** | +0.32 |
| ×3, bicubic | poisson a = 0.25 | 27.33 | 26.92 | 26.87 | **27.63** | +0.77 |
| ×3, bicubic | poisson a = 1 | 25.48 | 23.76 | 23.50 | **25.96** | +2.46 |
| ×3, bicubic | poisson a = 4, σ_r = 3 | 21.89 | 19.06 | 18.40 | **23.94** | +5.54 |
<!-- END:noise_bank -->

With the models for the ideal degradation the old noise removal worked and the new one gains up to 0.53 dB where the noise is strong. With the models for bicubic LR images the old one
gained 0.2 to 0.4 dB at ×2 and lost at ×3, where it made a noisy image worse; the new one gains 0.8 to 6.2 dB over it and beats bicubic interpolation in every row.

Gaussian post-filter of standard deviation σ (HR pixels) on the output, without denoising, mean
PSNR (dB) on Set5 + Set14:

<!-- BEGIN:post_filter -->
| Input | σ = 0 | σ = 0.25 | σ = 0.5 | σ = 0.75 | σ = 1 | σ = 1.5 |
|---|---|---|---|---|---|---|
| clean | 32.509 | 32.509 | 32.315 | 31.273 | 30.026 | 27.822 |
| poisson a=1 | 26.343 | 26.346 | 27.133 | 27.790 | 27.888 | 27.070 |
<!-- END:post_filter -->

![Noise and post-filter](figures/fig16_noise_and_post_filter.png)

On clean inputs the post-filter only removes detail: σ = 0.25 leaves the PSNR unchanged
(+0.0003 dB) and every larger σ lowers it (−0.19 dB at σ = 0.5, −4.69 dB at σ = 1.5), as the
article warns: with too large a σ "we have erased the fruit of our entire process". On noisy
inputs (a = 1) σ = 1 is best (+1.55 dB). The post-filter is therefore off by default.

## 5.10 Run time

Seconds per image, mean over both degradations, one CPU thread (Python):

<!-- BEGIN:runtime -->
| Scale | Image bank | bicubic | ideal (DCT) | HDP-CPP LL path | HDP-CPP |
|---|---|---|---|---|---|
| ×2 | Set5 | 0.002 | 0.001 | 0.001 | 0.174 |
| ×2 | Set14 | 0.004 | 0.003 | 0.002 | 0.332 |
| ×2 | B100 | 0.002 | 0.002 | 0.001 | 0.228 |
| ×2 | U100 | 0.022 | 0.012 | 0.007 | 1.242 |
| ×3 | Set5 | 0.001 | 0.001 | 0.001 | 0.097 |
| ×3 | Set14 | 0.003 | 0.003 | 0.001 | 0.211 |
| ×3 | B100 | 0.001 | 0.002 | 0.001 | 0.138 |
| ×3 | U100 | 0.014 | 0.015 | 0.004 | 0.766 |
<!-- END:runtime -->

![Run time](figures/fig17_runtime.png)

The LL path is one sparse matrix product per image axis (1–7 ms per image); the rest of the time
of the full method is the detail path — two-level decomposition, prediction by the Gaussian
operators, self-validation on relation 2 → 1 and the synthesis of the level-0 sub-bands. The time
grows in proportion to the number of pixels (slope 1.05 at ×2 and 1.06 at ×3 on log–log axes):
about 1.5 µs per HR pixel at ×2 and 0.9 µs at ×3; the largest Urban100 image (1.23 megapixels)
takes 2.1 s at ×2 and 1.3 s at ×3.

Training (one CPU core): 2.6 min for the filter (224,000 HDP-CPP sweeps and 28 Levenberg–Marquardt
fits) and 1.8 min for the inter-scale HDP at ×2; 2.9 min and 2.0 min at ×3
(`models/training_report.json`).
