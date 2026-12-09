# 3. Algorithm walkthrough

The method step by step, on the bundled ×2 model trained for the article's degradation (ideal
low-pass at π/2 and decimation) and on the redistributable test images. Every number below is
produced by the code (`models/`, `python/scripts/make_figures.py`); the same steps run in MATLAB in
`matlab/demos/demo_walkthrough.m`.

## Step 1 — The problem: three missing sub-bands

The LR image is the LL sub-band of the HR image, divided by 2 (orthonormal normalisation:
$`LL_0 = 2X`$). Up-scaling with the LL sub-band alone — wavelet zero padding — restores the band the
LR image contains; what remains, $`Y - \mathrm{WZP}(X)`$, is carried by LH-0, HL-0 and HH-0 and lies
on the edges (right panel).

![Problem definition](figures/fig01_problem_definition.png)

## Step 2 — Beginning stage: Daub-8 and the two-state seed

The start is the symmetrised Daub-8: its frequency-domain coefficients on the 16-point grid are the
Daub-8 magnitude (panel a, stems). The two laws $`N_\mathrm{BLUE}(9, 8)`$ and $`N_\mathrm{RED}(9, 21)`$ over the
grid position split the coefficients by Bayes' rule (Eq. 2): positions 6–12 — the central, large
coefficients — are blue, the marginal ones red (panel b; the crossover is 3.53 positions from DC for
the text's values and 3.59 for Fig. 2's). For ×3 the Daub-8 transition is moved to π/3 (panel c);
hollow markers are the fixed bins (DC and the alias zero at 2π/3).

![Start and seed](figures/fig02_start_and_two_state_seed.png)

## Step 3 — The image bank and the highest-PSNR coefficients of each pair

The image bank holds 28 T91 images (`t1, t4, t8, …, tt24, tt27`), each degraded to its LR partner.
For every pair, Levenberg–Marquardt finds the seven free coefficients that maximise the PSNR of the
inverse DWT with the LR image as LL sub-band. Across the 28 pairs these coefficients scatter by
0.004 (bin 1) to 0.027 (bin 4, the band edge π/2) — grey dots in panel a of the next figure, sized by
their Laplace precision. Their mean is $`a = (1, 1.004, 0.982, 1.060, 0.474, -0.032, 0.006, 0.001)`$:
flat to 3π/8, a slight overshoot at 3π/8 and a steep cut at the band edge — the 16-tap approximation
of the ideal half-band filter that the ideal degradation calls for.

## Step 4 — HDP-CPP: tying the coefficients with Poisson steps

The blocked Gibbs sampler segments the frequency axis into runs of tied coefficients (Fig. 4a: the
black bars are the segment boundaries, their height the posterior probability of a boundary). After
the first pair the posterior has three segments — pass band, transition, stop band — and the
coefficients $`(1, 1.003, 1.003, 1.005, 0.479, -0.002, -0.001, -0.001)`$; as pairs accumulate, the
evidence splits the pass band and the transition, and after the 28th pair six segments remain
(panel c: the posterior coefficient of every bin after every pair). Bins 6 and 7 stay tied (boundary
probability 0.002): the stop band is one cluster with value 0.0007, whose CPP rate $`\lambda = 7.7`$ is
the largest of the occupied clusters — a long segment. The final posterior,

| bin | 0 (DC) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| $`a_k`$ (ideal ×2) | 1 | 1.0023 | 0.9837 | 1.0590 | 0.4730 | −0.0341 | 0.0007 | 0.0007 |
| posterior s.d. | — | 0.0006 | 0.0016 | 0.0027 | 0.0052 | 0.0039 | 0.0008 | 0.0008 |
| $`a_k`$ (bicubic ×2) | 1 | 1.0060 | 1.0590 | 1.3176 | 0.9104 | 0.1279 | −0.0121 | 0.0055 |

is mapped to a symmetric 16-tap filter (the symmetrising step). For the bicubic degradation
(panel b) the coefficients rise to 1.32 at 3π/8: the learned synthesis filter undoes the attenuation
of the bicubic down-sampler, and every bin is its own cluster.

![Filter learning](figures/fig04_filter_learning.png)

The amplitude responses (below, panel a) show the result: the ideal-degradation filter is flat to
1.075 at 0.35π and falls through 0.47 at π/2; the bicubic-degradation filter peaks at 1.32 near
0.39π. Panel c shows the 16 taps.

![Learned filters](figures/fig05_learned_filters.png)

The sampler's diagnostics: the number of segments grows from 3 to 6 within the first pairs and then
stays; $`\alpha`$ and $`\gamma`$ settle; the co-assignment matrix shows the stop-band block; the CPP rates
differ by cluster.

![Sampler diagnostics](figures/fig06_sampler_diagnostics.png)

## Step 5 — Two-level decomposition and the level-0 sub-bands

The learned bank decomposes the LR image two levels (left). The inter-scale HDP mixture predicts the
level-0 sub-bands from the 5 × 5 neighbourhood of every LR pixel (bottom row); the top row shows the
true level-0 coefficients of the HR image (least-squares coefficients of $`Y - \mathrm{WZP}(X)`$). The
prediction recovers the strong, coherent edges — the collar, the lips, the hair — with their sign,
and leaves texture alone.

![Decomposition and level-0 sub-bands](figures/fig07_decomposition_and_level0.png)

The atoms of the mixture are local patterns of the coarse image (left: the mean 5 × 5 pattern of each
atom): edges and lines at every orientation and phase, corners, flat regions. Both scale relations
use all atoms, with different weights (top right), and each atom carries one Gaussian operator per
sub-band (bottom right).

![Inter-scale atoms](figures/fig08_interscale_atoms.png)

## Step 6 — Self-validation across scales

Before the level-0 prediction is used, the same operators predict the level-1 sub-bands of the LR
image from its LL-1 sub-band, where the answer is known. The per-band factor ρ that best scales this
prediction one octave down scales the level-0 prediction. For the silhouette `horse`, the coins and
the Siemens star ρ = 1 in every band; for `astronaut` ρ = (0.86, 0.89, 0.64) for (HL, LH, HH); for the
handwriting of `text` ρ = (0.11, 1.00, 0.10); for the fur of `chelsea` ρ = (0.16, 0.32, 0.50).
[Sect. 5.5](05_experiments_and_ablation.md#55-self-validation-across-scales) measures how well ρ of
relation 2 → 1 predicts the best ρ of relation 1 → 0.

## Step 7 — Inverse 2D-DWT: the HR image

$`\hat Y = A_h^{\mathsf T}(2X)A_h + \sum_b S_b(\rho_b \widehat W_b)`$. On the test images (PSNR of the whole
image, 2-pixel border excluded):

| image | bicubic | Lanczos-3 | ideal (DCT) | Daub-8 start | HDP-CPP, LL path | HDP-CPP |
|---|---|---|---|---|---|---|
| `horse` | 24.44 | 24.79 | 24.99 | 24.94 | 24.94 | **26.51** |
| `coins` | 27.57 | 27.94 | 28.36 | 27.78 | 28.14 | **28.79** |
| `siemens` | 20.85 | 21.44 | 22.08 | 21.32 | 21.68 | **23.04** |
| `astronaut` | 30.77 | 31.28 | **31.83** | 31.10 | 31.55 | 31.76 |
| `camera` | 30.12 | 30.46 | **30.83** | 30.31 | 30.65 | 30.75 |
| `chelsea` | 34.09 | 34.46 | **34.96** | 34.27 | 34.69 | 34.67 |
| `text` | 33.44 | 34.28 | **35.10** | 33.91 | 34.71 | 34.66 |

Two mechanisms show. The learned filter (LL path) gains 0.5–1.3 dB over bicubic interpolation and
up to 0.8 dB over the Daub-8 start, but stays below the ideal (DCT) interpolation, which inverts the
ideal degradation exactly on its pass band and has an infinite support; a 16-tap filter can only
approach it. The detail path — nonlinear in the LR image, since the local pattern selects its
operators — adds what the linear filters do not: on the images made of sharp edges (`horse`,
`coins`, `siemens`) it adds 0.6–1.6 dB and passes the ideal interpolation by 0.4–1.5 dB. On the
other images of the test set it changes the PSNR by −0.10 to +0.21 dB, with one exception: on
`brick`, a periodic fine texture, self-validation keeps 41 % of the prediction on average over the
three bands and the detail path loses 0.61 dB (with bicubic degradation it gains 0.29 dB on the
same image). All 16 test images are in
[Sect. 5.4](05_experiments_and_ablation.md#54-the-redistributable-test-images).

![Zoom: horse](figures/fig10_zoom_horse.png)
![Zoom: Siemens star](figures/fig10_zoom_siemens.png)
![Zoom: coins](figures/fig10_zoom_coins.png)
![Zoom: astronaut](figures/fig10_zoom_astronaut.png)
![Zoom: text](figures/fig10_zoom_text.png)
![Zoom: chelsea, bicubic degradation](figures/fig10_zoom_chelsea_bicubic.png)
![Zoom: rocket, x3](figures/fig10_zoom_rocket_x3.png)

## Step 8 — The frequency domain

"Since the SR operation is done in frequency band, for the reader's further study, absolute values
and phase responses … are depicted" (Sect. 3). The magnitude and phase spectra of the output, the
original and bicubic interpolation (columns 1–3), the radial power spectrum (top right) and the
radial spectrum of the error (bottom right): below 0.25 cycles/pixel — the band the LR image
contains — the method's error is far below bicubic's; above it, the error is the energy of the
missing octave, which the detail path reduces on edges.

![Spectra](figures/fig11_spectra.png)
