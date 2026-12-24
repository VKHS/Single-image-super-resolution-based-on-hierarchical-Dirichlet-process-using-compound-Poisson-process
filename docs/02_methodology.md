# 2. Methodology

This chapter states the mathematics of every stage exactly as it is implemented. Equation,
figure and section numbers in parentheses — (Eq. 6), (Fig. 8), (Sect. 2) — refer to the
article; the code of each block is named at the end of its section (Python module and MATLAB
function).

**Notation.** Up-scaling factor $`s \in \{2, 3\}`$. LR image $`X \in \mathbb{R}^{n_r \times n_c}`$,
HR image $`Y \in \mathbb{R}^{s n_r \times s n_c}`$. Scaling (low-pass) filter $`h`$, analysis bank
$`f_0 = h, f_1, \dots, f_{s-1}`$. Image bank of $`J`$ LR–HR pairs $`(X_j, Y_j)`$. All images are
8-bit luma (BT.601) on the 0–255 scale.

The method has two phases, "aligned with the HDP-CPP name" (Sect. 2):

1. **intra-scale (CPP):** the frequency-domain coefficients of the wavelet filter bank, read along
   the frequency axis, are tied to clusters whose spacing is a compound Poisson process; the
   cluster structure and values are learned from the image bank by blocked Gibbs sampling;
2. **inter-scale (HDP):** a hierarchical Dirichlet process mixture of Gaussian operators, shared by
   the two scale relations of a two-level decomposition, predicts the level-0 detail sub-bands.

![Complete workflow](diagrams/pipeline_overview.png)

---

## 2.1 The image formation model

"LR images are derived using ideal LPF at π/2 then down-sampled by factor of two" (Sect. 2).
For a factor $`s`$ the ideal low-pass filter at $`\pi/s`$ followed by decimation is computed
exactly in the DCT-II domain. With the half-sample symmetric extension of the image (the extension
of the DCT-II) the LR pixel $`k`$ sits at the centre $`s k + (s-1)/2`$ of the block of HR pixels it
covers, and the DCT-II basis vectors of length $`n`$ evaluated at those centres are the basis
vectors of length $`n/s`$ scaled by $`1/\sqrt{s}`$:

```math
X = \tfrac{1}{s}\, \mathrm{IDCT}_{n_r \times n_c}\!\Big( \mathrm{DCT}_{s n_r \times s n_c}(Y)\big[1{:}n_r,\ 1{:}n_c\big] \Big)
\qquad\text{(orthonormal transforms)}.
```

The inverse on the retained band — zero padding of the DCT spectrum, multiplied by $`s`$ — is the
*ideal (DCT) interpolation* $`\mathcal{I}_s(X)`$; it reproduces the pass band exactly and, under a
stationary image model (stop band uncorrelated with the pass band), it is the minimum-mean-square
linear reconstruction for this degradation — the reference every linear method is measured
against. The standard benchmark degradation, MATLAB `imresize(Y, 1/s, 'bicubic')` with
antialiasing, is implemented as well (resampling matrices identical to MATLAB's). LR images are
rounded to 8 bits.

*Code:* `degradation.ideal_degrade`, `ideal_upsample`, `bicubic_degrade`, `resize.imresize` ·
MATLAB `hc_ideal_degrade`, `hc_ideal_upsample`, `hc_imresize`, `hc_degrade`.

## 2.2 The symmetric s-band filter bank and its frequency-domain coefficients

LR pixel $`k`$ covers the HR pixels $`sk, \dots, sk+s-1`$; the scaling filter is symmetric about
their centre $`sk + (s-1)/2`$:

| | even $`s`$ (×2) | odd $`s`$ (×3) |
|---|---|---|
| length | $`L = 2M`$ (type II) | $`L = 2M - 1`$ (type I) |
| tap offsets $`o_m`$ | $`\pm(m + \tfrac12)`$ | $`0, \pm 1, \dots, \pm(M-1)`$ |
| default | $`M = 8`$, 16 taps (the Daub-8 support) | $`M = 12`$, 23 taps |

The filter is described by its *half filter* $`\mathbf c = (c_0, \dots, c_{M-1})`$ (centre outwards) or,
equivalently, by $`M`$ samples of its real amplitude response — the **frequency-domain wavelet
coefficients** of the article:

```math
A(\omega) = \sum_{m=0}^{M-1} w_m\, c_m \cos(\omega\, o_m),\qquad
A_k = A\!\left(\tfrac{\pi k}{M}\right),\quad k = 0,\dots,M-1,\qquad
\mathbf A = D\,\mathbf c ,
```

with $`w_m = 2`$ ($`w_0 = 1`$ for odd $`s`$). $`D`$ is a scaled DCT and invertible (condition
number 1.41 for ×2, 6.9 for ×3): a filter is designed by choosing its amplitude samples. For ×2
the eight samples, their mirror images and the zero at $`-\pi`$ form the 16-point grid of Fig. 3c,
$`\omega_q = 2\pi(q-1-M)/(2M)`$, DC at position $`q = 9`$.

**Fixed samples.** $`A_0 = \sqrt s`$ (the normalised $`s`$-band scaling filter, $`\sum h = \sqrt s`$),
so the LR image is a valid LL sub-band, $`LL_0 = sX`$; and $`A(2\pi j/s) = 0`$ for
$`j = 1, \dots, \lfloor s/2\rfloor`$, the alias frequencies of the $`s`$-fold up-sampler. Together they
make every polyphase component of $`h`$ sum to $`1/\sqrt s`$, so a flat LR image is reproduced
exactly. For ×2 the zero at $`\pi`$ is automatic (type II); for ×3 the bin $`k = 8`$
($`\omega = 2\pi/3`$) is held at zero. The remaining bins are the learned coefficients: 7 for ×2
(bins 1–7), 10 for ×3 (bins 1–7, 9–11). Learned quantities are normalised,
$`a_k = A_k/\sqrt s`$, so the pass band sits at 1.

**The bank.** For ×2 the high-pass filter is the quadrature mirror of the article,
$`g[n] = (-1)^n h[L-1-n]`$ (antisymmetric). For general $`s`$ the bank is obtained by modulating
$`h`$ about its centre $`n_c`$,

```math
g_m^{\cos}[n] = \sqrt2\, h[n] \cos\!\frac{2\pi m (n - n_c)}{s},\quad
g_m^{\sin}[n] = \sqrt2\, h[n] \sin\!\frac{2\pi m (n - n_c)}{s},\quad m = 1..\lfloor\tfrac{s-1}{2}\rfloor ,
```

plus the Nyquist channel $`h[n]\sin(\pi(n-n_c))`$ for even $`s`$, which is exactly the quadrature
mirror for $`s = 2`$. The squared responses add up to
$`\sum_j |A(\omega - 2\pi j/s)|^2`$, which is $`s`$ to within 0.2 % for the Daub-8 starts of both
scales. For ×3 the bank is power complementary but does not cancel aliasing (analysis followed by
synthesis has a 38 % error on white noise); Sect. 2.8 handles this with least-squares sub-band
targets.

*Code:* `filters.FilterSpec`, `modulated_bank`, `qmf`, `paper_grid_amplitude` · MATLAB
`hc_filter_spec`, `hc_half_to_full`, `hc_modulated_bank`.

## 2.3 The Daub-8 start and the two-state seed

"Taking 8-tap Daubechies as predefined filter-banks"; "the algorithm initiates with normalized
Daubechies-8 wavelet coefficients in the frequency domain" (Fig. 2, Sect. 2). The magnitude of the
Daubechies scaling filter with $`N`$ vanishing moments has the closed form

```math
|H_N(\omega)|^2 = 2\cos^{2N}\!\tfrac{\omega}{2}\sum_{k=0}^{N-1}\binom{N-1+k}{k}\sin^{2k}\!\tfrac{\omega}{2},\qquad N = 8 .
```

The ×2 start imposes it on the symmetric filter, $`A_k = |H_8(\pi k/8)|`$: the symmetrised
counterpart of Daub-8, with the Daub-8 magnitude at the eight grid frequencies and linear phase.
For ×3 the Daub-8 transition is moved from $`\pi/2`$ to $`\pi/3`$ by the frequency warp
$`\omega \mapsto \omega s/2`$: $`A(\omega) = \sqrt{s/2}\,|H_8(\omega s/2)|`$ for $`\omega s/2 \le \pi`$ and 0
beyond, which keeps the DC gain $`\sqrt s`$, the alias zero at $`2\pi/3`$ and the Daub-8 roll-off.

| bin $`k`$ | 0 (DC) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| ×2: $`\omega`$ | 0 | π/8 | 2π/8 | 3π/8 | 4π/8 | 5π/8 | 6π/8 | 7π/8 |
| $`a_k`$ of the start | 1 | 1.0000 | 0.9997 | 0.9703 | 0.7071 | 0.2419 | 0.0227 | 0.0001 |
| grid position $`q`$ | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| seed state | blue | blue | blue | blue | red | red | red | red |

**Two-state seed (Eq. 2).** The article attaches each coefficient to one of two hidden states:
*red* — the majority of marginal, small coefficients — and *blue* — the minority of central, large
ones (Fig. 3a–b), with

```math
f(w) = P(S_\mathrm{red})\, f(w \mid S_\mathrm{red}) + P(S_\mathrm{blue})\, f(w \mid S_\mathrm{blue}),
\qquad P(S_\mathrm{red}) + P(S_\mathrm{blue}) = 1 .
```

"$`G_0`$: the initially assigned value of $`G`$ set for Daub-8 is $`N_\mathrm{RED}(9, 21)`$ and
$`N_\mathrm{BLUE}(9, 8)`$" (Sect. 2); Fig. 2 gives $`(\mu{:}\,9, \sigma{:}\,10)`$ and
$`(\mu{:}\,9, \sigma{:}\,17)`$. Both pairs are centred on the DC position $`q = 9`$ of the 16-point
grid, so they are laws over the grid position. Read as (mean, variance), Bayes' rule with equal
priors assigns position $`q`$ to blue when

```math
\mathcal N(q; 9, 8) > \mathcal N(q; 9, 21)
\iff |q - 9| < \sqrt{\frac{\ln(21/8)}{1/8 - 1/21}} = 3.53 ,
```

and the Fig. 2 values give the crossover 3.59: both put positions 6–12 (bins 0–3) in the blue state
and the rest in the red state. Read as standard deviations they would make every position blue, so
the variance reading is the one the article's split implies. For ×3 bin $`k`$ is mapped to the
Daub-8 position $`q = 9 + k\,(s/2)(8/M)`$, which is again $`9 + k`$. The seed gives the initial
cluster assignment and the initial cluster values (posterior means of the start coefficients in
each group); everything is then re-learned.

*Code:* `filters.daubechies_magnitude`, `daub8_start`, `seed_positions`, `two_state_seed` · MATLAB
`hc_daub8_start`, `hc_two_state_seed`.

![Daub-8 start and two-state seed](figures/fig02_start_and_two_state_seed.png)

## 2.4 The 2D-DWT as sparse operators

One analysis stage of a length-$`n`$ signal with filter $`f`$ of length $`L`$ and stride $`s`$ is

```math
y[k] = \sum_{t=0}^{L-1} f[t]\ \tilde x\big[s k + t - \tfrac{L - s}{2}\big],\qquad k = 0, \dots, \tfrac{n}{s} - 1,
```

so the window of output $`k`$ is centred at $`sk + (s-1)/2`$ (pixel-centre alignment); $`\tilde x`$
is the half-sample symmetric extension. Collected in a sparse $`\tfrac{n}{s} \times n`$ matrix
$`A_f`$, band $`(i, j)`$ of an image and the synthesis are

```math
B_{ij} = A_{f_i}\, X\, A_{f_j}^{\mathsf T},\qquad
X = \sum_{i,j} A_{f_i}^{\mathsf T} B_{ij}\, A_{f_j}.
```

Left multiplication filters the columns (vertical direction), right multiplication the rows.
For ×2: $`LL = B_{00}`$, $`LH = B_{10}`$ (high-pass column-wise, low-pass row-wise: horizontal
edges), $`HL = B_{01}`$, $`HH = B_{11}`$. With Haar, or an orthonormal filter in periodic mode,
the pair is a perfect-reconstruction transform (tested). **Wavelet zero padding** — the LL path
alone, with the LR image as the level-0 LL sub-band — is

```math
\mathrm{WZP}_s(X; h) = A_h^{\mathsf T}\,(sX)\,A_h .
```

The two-level decomposition of the LR image (Fig. 2, training step 2) applies the stage to the LL
band twice.

*Code:* `dwt.analysis_matrix`, `dwt2`, `idwt2`, `wzp`, `wavedec2`, `waverec2` · MATLAB
`hc_analysis_matrix`, `hc_dwt2`, `hc_idwt2`, `hc_wzp`.

## 2.5 The highest-PSNR coefficients of one LR–HR pair

"Calculating PSNR of the rebuilt HR, and original HR images. In order to achieve highest PSNR, train
the model accordingly" (Fig. 2, steps 6–8). For pair $`j`$ the reconstruction
$`\hat Y_j(\mathbf c) = A_{h(\mathbf c)}^{\mathsf T}(sX_j)A_{h(\mathbf c)}`$ is bilinear in
$`\mathbf c`$, so its Jacobian is exact,

```math
\frac{\partial \hat Y_j}{\partial c_m} = B_m^{\mathsf T}(sX_j)A + A^{\mathsf T}(sX_j)B_m,\qquad B_m = A_{h(\mathbf e_m)} .
```

Maximising the PSNR is minimising $`\lVert Y_j - \hat Y_j\rVert_F^2`$ over the free normalised
coefficients (DC and alias zeros held). Levenberg–Marquardt with Marquardt scaling
$`\mathrm{diag}(J^{\mathsf T}J)`$ ($`\lambda_0 = 10^{-3}`$, ×4 after a rejected step, ÷3 after an
accepted one, 8 iterations) starts from the current posterior filter and ends with a few plain Gauss–Newton
steps, which fix the last digits ([Sect. 4.4](04_implementation_details.md#44-numerics)). The Gauss–Newton (Laplace)
approximation gives the reliability of every coefficient,

```math
\Sigma_j = \hat\sigma_j^2 \big(J^{\mathsf T}J\big)^{-1},\qquad \hat\sigma_j^2 = \frac{\mathrm{SSE}_j}{N_\mathrm{pix} - T},\qquad
v_{jt} = [\Sigma_j]_{tt},
```

and the observation of pair $`j`$ at node $`t`$ enters the HDP-CPP with the relative precision
$`w_{jt} = \mathrm{median}(v)/v_{jt}`$: an image with little energy near a frequency says
little about the coefficient there. With these weights the average of the pairs is, to first order, the
filter with the highest mean PSNR over the bank (Theorem 15 d,
[Sect. 11.15](11_mathematics.md#1115-sufficient-statistics-and-the-learning-curve)).

*Code:* `filter_learning.wzp_and_jacobian`, `lm_fit`, `polish` · MATLAB `hc_wzp_jacobian`, `hc_lm_fit`, `hc_polish`.

## 2.6 The HDP-CPP: clusters placed by a compound Poisson process

**The compound Poisson process.** "This method ties the DWT coefficients with the clustering
mixture model using $`\mathrm{CPP}: Y(n) = \sum_{i=1}^{N(n)} D_i`$ where $`N(n)`$ is counting Poisson
point process, and $`D`$ is a sequence of independent, identically distributed (mean of clusters)
… $`D`$ has Gaussian distribution" (Sect. 2). The axis $`n`$ is the distance along the coefficients
("events that unfold across a span of time (reflected in the distance of coefficients)"); "the
Poisson steps of CPP's $`\lambda_k`$ represent the distances between HMM states" (Fig. 6).

The implementation reads this literally. Along the free frequency bins $`t = 1, \dots, T`$, the
coefficient profile is piecewise constant: a sequence of **segments** (runs of tied coefficients),
segment $`i`$ having a state $`z^{(i)}`$ and a length $`d_i`$. The value of the profile is the
compound Poisson path

```math
\mu_{z_t} = \mu_{z^{(1)}} + \sum_{i=1}^{N(t)} D_i,\qquad D_i = \mu_{z^{(i+1)}} - \mu_{z^{(i)}},
```

where $`N(t)`$ counts the segment boundaries up to bin $`t`$ — a renewal process whose steps are
$`d_i = 1 + \mathrm{Poisson}(\lambda_{z^{(i)}})`$ — and the jumps $`D_i`$ are differences of
Gaussian cluster values.

**The hierarchical Dirichlet process (Eq. 6).** The states are the atoms of an HDP; each state's
distribution over the *next* segment's state is a DP draw that shares the atoms of $`G_0`$ —
$`G_\mathrm{Red}`$, $`G_\mathrm{Blue}`$ and any state the data open:

```math
G_0 \sim \mathrm{DP}(\gamma, H),\qquad G_k \mid G_0 \sim \mathrm{DP}(\alpha, G_0),\qquad
\theta_{\mathrm{next}} \mid G_k \sim G_k .
```

In the weak-limit truncation with $`K = 12`$ atoms (the stick breaking of Eqs. 4–5 truncated):

```math
\beta \sim \mathrm{Dir}(\gamma/K, \dots, \gamma/K),\quad
\bar\pi_k \sim \mathrm{Dir}(\alpha\beta),\quad
\pi_{kk'} = \frac{\bar\pi_{kk'}}{1 - \bar\pi_{kk}}\ (k' \neq k),\quad \pi_{kk} = 0,
```

```math
z^{(1)} \sim \pi_0 = \mathrm{Dir}(\alpha\beta),\quad
z^{(i+1)} \mid z^{(i)} = k \sim \pi_k,\quad
d_i \mid z^{(i)} = k \sim 1 + \mathrm{Poisson}(\lambda_k),\quad
\lambda_k \sim \mathrm{Ga}(1, 0.5),
```

```math
y_{jt} \mid z_t = k \sim \mathcal N\!\big(\mu_k,\ \sigma_k^2 / w_{jt}\big),\qquad
(\mu_k, \sigma_k^2) \sim H = \mathrm{NIG}(m_0 = 0.5,\ \kappa_0 = 10^{-3},\ a_0 = 2,\ b_0 = 4\cdot10^{-4}),
```

with $`\alpha, \gamma \sim \mathrm{Ga}(1, 1)`$. All $`J`$ pairs observe the same filter, so one segmentation
is shared by all rows: bins in one segment share one coefficient value — the "tying" of the
wavelet coefficients to clusters (Sect. 2, after Crouse et al.). This is a hierarchical Dirichlet
process hidden semi-Markov model with Poisson durations (Johnson and Willsky, JMLR 2013). With
geometric durations, $`d \sim \mathrm{Geo}(1/(1+\lambda))`$, the model is an HDP-HMM whose
self-transition probability is $`\lambda/(1+\lambda)`$ — the intra-scale model of the earlier
article [3]; the test suite checks this equivalence numerically, and the ablation study compares
the two.

![HDP-CPP graphical model](diagrams/hdpcpp_graphical_model.png)

![Compound Poisson process](figures/fig03_compound_poisson_process.png)

*Code:* `hdpcpp.HDPCPP`, `HDPCPPConfig`, `segments_from_path` · MATLAB `hc_hdpcpp_state`,
`hc_hdpcpp_config`.

## 2.7 Blocked Gibbs sampling (Eqs. 7–13, Fig. 2 steps 8–9)

"Data points rely upon the clustering of their neighboring clusters, and the probability
distribution parameters" (Eqs. 8–9). One sweep updates, in order:

**1 — segmentation (the block).** All states and lengths are drawn jointly from their conditional
given the parameters. With the node log-likelihoods
$`\ell_t(k) = \sum_j \log\mathcal N(y_{jt}; \mu_k, \sigma_k^2/w_{jt})`$ and their cumulative sums
$`L_t(k)`$, the backward messages of the explicit-duration model are

```math
B^{*}_t(k) = \log\sum_{d=1}^{T-t+1}\exp\Big(\log p_k(d)\ [\text{or } \log P(D_k \ge d) \text{ if } t + d - 1 = T]
+ L_{t+d-1}(k) - L_{t-1}(k) + B_{t+d}(k)\Big),
```

```math
B_t(k) = \log\sum_{k'}\pi_{kk'}\exp B^{*}_t(k'),\qquad B_{T+1}(k) = 0 ,
```

$`B^{*}_t(k)`$ being the log-likelihood of the bins $`t..T`$ given that a segment in state $`k`$ starts at
$`t`$. The last segment is right-censored (its survival function replaces the length pmf).
Forward sampling draws the first state $`\propto \pi_{0k}\,e^{B^*_1(k)}`$, its length
$`\propto p_k(d)\,e^{L_{d}(k) - L_0(k) + B_{1+d}(k)}`$, the next state $`\propto \pi_{kk'}e^{B^*_{1+d}(k')}`$,
and so on. The tests compare the messages with the brute-force sum over all $`K^T`$ paths.

**2 — mixture parameters $`(\mu, \sigma)`$.** $`\sigma_k^2 \sim \mathrm{IG}(a_n, b_n)`$,
$`\mu_k \sim \mathcal N(m_n, \sigma_k^2/\kappa_n)`$ with the precision-weighted statistics of the bins in
state $`k`$: $`\kappa_n = \kappa_0 + \sum w`$, $`m_n = (\kappa_0 m_0 + \sum w y)/\kappa_n`$,
$`a_n = a_0 + n/2`$, $`b_n = b_0 + \tfrac12(\kappa_0 m_0^2 + \sum w y^2 - \kappa_n m_n^2)`$. Empty states
are drawn from $`H`$.

**3 — CPP rates $`\lambda`$.** Gamma–Poisson conjugacy:
$`\lambda_k \sim \mathrm{Ga}\big(1 + \sum_i (d_i - 1),\ 0.5 + n_k\big)`$ over the segments in state $`k`$;
the censored last segment is completed by a draw of its total length given that it is at least the
observed one.

**4 — auxiliary tables.** The semi-Markov rows exclude self-transitions, which breaks the conjugacy of the
HDP. Johnson and Willsky restore it with the number of self-transitions each departure "skipped". The sweep
uses an augmentation that never needs that number: with $`n_{kk'}`$ the transition counts of the path and
$`n_{k\cdot}`$ the departures from state $`k`$,

```math
w_k \sim \mathrm{Beta}\big(\alpha(1 - \beta_k),\, n_{k\cdot}\big),\qquad
m_{kk} \sim \mathrm{Poisson}(-\alpha\beta_k\log w_k),\qquad
m_{kk'} \sim \mathrm{CRT}(n_{kk'}, \alpha\beta_{k'})\quad (k' \ne k),
```

$`\mathrm{CRT}(n, c)`$ being the number of tables that $`n`$ customers open in a Chinese restaurant of
concentration $`c`$ (first 2000 customers exact, the rest by their Poisson limit).

**5 — concentrations and group measures $`G`$.** Let $`m_{\cdot k'} = \sum_k m_{kk'} + 1\{z^{(1)} = k'\}`$ (the first segment opens
a table too), $`m'_k \sim \mathrm{CRT}(m_{\cdot k}, \gamma/K)`$ and $`w_0 \sim \mathrm{Beta}(\gamma, m_{\cdot\cdot})`$. Then

```math
\gamma \sim \mathrm{Ga}\Big(1 + \sum_k m'_k,\ 1 - \log w_0\Big),\quad
\beta \sim \mathrm{Dir}(\gamma/K + m_{\cdot k}),\quad
\alpha \sim \mathrm{Ga}\Big(1 + \sum_{kk'} m_{kk'},\ 1 - \sum_k\log w_k\Big),
```

and only then the transition laws, $`\pi_0 \sim \mathrm{Dir}(\alpha\beta + e_{z^{(1)}})`$ and
$`\pi_k \sim \mathrm{Dir}\big((\alpha\beta_{k'} + n_{kk'})_{k' \ne k}\big)`$. The order matters: the next path is drawn given
a $`\pi`$ that belongs to the current $`(\alpha, \beta)`$. [Theorem 11](11_mathematics.md#1111-an-exact-sweep) proves that this sweep
leaves the posterior invariant, and [experiment E3](12_synthetic_data.md#126-e3--the-sampler-against-exact-answers) checks it
against exactly computed posteriors.

*Release 1.0* of this repository drew $`\beta, \pi`$ before $`\alpha, \gamma`$ (the auxiliary-variable method of Teh et al., 2006) and
the skipped self-transitions as a negative binomial number. Its concentrations are biased; its filters are the same, because
28 image pairs determine them (E3). The four bundled models were trained with it; `HDPCPPConfig(exact_hyper=False)` or
`ModelConfig.release1()` reproduces them.

**Chinese-restaurant seating (Eqs. 10–13).** The coefficients of the first pair are seated one at a
time against the two-state seed with the collapsed conditionals

```math
P(z_i = k \mid z_{-i}) \propto
\begin{cases}
\dfrac{n_k}{n+\alpha}\displaystyle\int P(x_i \mid \theta)\,P(\theta \mid G, \mathbf x_k)\,d\theta = \dfrac{n_k}{n+\alpha}\,\mathcal N\big(x_i;\ m_k,\ \sigma_k^2(1 + 1/\kappa_k)\big), & \text{existing cluster},\\[2ex]
\dfrac{\alpha}{n+\alpha}\displaystyle\int P(x_i \mid \theta)\,P(\theta \mid G)\,d\theta = \dfrac{\alpha}{n+\alpha}\,\mathcal N\big(x_i;\ m_0,\ v_0\big), & \text{added cluster},
\end{cases}
```

$`m_k = (\kappa_0 m_0 + n_k\bar x_k)/(\kappa_0 + n_k)`$ — Eqs. (12)–(13) of the article are the case
$`m_0 = 0`$, $`\kappa_0 = 1`$, unit variances. This seating is the initial segmentation; the blocked
sampler then corrects it.

![One blocked Gibbs sweep](diagrams/blocked_gibbs_sweep.png)

*Code:* `hdpcpp.HDPCPP.sweep`, `backward`, `sample_segments`, `sample_params`, `crp_seat`,
`hdp.crt`, `neg_log_beta`, `sample_gamma_weak_limit`; the same sweep in C: `native.run` · MATLAB
`hc_hdpcpp_sweep`, `hc_hdpcpp_backward`, `hc_sample_weights`, `hc_crt`, `hc_crp_seat`.

## 2.8 Sequential learning and the symmetrising step

"The model operates by bringing in one LR-HR set of every separate image gallery … In each complete
iteration, the final expected values obtained after training are sampled 8000 times using a blocked
Gibbs sampler … The algorithm considers the output as the initial distribution for the subsequent
LR-HR image set" (Sect. 2). For $`j = 1, \dots, J`$:

1. Levenberg–Marquardt fit of pair $`j`$ from the current filter → $`\mathbf a_j`$, $`\mathbf v_j`$;
2. $`j = 1`$: Chinese-restaurant seating against the two-state seed;
3. 8000 blocked Gibbs sweeps over the pairs seen so far, burn-in 4000;
4. the posterior mean of $`\mu_{z_t}`$ over the kept sweeps is the filter coefficient of bin $`t`$;
5. **symmetrising** ("each sampling operation comes with symmetrizing operation of the filters"):
   the coefficients, with DC and alias zeros enforced, are mapped back to a symmetric FIR filter,
   $`\hat{\mathbf c} = D^{-1}\sqrt s\,[1, \hat a_1, \dots]^{\mathsf T}`$, which starts pair $`j + 1`$.

The sampler state (clusters, rates, weights, concentrations) carries over from pair to pair.

![Sequential learning](diagrams/sequential_learning.png)

*Code:* `filter_learning.learn_filter`, `FilterLearningConfig` · MATLAB `hc_learn_filter`.

## 2.9 The inter-scale HDP: a mixture of Gaussian operators shared by two scale relations

"To acquire two sub-bands of level-0 that match the dimensions of the LR image, it becomes
imperative to trace the additional frequency details present in the two-level sub-band
decomposition of the input image. Consequently, a mixture model consisting of Gaussian operators,
capable of adjusting the count of clusters, was employed to capture the inter-scale dependencies"
(Sect. 2). "The primary foundation of the HDP involves a single prior distribution and two distinct
sets of data" (Sect. 2).

**Two scale relations.** A relation pairs a fine image $`F`$ with its coarse image
$`C = LL(F)/s`$ (the LL band of $`F`$ under the learned filter, on the grey-level scale). The LL path
reconstructs $`\mathrm{WZP}_s(C)`$; the residual is carried by the detail sub-bands of $`F`$:

| relation | group | fine image $`F`$ | coarse image $`C`$ | available |
|---|---|---|---|---|
| 1 → 0 | 0 | HR image $`Y`$ | LR image $`X`$ | image bank only — the task |
| 2 → 1 | 1 | LR image $`X`$ | $`LL_1(X)/s`$ | every LR image (two-level decomposition) |

**Targets.** The level-0 coefficients $`W_b`$ of relation $`F \leftarrow C`$ are the least-squares
detail coefficients of the residual,

```math
\{W_b\} = \arg\min \Big\lVert F - \mathrm{WZP}_s(C) - \sum_{b \neq LL} S_b(W_b) \Big\rVert^2 ,
```

found by conjugate gradients from the analysis coefficients (which are the answer for a tight frame;
the ×3 bank is not one, Sect. 2.2). $`S_b`$ is the synthesis of band $`b`$.

**Model.** For coarse pixel $`i`$ of group $`g`$: the mean-removed 5 × 5 patch $`\mathbf p_i`$ of
$`C`$, gating features $`\mathbf f_i = [\mathbf p_i/(\lVert\mathbf p_i\rVert + \epsilon),\ \log(\epsilon + \lVert\mathbf p_i\rVert)]`$
($`\epsilon = 4`$ grey levels, standardised) and regressors $`\mathbf x_i = [\mathbf p_i, 1]`$:

```math
\beta \sim \mathrm{Dir}(\gamma/K),\qquad \pi_g \sim \mathrm{Dir}(\alpha\beta),\qquad z_i \mid g \sim \pi_g ,
```

```math
\mathbf f_i \mid z_i = k \sim \mathcal N(\mathbf m_k, \mathrm{diag}\,\mathbf v_k),\qquad
W_{ib} \mid \mathbf x_i, z_i = k \sim \mathcal N\big(\mathbf x_i^{\mathsf T}\mathbf b_{kb},\ s^2_{kb}\big),\quad b = 1..s^2 - 1 .
```

The latent state $`z_i`$ belongs to the finer scale, the gating observation $`\mathbf f_i`$ to the
coarser one ("the latent states of the Markov chain correspond to the finer scale of the DWT, while
the observed states correspond to the coarser scale", Sect. 2). Each atom is a Gaussian operator per
sub-band; the two relations share the atoms through $`\beta`$ and keep their own weights $`\pi_g`$.
Priors: $`(\mathbf b_{kb}, s^2_{kb}) \sim \mathrm{NIG}(\mathbf 0, \lambda_0 I, c_0, d_0)`$ with
$`\lambda_0 = 1`$, $`c_0 = 2`$, $`d_0 = 0.02`$ (normalised units);
$`(m_{kd}, v_{kd}) \sim \mathrm{NG}(0, 0.01, 2, 0.5)`$; $`K = 32`$.

**Blocked Gibbs.** Initial assignment by k-means++ with all $`K`$ atoms; then per sweep:
(1) gating and operator parameters of every atom from their conjugate posteriors (one shared design
matrix $`X_k^{\mathsf T}X_k`$ per atom for all sub-bands); (2) all assignments jointly,
$`P(z_i = k) \propto \pi_{gk}\,\mathcal N(\mathbf f_i; \mathbf m_k, \mathbf v_k)\prod_b \mathcal N(W_{ib}; \mathbf x_i^{\mathsf T}\mathbf b_{kb}, s^2_{kb})`$;
(3) CRT tables, then $`\gamma`$ and $`\alpha`$ with the weights integrated out; (4) $`\beta`$ and $`\pi_g`$ given them. Training draws up to 200,000 coarse
pixels per relation from the image bank; 120 sweeps, burn-in 60, 4 posterior samples kept.

**Prediction** of the level-0 sub-bands of a new LR image is Bayesian model averaging over the kept
samples with the weights of group 0:

```math
\widehat W_{ib} = \frac1S\sum_{s=1}^{S}\sum_k P_s(k \mid \mathbf f_i)\ \mathbf x_i^{\mathsf T}\mathbf b^{(s)}_{kb},\qquad
P_s(k \mid \mathbf f_i) \propto \pi^{(s)}_{0k}\,\mathcal N(\mathbf f_i; \mathbf m^{(s)}_k, \mathbf v^{(s)}_k).
```

![Inter-scale HDP](diagrams/interscale_hdp.png)

*Code:* `interscale.relation_data`, `fit_detail_targets`, `patches`, `coarse_of`,
`train_interscale`, `InterscaleModel.predict` · MATLAB `hc_relation_data`,
`hc_fit_detail_targets`, `hc_patches`, `hc_coarse_of`, `hc_train_interscale`,
`hc_interscale_predict`.

## 2.10 Self-validation across scales and the inverse 2D-DWT

At test time the same operators are applied to relation 2 → 1 of the LR image, where the answer is
known from the two-level decomposition: $`P_b`$ predicted, $`T_b`$ least-squares level-1 coefficients.
The per-band gain

```math
\rho_b = \mathrm{clip}\Big(\frac{\langle P_b, T_b\rangle}{\langle P_b, P_b\rangle},\ 0,\ 1\Big)
```

is the factor that best scales the prediction one octave down; it multiplies the level-0 prediction
of band $`b`$. An image whose fine scale follows from its coarse scale keeps the prediction
($`\rho \approx 1`$); an image whose texture does not (fur, tissue, noise) falls back towards the LL path
($`\rho \to 0`$). The HR image is the inverse 2D-DWT with the LR image as the LL sub-band
(Figs. 2 and 8):

```math
\hat Y = A_h^{\mathsf T}(sX)A_h + \sum_{b \neq LL} S_b\big(\rho_b \widehat W_b\big).
```

![Generation of the level-0 sub-bands](diagrams/level0_generation.png)

**Two optional corrections of the gains** (Theorem 19 d, e;
[Sect. 11.19](11_mathematics.md#1119-self-validation-across-scales)). An image that is soft at full
resolution looks sharp one octave lower, so its gain is overestimated. With `gains="three-scales"` the
relation 3 → 2 is measured as well, and if the gain $`\hat\rho'`$ found there is larger still, all gains are
multiplied by $`(\hat\rho/\hat\rho')^{s^2}`$. After bicubic down-sampling all gains are underestimated; with
`gains="calibrated"` they are multiplied by one number per model, which the training pairs fix by
least squares (`Model.calibrate`). The default is the method as described above; what the corrections
change on real images is measured in [E11](12_synthetic_data.md#1214-e11--self-validation-across-scales).

*Code:* `model.Model.upscale`, `predict_details`, `validated_gains`, `calibrate` · MATLAB `hc_upscale`,
`hc_validated_gains`, `hc_calibrate`.

## 2.11 Compound-Poisson noise and its removal; the post-filter

"It defines a compound Poisson process (CPP) to model the DWT coefficients … granting the ability to
… remove the Poisson noise of the image at the same time during the process" (abstract); "brighter
regions tend to exhibit higher noise levels than darker regions" (Sect. 2).

**Image formation.** A pixel of mean value $`x`$ collects $`N \sim \mathrm{Poisson}(x/\alpha)`$ events,
each contributing $`D_i \sim \mathcal N(\alpha, \sigma_D^2)`$, plus read-out noise $`n_r \sim \mathcal N(0, \sigma_r^2)`$:

```math
y = \sum_{i=1}^{N} D_i + n_r,\qquad \mathbb E[y] = x,\qquad \mathrm{Var}[y] = a\,x + \sigma_r^2,\quad a = \alpha + \sigma_D^2/\alpha ,
```

a compound Poisson process in which the noise grows with the brightness.

**Removal**, inside the up-scaling: (1) the generalised Anscombe transform
$`f(y) = \tfrac{2}{a}\sqrt{\max(a y + \tfrac38 a^2 + \sigma_r^2,\ 0)}`$ makes the noise approximately
$`\mathcal N(0, 1)`$; (2) every detail sub-band of the two-level learned decomposition is fitted with the
two-state model of Eq. (2) — red (small) and blue (large) coefficients with variances
$`s_\mathrm{red}^2 + s_n^2`$ and $`s_\mathrm{blue}^2 + s_n^2`$, $`s_n^2`$ the noise variance carried to the band
by the filters — by EM, and shrunk to the posterior mean
$`\mathbb E[w \mid c] = \sum_S P(S \mid c)\, s_S^2/(s_S^2 + s_n^2)\, c`$; the removed part is synthesised and
subtracted. The learned bank is not a tight frame, because it amplifies what the down-sampling has weakened, so this step uses the
tight frame closest to it (`dwt.tight_bank`, [Proposition 20](11_mathematics.md#1120-the-tight-frame-next-to-the-learned-bank)): with the
learned bank itself the noise would be subtracted up to 3.2 (×2) or 10 times (×3); (3) the closed-form approximation of
the exact unbiased inverse of the transform (Mäkitalo and Foi, 2013), held at zero for
$`D \le f(0) = 2\sqrt{3/8}`$: no mean $`x \ge 0`$ has a smaller expected transform, and below that point
the closed form turns negative and then grows without bound as $`D \to 0`$, which turned denoised dark
pixels into bright ones ([Sect. 10.13](10_poisson_family.md#1013-noise-models-of-the-poisson-family-in-the-up-scaling)).

**The transform matched to the marks.** The offset $`\tfrac38a`$ is right for marks of one size only. For any mark law
$`c^* = \tfrac{7a}{8} - \tfrac{a_3}{2a}`$, $`a_3 = \mathbb E D^3/\mathbb E D`$, removes the first-order error of the variance, and the inverse
can be computed from the law itself without an approximation ([Theorem 6](11_mathematics.md#116-the-transform-matched-to-the-marks)):
`upscale(X, noise=CompoundNoise("exponential", {"g": 1.0}, 3.0))`.

**Unknown noise.** $`a`$ and $`\sigma_r^2`$ can be estimated from the noisy image itself, from the high-frequency DCT coefficients of
its flat 4 × 4 blocks ([Proposition 17](11_mathematics.md#1117-the-noise-of-one-image)): `upscale(X, noise="auto")`.

**Post-filter.** "A Gaussian filter as low pass filter could apply to remove noise-filled high
frequency components … if $`\sigma`$ will take a larger value than it should … we have erased the
fruit of our entire process" (Sect. 3): an optional Gaussian of standard deviation $`\sigma`$ (HR
pixels) on the output; $`\sigma = 0`$ (off) for clean inputs, where every $`\sigma \ge 0.5`$ lowers the PSNR
([Sect. 5.9](05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter)).

*Code:* `degradation.compound_poisson_noise`, `cpp_dispersion`, `denoise.gat`, `inverse_gat`,
`two_state_shrink`, `denoise`, `post_filter`, `dwt.tight_bank` · MATLAB `hc_gat`, `hc_inverse_gat`,
`hc_two_state_shrink`, `hc_denoise`, `hc_post_filter`, `hc_tight_bank`.

## 2.12 Complexity

| Stage | Cost |
|---|---|
| LM fit of one pair | $`O(N_\mathrm{pix}\,M)`$ per iteration (exact Jacobian, sparse operators) |
| one HDP-CPP sweep | $`O(T^2 K + T K^2)`$ messages, $`T \le 10`$ bins — about 0.7 ms |
| filter learning, $`J = 28`$, 8000 sweeps per pair | 224,000 sweeps: about 2.6 min (Python, one core); about 10 s with `engine="native"` (sufficient statistics of [Theorem 15](11_mathematics.md#1115-sufficient-statistics-and-the-learning-curve), sweeps in C) |
| inter-scale training | 120 sweeps over up to 400,000 pixels: about 2 min (×2) |
| up-scaling one image | two-level decomposition $`O(N_\mathrm{pix}L)`$, operators $`O(N_\mathrm{LR}\,K\,S\,(d + p\,s^2))`$, self-validation on a quarter of the pixels |

Measured run times are in [Sect. 5.10](05_experiments_and_ablation.md#510-run-time).

## References

* Y. W. Teh, M. I. Jordan, M. J. Beal, D. M. Blei, "Hierarchical Dirichlet processes", *JASA* 101 (2006).
* M. J. Johnson, A. S. Willsky, "Bayesian nonparametric hidden semi-Markov models", *JMLR* 14 (2013).
* E. B. Fox, E. B. Sudderth, M. I. Jordan, A. S. Willsky, "A sticky HDP-HMM with application to speaker diarization", *Ann. Appl. Stat.* 5 (2011).
* M. S. Crouse, R. D. Nowak, R. G. Baraniuk, "Wavelet-based statistical signal processing using hidden Markov models", *IEEE Trans. Signal Process.* 46 (1998).
* R. M. Neal, "Markov chain sampling methods for Dirichlet process mixture models", *J. Comput. Graph. Stat.* 9 (2000).
* M. Mäkitalo, A. Foi, "Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise", *IEEE Trans. Image Process.* 22 (2013).
* I. Daubechies, "Orthonormal bases of compactly supported wavelets", *Comm. Pure Appl. Math.* 41 (1988).
