# 10. The Poisson family: from the Poisson process to the HDP-CPP

[Chapter 6](06_compound_poisson_process.md) builds the compound Poisson process (CPP) as the method
uses it. This chapter starts one step earlier, at the Poisson process itself, and develops every
variant that leads to — or leads on from — the CPP: inhomogeneous and spatial processes, the
operations that keep the Poisson property, the CPP with six mark families, mixed Poisson and Cox
processes, shot noise, the Lévy view that ends at the Dirichlet process, the self-exciting Hawkes
process, and the discrete renewal steps of the segmentation. Every variant is a **scenario** of the
subpackage [`dwt_hdpcpp.poisson`](../python/dwt_hdpcpp/poisson): a simulation with closed-form
checks, a figure, and a smoke test. Two studies then carry the family back into the method: the step
law of the HDP-CPP segmentation (Poisson, negative binomial, geometric) and six noise models of the
Poisson family through the up-scaling.

![The Poisson family and where its members enter the method](diagrams/poisson_family.png)

Both halves of the HDP-CPP are Poisson constructions: the **cluster weights** are a normalised limit
of compound Poisson processes (the Dirichlet process, [Sect. 10.8](#108-the-lévy-view-gamma-process-and-dirichlet-process-s8)),
and the **cluster boundaries** along the frequency axis are a discrete renewal process with Poisson
steps ([Sect. 10.10](#1010-discrete-renewal-steps-the-segmentation-of-the-hdp-cpp-s10)); the Gaussian
jumps between the cluster values are the marks of the CPP, and the image noise the method removes is
a compound Poisson count ([Sect. 10.11](#1011-image-formation-noise-models-s11)).

<!-- BEGIN:poisson_scenarios -->
|  | Scenario | closed-form checks that hold (full size) | smoke test (¼ size) | figure |
|---|---|---|---|---|
| **S1** | homogeneous Poisson process | 9 / 9 | `test_s01_homogeneous_poisson_process` | p01 (a–c) |
| **S2** | inhomogeneous Poisson process | 7 / 7 | `test_s02_inhomogeneous_poisson_process` | p01 (d–f) |
| **S3** | spatial Poisson process, photon-limited images | 5 / 5 | `test_s03_spatial_poisson_process_and_photon_imaging` | p02 (a–f) |
| **S4** | superposition, thinning, marking | 12 / 12 | `test_s04_superposition_thinning_marking` | p02 (g–h) |
| **S5** | compound Poisson process, six mark families | 36 / 36 | `test_s05_compound_poisson_mark_families` | p03 |
| **S6** | mixed Poisson laws, Cox processes | 9 / 9 | `test_s06_mixed_poisson_and_cox_processes` | p04 (a–d) |
| **S7** | shot noise (filtered Poisson process) | 9 / 9 | `test_s07_shot_noise` | p04 (e–h) |
| **S8** | Lévy view: gamma process, Dirichlet process | 10 / 10 | `test_s08_levy_gamma_process_and_dirichlet_process` | p05 |
| **S9** | Hawkes self-exciting process | 10 / 10 | `test_s09_hawkes_process` | p06 |
| **S10** | discrete renewal steps of the segmentation | 17 / 17 | `test_s10_renewal_steps` | p07 |
| **S11** | image-formation noise models | 22 / 22 | `test_s11_imaging_noise_models` | p08 |
|  | **all scenarios** | **146 / 146** | `python -m pytest python/tests/test_poisson_family.py` |  |
<!-- END:poisson_scenarios -->

Every check compares a simulated quantity with its closed form at a tolerance of five to six
standard errors of the estimate at the sample size used (or the 0.01 % point of the
Kolmogorov–Smirnov statistic); exact identities — the Panjer recursion against closed-form laws,
the FFT law against the recursion, the renewal recursion — hold to 1e-12. The smoke tests run every
scenario at a quarter of its full size and require every check to hold; all 146 checks are listed
in [Sect. 10.14](#1014-every-check).

## 10.1 The homogeneous Poisson process (S1)

A counting process $`N(t)`$ with rate $`\lambda`$ is a homogeneous Poisson process when its increments
over disjoint intervals are independent and $`N(t + s) - N(t) \sim \mathrm{Poisson}(\lambda s)`$ (Kingman, 1992;
Daley and Vere-Jones, 2003). Three
equivalent descriptions give three constructions (`processes.hpp_gaps`, `processes.hpp_uniform`):

```math
\text{gaps } \tau_i - \tau_{i-1} \overset{\text{iid}}{\sim} \mathrm{Exp}(\lambda),\qquad
N(T) \sim \mathrm{Poisson}(\lambda T),\qquad
(\tau_1, \dots, \tau_n) \mid N(T) = n \;\sim\; \text{order statistics of } n \text{ uniform points on } [0, T].
```

The last one — **conditional uniformity** — is the one the image noise uses: given how many photons
hit a pixel, their arrival times carry no information. With $`\lambda = 2`$, $`T = 5`$ and 4000 paths
per construction, both constructions give $`\mathbb E N(T) = 10`$ (10.00 and 10.02) and
$`\mathrm{Var}\,N(T) = 10`$ (10.04 and 10.17); the gaps of a path of 8023 arrivals pass the
Kolmogorov–Smirnov test against $`\mathrm{Exp}(\lambda)`$ (0.0104 against the 0.01 % point 0.025), the
pooled arrival times divided by $`T`$ pass it against $`U(0, 1)`$, and the counts of the two halves of
$`[0, T]`$ are uncorrelated (−0.007).

![Poisson processes](figures/poisson/p01_poisson_processes.png)

*(a) Four counting paths and the mean $`\lambda t`$. (b) The law of $`N(T)`$ against $`\mathrm{Poisson}(\lambda T)`$.
(c) Exponential gaps. (d–f) The inhomogeneous process of Sect. 10.2.*

## 10.2 The inhomogeneous Poisson process (S2)

With an intensity $`\lambda(t)`$ the counts are $`N(t) \sim \mathrm{Poisson}(\Lambda(t))`$, $`\Lambda(t) = \int_0^t \lambda`$.
Two exact samplers (`processes.ipp_thinning`, `processes.ipp_time_change`):

* **thinning** (Lewis and Shedler, 1979): draw a homogeneous process of rate
  $`\lambda_{\max} \ge \lambda(t)`$ and keep a point at $`t`$ with probability $`\lambda(t)/\lambda_{\max}`$
  (panel d: kept points lie under the curve). The acceptance rate is $`\Lambda(T)/(\lambda_{\max} T)`$;
* **time change**: map a unit-rate process on $`[0, \Lambda(T)]`$ through $`\Lambda^{-1}`$.

Conversely the **time-rescaling theorem** (Brown et al., 2002) maps the arrivals of any intensity
back to a unit-rate process: $`\Lambda(\tau_i) - \Lambda(\tau_{i-1}) \sim \mathrm{Exp}(1)`$ (panel f; the raw
gaps are far from exponential). With $`\lambda(t) = 2 + 1.5 \sin(2\pi t/10)`$ on $`[0, 20]`$
($`\Lambda(T) = 40`$), thinning and time change give $`\mathbb E N(T)`$ = 40.10 and 40.10, the
acceptance rate is 0.5727 (0.5714), the arrival times follow $`\lambda(t)/\Lambda(T)`$ (panel e,
120,294 arrivals) and the rescaled gaps of a long path pass the test against $`\mathrm{Exp}(1)`$.

## 10.3 Spatial Poisson processes and photon-limited images (S3)

In the plane the number of points in a region $`A`$ is $`\mathrm{Poisson}(\int_A \lambda)`$ and the counts of
disjoint regions are independent — so the counts of the pixels of a detector are independent
Poisson variables. A photon-limited image is one realisation (`processes.photon_image`,
`processes.spp_from_image`): panels a–d show the camera image at 0.1, 1, 10 and 100 photons per
pixel at full brightness. For a homogeneous pattern of density $`\rho`$ the distance to the nearest
neighbour has $`P(R > r) = e^{-\pi \rho r^2}`$ and mean $`1/(2\sqrt\rho)`$: 0.7090 measured on a torus of 4961
points (0.7071), and the quadrat counts have variance-to-mean ratio 0.987 (1 for a Poisson process).

![Spatial processes and operations](figures/poisson/p02_spatial_and_operations.png)

*(a–d) Photon-limited images; PSNR of $`y/b`$ against the image $`x \in [0, 1]`$. (e, f) A planar Poisson
pattern and its nearest-neighbour distances. (g) Superposition and thinning. (h) Kept against removed
counts: independent for a Poisson count, exactly anti-correlated for a fixed count.*

## 10.4 Superposition, thinning and marking (S4)

Three operations keep the Poisson property (Kingman, 1992): the **superposition** of independent
processes is a Poisson process whose rate is the sum; **independent thinning** with probability $`p`$
(or $`p(t)`$) splits a process of rate $`\lambda`$ into *two independent* processes of rates $`p\lambda`$
and $`(1 - p)\lambda`$; **marking** (colouring) each point independently gives a Poisson process on the
product of time and mark space, whose colour classes are independent Poisson processes. The
independence of the thinned parts is special to the Poisson count — splitting a fixed number of
points binomially makes the parts exactly anti-correlated (panel h: −0.002 against −1.000). Marking
followed by accumulation of the marks is the compound Poisson process of the next section.

## 10.5 The compound Poisson process and its mark families (S5)

```math
Y(t) = \sum_{i=1}^{N(t)} D_i,\qquad
\varphi_{Y(t)}(u) = \exp\!\big(\lambda t\,(\varphi_D(u) - 1)\big),\qquad
\kappa_m\big(Y(t)\big) = \lambda t\,\mathbb E[D^m]\quad (m = 1, 2, \dots),
```

so the mean is $`\lambda t\,\mathbb E D`$, the variance $`\lambda t\,\mathbb E D^2`$, the skewness
$`\kappa_3/\kappa_2^{3/2} \propto (\lambda t)^{-1/2}`$. The law of $`Y`$ depends on the mark law; six families
(`compound.py`, $`\lambda = 4`$, 100,000 draws each, figure panels a–f):

| Marks $`D`$ | Law of $`Y`$ | Dispersion $`\mathbb E D^2/\mathbb E D`$ | Where it appears |
|---|---|---|---|
| $`D = \alpha`$ | $`\alpha\,\mathrm{Poisson}(\lambda)`$ | $`\alpha`$ | scaled Poisson noise ($`a`$ of Sect. 5.9) |
| $`\mathcal N(\mu, \sigma^2)`$ | Poisson mixture of $`\mathcal N(n\mu, n\sigma^2)`$, atom $`e^{-\lambda}`$ at 0 | $`\mu + \sigma^2/\mu`$ | the article's CPP; Gaussian gains |
| $`\mathrm{Gamma}(k, \theta)`$ | compound Poisson–gamma = Tweedie law, power $`p = (k + 2)/(k + 1)`$ (Jørgensen, 1987) | $`(k + 1)\theta`$ | EMCCD gain ($`k = 1`$) |
| $`\mathrm{Geom}(\theta)`$ on $`1, 2, \dots`$ | Pólya–Aeppli | $`(2 - \theta)/\theta`$ | clustered counts |
| $`\mathrm{Log}(q)`$ | negative binomial $`\mathrm{NB}(-\lambda/\ln(1 - q),\ 1 - q)`$ (Quenouille, 1949) | $`1/(1 - q)`$ | over-dispersed counts |
| $`\pm 1`$ | Skellam$`(\lambda p, \lambda(1 - p))`$ (Skellam, 1946) | — (both signs) | difference of two counts |

For marks on the integers the law is computed exactly. The **Panjer recursion** (Panjer, 1981),

```math
g_0 = e^{-\lambda (1 - f_0)},\qquad g_s = \frac{\lambda}{s}\sum_{j=1}^{s} j\, f_j\, g_{s-j},
```

reproduces the Pólya–Aeppli and negative-binomial closed forms to 1.4e-16, and the **FFT law**
$`g = \mathrm{IFFT}\big(\exp(\lambda(\mathrm{FFT}(f) - 1))\big)`$ reproduces the recursion to 4e-17; with
the marks $`-1, +1`$ placed on a circle of 256 points it gives the Skellam law to 1.1e-16 (negative
values wrap to the end). Every sample matches its law: means, variances and skewnesses within
tolerance, total-variation distances of 0.002–0.007 for the lattice laws, Kolmogorov–Smirnov
distances of 0.002 (Tweedie series) and 0.003 (Gaussian mixture), the atom $`P(Y = 0) = e^{-\lambda}`$
(0.0181 against 0.0183), and the empirical characteristic functions match
$`\exp(\lambda(\varphi_D(u) - 1))`$ (panel h; the lattice law $`D = 2`$ has a periodic $`|\varphi|`$).

![Compound Poisson families](figures/poisson/p03_compound_families.png)

## 10.6 Mixed Poisson laws and Cox processes (S6)

A **mixed Poisson** count has a random mean: $`N \mid \Lambda \sim \mathrm{Poisson}(\Lambda)`$, so
$`\mathbb E N = \mathbb E\Lambda`$ and $`\mathrm{Var}\,N = \mathbb E\Lambda + \mathrm{Var}\,\Lambda`$ — over-dispersed. A gamma mean,
$`\Lambda = m\,G`$ with $`G \sim \mathrm{Gamma}(L, 1/L)`$, gives the negative binomial with the quadratic variance
$`m + m^2/L`$ (measured 100.08 for 100 at $`m = 20`$, $`L = 5`$). A **Cox process** (Cox, 1955) has a random
intensity; in the log-Gaussian Cox process (Møller et al., 1998) $`\lambda(u) = \exp(\mu + \sigma Z(u))`$ with
$`Z`$ a unit Gaussian field of correlation $`C(r)`$, so that

```math
\mathbb E\lambda = e^{\mu + \sigma^2/2},\qquad g(r) = \frac{\mathbb E[\lambda(u)\lambda(u + r)]}{(\mathbb E\lambda)^2} = e^{\sigma^2 C(r)},\qquad
\mathrm{Var}\,N(W) = \mathbb E N(W) + (\mathbb E\lambda)^2 \sum_{u, v \in W}\big(g(u - v) - 1\big).
```

The variance-to-mean ratio of the counts therefore grows with the window (panel d: 2.0 for one
pixel, 48.6 in theory and 46.3 measured for 8 × 8 windows, 101.6 and 94.3 for 16 × 16), unlike a Poisson process
(1 at every scale). Each measured value is the mean over 48 fields of 128 × 128 pixels of the variance
of one field's windows about that field's own mean, which lowers it by a few per cent for the large
windows. A **compound Cox** sum — marks on the events of a Cox process — has
$`\mathbb E Y = \mathbb E\Lambda\,\mathbb E D`$ and $`\mathrm{Var}\,Y = \mathbb E\Lambda\,\mathbb E D^2 + \mathrm{Var}\,\Lambda\,(\mathbb E D)^2`$ (37.31
measured for 37.5).

![Mixed, Cox and shot noise](figures/poisson/p04_mixed_cox_and_shot_noise.png)

*(a) The negative binomial against the Poisson law of the same mean. (b, c) A log-Gaussian Cox
process: log-intensity and counts. (d) Fano factor against the window. (e–h) Shot noise (Sect. 10.7).*

## 10.7 Shot noise: the filtered Poisson process (S7)

Filtering the impulses of a marked Poisson process with a response $`h`$ gives shot noise,
$`X(t) = \sum_i D_i\,h(t - \tau_i)`$ (Rice, 1944). **Campbell's theorem** gives every cumulant,
$`\kappa_m = \lambda\,\mathbb E[D^m] \int h^m`$, and the autocovariance
$`\lambda\,\mathbb E D^2 \int h(u)h(u + s)\,du`$; with $`h = e^{-t/\tau}`$ the autocorrelation is $`e^{-s/\tau}`$
(panel f) and the skewness falls as $`\lambda^{-1/2}`$ — shot noise becomes Gaussian at high rates (panel
g). With a box $`h`$ of unit length $`X`$ is the CPP count of a window: shot noise is the CPP seen
through a linear filter. The simulation (`shot_noise.shot_noise_1d`) bins the arrivals and averages
the kernel over every bin, so that $`\sum_k h_k\,dt = \int h`$ exactly and the variance is exact to
$`O(dt^2/\tau^2)`$ (1.87494 for 1.875).

In the plane, photon counts blurred by a point-spread function after detection,
$`y = h * (\alpha N)`$, have $`\mathbb E y = h * x`$, $`\mathrm{Var}\,y = \alpha\,(h^2 * x)`$ and the correlation
$`(h \star h)(r)/\sum h^2`$ (panel h: variance 8.34 for 8.38, neighbour correlation 0.582 for 0.582 with a
Gaussian $`h`$ of σ = 0.7 px). The noise of such an image is **not white** — the property the method's
denoiser assumes ([Sect. 10.13](#1013-noise-models-of-the-poisson-family-in-the-up-scaling)).

## 10.8 The Lévy view: gamma process and Dirichlet process (S8)

A Lévy process with a finite Lévy measure $`\nu`$ is a compound Poisson process: jumps arrive at
rate $`\nu(\mathbb R)`$ with the law $`\nu/\nu(\mathbb R)`$. The **gamma process** has the infinite Lévy measure
$`\nu(dx) = a\,x^{-1}e^{-bx}\,dx`$ and $`\Gamma(t) \sim \mathrm{Gamma}(at, b)`$; its jumps larger than $`\varepsilon`$ form a
CPP of rate $`a\,E_1(b\varepsilon)`$, and the missing small jumps have mean $`a(1 - e^{-b\varepsilon})/b`$. The
Ferguson–Klass series (Ferguson and Klass, 1972) draws the jumps in decreasing order,
$`J_i = N^{-1}(\Gamma_i)`$ with $`N(x) = a\,E_1(bx)`$ and $`\Gamma_i`$ the arrivals of a unit-rate process (`levy.py`). The
gamma process is the limit of these CPPs (panel b: ε = 0.3, 0.03, 0.003); at ε = 10⁻³ (12.7 jumps on
average) $`\Gamma(1)`$ has mean 1.996 and variance 1.923 for 2 and 2.

**Normalising the jumps gives the Dirichlet process** (Ferguson, 1973): with atoms
$`\theta_i \sim H`$, $`G = \sum_i (J_i/\sum_j J_j)\,\delta_{\theta_i} \sim \mathrm{DP}(a, H)`$ — the same law as stick
breaking (Sethuraman, 1994), whose ranked weights follow the Poisson–Dirichlet law (Kingman, 1975).
Two closed forms check the construction for α = 1 (3000 draws each): $`\mathbb E\sum_i w_i^2 = 1/(1 + \alpha)`$
= 0.5 (0.5039 normalised gamma, 0.5032 stick breaking) and the expected largest weight, the
Golomb–Dickman constant 0.6243 (Shepp and Lloyd, 1966) (0.6282 and 0.6261). The **weak-limit prior of
the HDP-CPP**, $`\beta \sim \mathrm{Dir}(\gamma/K, \dots, \gamma/K)`$, is the normalised gamma process observed on $`K`$
cells ($`\beta_k = G_k/\sum G`$, $`G_k \sim \mathrm{Gamma}(\gamma/K, 1)`$), with
$`\mathbb E\sum_k\beta_k^2 = (\gamma/K + 1)/(\gamma + 1)`$ = 0.5417 for $`K = 12`$, γ = 1 (0.5417 measured) — 0.0417
above the DP value: the truncation keeps a little more mass on the largest clusters. The Chinese
restaurant process that seats the first pair ([Sect. 2.6](02_methodology.md)) opens
$`\sum_{i < n} \alpha/(\alpha + i)`$ tables on average (5.19 for 100 customers; 5.13 measured).

![Levy view](figures/poisson/p05_levy_and_dirichlet.png)

## 10.9 The Hawkes process (S9)

A self-exciting process (Hawkes, 1971) raises its own intensity at every event,
$`\lambda(t) = \mu + \sum_{\tau_i < t} n\beta\,e^{-\beta(t - \tau_i)}`$, with branching ratio $`n < 1`$. Two samplers
(`hawkes.py`): Ogata's thinning (Ogata, 1981) — between events the intensity only decays, so its value
after the last event bounds it — and the cluster representation: immigrants at rate $`\mu`$, each
event with $`\mathrm{Poisson}(n)`$ children after $`\mathrm{Exp}(\beta)`$ delays. Every immigrant starts a cluster
whose size has the **Borel law** $`P(C = k) = e^{-nk}(nk)^{k-1}/k!`$, $`\mathbb E C = 1/(1 - n)`$,
$`\mathrm{Var}\,C = n/(1 - n)^3`$, so on long windows the count is a **compound Poisson count with Borel marks**:
stationary rate $`\mu/(1 - n)`$ and Fano factor $`\mathbb E C^2/\mathbb E C = 1/(1 - n)^2`$. For the exponential
kernel the covariance density of the counts is
$`\Lambda\, n\beta(2 - n)/(2(1 - n))\, e^{-\beta(1 - n)|\tau|}`$, which gives the exact Fano factor of every window
(panel b). With μ = 1, n = 0.5, β = 2: rates 2.007 (Ogata) and 2.005 (branching) for 2, Fano factors
2.12 (W = 1, theory 2.10) and 3.91 (W = 16, theory 3.81) on the way to 4, Borel moments 1.990 and
3.94 for 2 and 4. In a single-photon detector the children are **afterpulses**: a pixel's count is the
CPP of its primary detections with Borel cluster sizes, with variance $`x/(1 - n)^2`$ (41.09 measured
for 40.82 at x = 20, n = 0.3) — a noise model of Sect. 10.11.

![Hawkes process](figures/poisson/p06_hawkes.png)

## 10.10 Discrete renewal steps: the segmentation of the HDP-CPP (S10)

On the frequency bins of the filter the segment boundaries of the HDP-CPP form a **discrete renewal
process**: steps $`d_1, d_2, \dots`$ i.i.d. on $`1, 2, \dots`$ ([Sect. 6.3](06_compound_poisson_process.md#63-along-the-coefficients-poisson-steps));
with the states of the hierarchical Dirichlet process (Teh et al., 2006) it is the explicit-duration
hidden semi-Markov model of Johnson and Willsky (2013).
Three step laws with the same mean $`1 + \lambda`$ (`renewal.py`):

```math
\underbrace{d = 1 + \mathrm{Poisson}(\lambda)}_{\text{HDP-CPP}},\qquad
\underbrace{d = 1 + \mathrm{NB}\big(r,\ \tfrac{r}{r + \lambda}\big)}_{\mathrm{Var}\,d = \lambda + \lambda^2/r},\qquad
\underbrace{P(d) = p(1 - p)^{d-1},\ p = \tfrac{1}{1 + \lambda}}_{\text{HDP-HMM}} .
```

The negative binomial connects the other two: $`r = 1`$ is the geometric step and $`r \to \infty`$ the
Poisson step. The **hazard** $`h(d) = P(D = d)/P(D \ge d)`$ — the probability that a segment that has
lasted $`d - 1`$ bins ends at bin $`d`$ — is constant for the geometric step (no memory), increasing for
the Poisson step (segments have a typical width) and in between for the negative binomial (panel b).
The renewal density $`u(t)`$, the probability that a segment starts at bin $`t`$, solves
$`u(0) = 1`$, $`u(t) = \sum_{d=1}^{t} p(d)\,u(t - d)`$ and tends to $`1/\mathbb E d`$ (panel c); the exact law of the
number of segments on $`T`$ bins follows from the same recursion (panel d): with λ = 3 and $`T = 60`$ all
three laws give about 15.5 segments, with standard deviations 1.70 (Poisson), 2.23 (NB, r = 4) and
3.33 (geometric) — the Poisson step segments most regularly.

![Renewal steps](figures/poisson/p07_renewal_steps.png)

**The negative-binomial step in the HDP-CPP.** `HDPCPPConfig(duration="negbin", nb_shape=r)` (MATLAB
`hc_hdpcpp_config('duration', 'negbin', 'nb_shape', r)`) uses $`d = 1 + \mathrm{NB}(r_k, p_k)`$,
$`p_k = r_k/(r_k + \lambda_k)`$, in all three places where the step law enters the blocked Gibbs sampler:

* the **duration tables** of the backward messages, $`\log p_k(d)`$ and the survival
  $`P(D \ge d) = I_{1-p}(d - 1, r)`$ (regularised incomplete beta function), checked against the sum over
  all 3⁵ paths (`test_backward_messages_equal_brute_force_enumeration[negbin]`) and against MATLAB
  to 1.8e-14 (`matlab/tests/test_parity.m`);
* the **completion of the censored last segment**, drawn from the truncated negative binomial;
* the **conjugate update**: with $`p \sim \mathrm{Beta}(1, 1)`$, $`p_k \mid \text{steps} \sim \mathrm{Beta}(1 + r_k m_k,\ 1 + \sum_i n_i)`$
  ($`m_k`$ segments of cluster $`k`$, steps $`n_i = d_i - 1`$), and $`\lambda_k = r_k(1 - p_k)/p_k`$ — for $`r = 1`$ this is
  exactly the geometric update of the HDP-HMM.

With `nb_learn_shape=True` the shape of every cluster is sampled from a grid (1, 2, 3, 4, 6, 8, 12,
16, 24, 32, 48, 64) with $`p_k`$ integrated out,

```math
P(r_k \mid n_1, \dots, n_m) \;\propto\; \prod_{i=1}^{m}\binom{n_i + r_k - 1}{n_i}\; B\Big(1 + r_k m,\ 1 + \sum_i n_i\Big),
```

so the data choose between memoryless and CPP-like steps: 400 geometric steps put the posterior
median of $`r`$ at 1–2, 400 Poisson steps at 24 or more (`test_negbin_shape_is_learned_from_the_steps`).
[Sect. 10.12](#1012-the-step-law-of-the-segmentation) measures what the step law changes.

## 10.11 Image-formation noise models (S11)

A pixel of mean grey level $`x`$ (one count = one grey level), observed through six members of the
family (`imaging.py`):

| Key | Model | $`\mathrm{Var}\,y`$ | Family |
|---|---|---|---|
| `poisson` | $`y \sim \mathrm{Poisson}(x)`$ | $`x`$ | Poisson |
| `poisson_gaussian` | $`\mathrm{Poisson}(x) + \mathcal N(0, 4^2)`$ | $`x + 16`$ | CPP + read noise |
| `emccd` | $`N \sim \mathrm{Poisson}(x)`$, $`y = \sum_{i \le N} D_i`$, $`D \sim \mathrm{Exp}(1)`$ | $`2x`$ | compound Poisson–gamma (Tweedie); the gain register of an EMCCD (Hirsch et al., 2013) |
| `negbin` | $`y \sim \mathrm{Poisson}(xG)`$, $`G \sim \mathrm{Gamma}(50, 1/50)`$ | $`x + x^2/50`$ | mixed Poisson |
| `afterpulse` | $`N \sim \mathrm{Poisson}(0.7x)`$, each with a Borel(0.3) cluster | $`x/0.49`$ | Hawkes / CPP with Borel marks |
| `correlated_shot` | $`y = x + h * (4N - x)`$, $`N \sim \mathrm{Poisson}(x/4)`$, Gaussian $`h`$, σ = 0.7 px | $`4\sum h^2\,x`$, correlated | filtered shot noise |

The method's denoiser stabilises the variance, shrinks the learned wavelet coefficients with the
two-state model and inverts the transform ([Sect. 2.11](02_methodology.md)). Its **matched
transform** follows from the variance function alone:

* for the compound laws the variance is linear in $`x`$ whatever the marks, so the generalised Anscombe
  transform (GAT) with the dispersion $`a = \mathbb E D^2/\mathbb E D`$ applies — 2 for the EMCCD gain,
  $`1/(1 - n)^2`$ = 2.04 for afterpulsing, $`4\sum h^2`$ = 0.67 for the filtered shot noise;
* for the mixed Poisson law the variance is quadratic, and the transform
  $`f(y) = 2\sqrt{L - 1/2}\,\mathrm{asinh}\,\sqrt{(y + 3/8)/(L - 3/4)}`$ (Anscombe, 1948) has variance within
  0.6 % of 1 from a mean of 5 counts on and within 0.1 % from 20 counts (L = 10 and 50); its exact unbiased inverse $`\mathbb E[f(y) \mid x] \mapsto x`$ is tabulated
  from the negative-binomial pmf, the construction of Mäkitalo and Foi (2011) for Poisson noise;
* the filtered shot noise keeps unit variance after the GAT but stays correlated, $`(h * w)/\|h\|`$; its
  denoiser also needs the noise power of that covariance in every sub-band
  (`denoise.subband_noise_power`) instead of the white-noise power.

Panel a of the figure shows the measured variance functions on their closed forms; panel b the
matched transforms — within 1.5 % of unit variance from 5 counts on for the Poisson, Poisson–Gaussian
and negative-binomial transforms, from about 20 counts on (0.97) for the compound laws with random
marks, which fall to 0.62 at 2 counts; panel c what the Poisson GAT ($`a = 1`$) makes of every model —
the variance stays near 2 for the EMCCD and afterpulsing models, grows to 5.4 for the mixed law at
bright pixels and is 4.8 for the read noise at dark ones.

![Imaging noise models](figures/poisson/p08_imaging_noise.png)

## 10.12 The step law of the segmentation

**Synthetic segmentations.** Noisy piecewise-constant sequences of 100 bins (three levels −1, 0, 1,
noise σ = 0.6, two observations per bin) whose segment lengths follow each step law with mean 8; the
HDP-CPP with each of the four step laws, 1500 blocked Gibbs sweeps (1000 kept), 60 data sets per law
(`run_synthetic.py e05-durations`, part of [experiment E5](12_synthetic_data.md#128-e5--what-the-steps-can-tell); all data here are
synthetic). The Brier score is the mean squared difference between the posterior
boundary probabilities and the true boundaries; the boundary F1 counts the boundaries of probability
above 1/2 within one bin of a true one.

<!-- BEGIN:poisson_durations_synthetic -->
| true steps | fitted step law | Brier score ± s.e. | boundary F1 | segment-count error | true segments | mean learned r |
|---|---|---|---|---|---|---|
| 1 + Poisson(λ) | Poisson steps (HDP-CPP) | 0.0447 ± 0.0024 | 0.901 | +6.46 | 13.2 |  |
|  | NB steps, r = 4 | 0.0392 ± 0.0020 | 0.899 | +2.84 | 13.2 |  |
|  | NB steps, r learned | **0.0376** ± 0.0020 | 0.894 | +1.88 | 13.2 | 15.4 |
|  | geometric steps (HDP-HMM) | 0.0594 ± 0.0025 | 0.870 | +9.65 | 13.2 |  |
| 1 + NB(r = 4) | Poisson steps (HDP-CPP) | 0.0645 ± 0.0031 | 0.845 | +10.48 | 13.2 |  |
|  | NB steps, r = 4 | 0.0463 ± 0.0026 | 0.849 | +3.02 | 13.2 |  |
|  | NB steps, r learned | **0.0457** ± 0.0027 | 0.847 | +2.09 | 13.2 | 12.8 |
|  | geometric steps (HDP-HMM) | 0.0617 ± 0.0028 | 0.845 | +8.55 | 13.2 |  |
| geometric | Poisson steps (HDP-CPP) | 0.0932 ± 0.0048 | 0.803 | +16.11 | 13.7 |  |
|  | NB steps, r = 4 | **0.0529** ± 0.0037 | 0.826 | +2.48 | 13.7 |  |
|  | NB steps, r learned | 0.0535 ± 0.0037 | 0.823 | +1.60 | 13.7 | 11.8 |
|  | geometric steps (HDP-HMM) | 0.0638 ± 0.0045 | 0.836 | +7.31 | 13.7 |  |
<!-- END:poisson_durations_synthetic -->

On long noisy sequences the step law matters. Every prior over-segments these data (all
segment-count errors are positive), and the Poisson step most when the segments have no typical
width: on geometric steps it finds 16.1 segments too many and its Brier score (0.093) is 1.5 to 1.8
times that of the other three laws. On Poisson steps the Poisson prior beats the geometric one
(0.045 against 0.059) but not the negative-binomial ones (0.039 with r = 4, 0.038 with r learned).
The negative-binomial step with a learned shape is the best or within 0.0006 of the best for all
three truths, over-segments least (+1.6 to +2.1 segments) and has the lowest Brier score on 38 of the
60 Poisson data sets. Its learned shapes move in the expected direction — 15.4 on Poisson steps,
12.8 on NB(4) steps, 11.8 on geometric steps, against 18.3 for the mean of the uniform prior on the
grid — but with about four segments per level the data say little about r, and r = 4 fixed does as
well. The geometric step of the HDP-HMM has the best boundary F1 on its own data (0.836), not the best
Brier score. How many steps it takes to tell the laws apart is computed in [Theorem 9](11_mathematics.md#119-what-the-steps-can-tell).

**Filter learning.** The four step laws in the learning of the filters from the 28 training pairs
(1000 sweeps per pair, three seeds; LL path on Set5 + Set14):

<!-- BEGIN:poisson_durations_filter -->
| filter | step law | PSNR (dB), mean of 3 seeds | range over seeds | segments | P(boundary) at free bins 1, 2, ... |
|---|---|---|---|---|---|
| ×2 ideal | Poisson steps (HDP-CPP) | 32.2984 | 32.2984–32.2985 | 6.00 | 0.00 1.00 1.00 1.00 1.00 1.00 0.00 |
|  | NB steps, r = 4 | 32.2984 | 32.2984–32.2984 | 6.00 | 0.00 1.00 1.00 1.00 1.00 1.00 0.00 |
|  | NB steps, r learned | 32.2984 | 32.2983–32.2985 | 6.00 | 0.00 1.00 1.00 1.00 1.00 1.00 0.00 |
|  | geometric steps (HDP-HMM) | 32.2985 | 32.2984–32.2985 | 6.00 | 0.00 1.00 1.00 1.00 1.00 1.00 0.00 |
| ×2 bicubic | Poisson steps (HDP-CPP) | 32.3996 | 32.3995–32.3997 | 7.00 | 0.00 1.00 1.00 1.00 1.00 1.00 1.00 |
|  | NB steps, r = 4 | 32.3995 | 32.3994–32.3996 | 7.00 | 0.00 1.00 1.00 1.00 1.00 1.00 1.00 |
|  | NB steps, r learned | 32.3994 | 32.3994–32.3995 | 7.00 | 0.00 1.00 1.00 1.00 1.00 1.00 1.00 |
|  | geometric steps (HDP-HMM) | 32.3995 | 32.3995–32.3996 | 7.00 | 0.00 1.00 1.00 1.00 1.00 1.00 1.00 |
| ×3 ideal | Poisson steps (HDP-CPP) | 29.0563 | 29.0544–29.0601 | 6.43 | 0.00 1.00 1.00 1.00 1.00 1.00 0.26 0.09 0.04 0.04 |
|  | NB steps, r = 4 | 29.0561 | 29.0541–29.0596 | 6.24 | 0.00 1.00 1.00 1.00 1.00 1.00 0.20 0.03 0.00 0.00 |
|  | NB steps, r learned | 29.0543 | 29.0543–29.0544 | 6.00 | 0.00 1.00 1.00 1.00 1.00 1.00 0.00 0.00 0.00 0.00 |
|  | geometric steps (HDP-HMM) | 29.0561 | 29.0540–29.0601 | 6.36 | 0.00 1.00 1.00 1.00 1.00 1.00 0.32 0.01 0.01 0.02 |
<!-- END:poisson_durations_filter -->

On the filter the step law does not matter. With 28 training pairs the data fix every boundary of
the pass band and the transition (posterior probability 0 or 1 at ×2), and the four laws learn the
same filter: the mean LL-path PSNRs agree to 0.0002 dB at ×2, under both degradations. At ×3 one boundary
inside the stop band, between bins 6 and 7, is uncertain (posterior 0.20–0.32 under the three fixed
laws, 0 with the learned shape); a chain that keeps it ends at 29.060 dB and one that drops it at
29.054 dB, under every law, so the spread between seeds (0.006 dB) is larger than the difference
between the laws. The learned shapes of the occupied clusters spread over the whole grid (1 to 64):
each cluster is one segment, which says nothing about its step law. The prior of the step length
therefore leaves the learned filter unchanged — as the ablation found for Poisson against geometric
steps ([Sect. 5.7](05_experiments_and_ablation.md#57-size-of-the-image-bank-and-the-prior-of-the-filter)) —
and matters where segments are many and the data noisy, as in the synthetic study.

![Duration study](figures/poisson/p10_duration_study.png)

## 10.13 Noise models of the Poisson family in the up-scaling

The six noise models on the LR images of Set5 + Set14 (ideal ×2 model, one noise draw per image with
the seeds of [Sect. 5.9](05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter);
PSNR / SSIM against the clean HR image; `run_poisson.py noise`):

<!-- BEGIN:poisson_noise -->
| Noise on the LR image (Set5 + Set14, ×2) | LR PSNR | bicubic | HDP-CPP, no denoising | HDP-CPP + Poisson GAT (a = 1) | HDP-CPP + matched transform | matched transform |
|---|---|---|---|---|---|---|
| Poisson | 27.60 | 27.00 / 0.671 | 26.34 / 0.633 | **28.52** / 0.768 | **28.52** / 0.768 | GAT a = 1 |
| Poisson–Gaussian, σr = 4 | 27.02 | 26.64 / 0.650 | 25.93 / 0.609 | 28.17 / 0.745 | **28.28** / 0.760 | GAT a = 1, σr = 4 |
| EMCCD: compound Poisson–exponential, g = 1 | 24.60 | 25.02 / 0.573 | 24.09 / 0.527 | 26.14 / 0.629 | **27.24** / 0.721 | GAT a = 2 |
| mixed Poisson (gamma), L = 50 | 21.87 | 22.97 / 0.499 | 21.88 / 0.455 | 23.41 / 0.518 | **25.95** / 0.670 | NB VST L = 50 |
| afterpulsing: Hawkes / Borel clusters, n = 0.3 | 24.51 | 24.95 / 0.569 | 24.01 / 0.523 | 26.05 / 0.624 | **27.22** / 0.719 | GAT a = 2.04 |
| filtered shot noise, a = 4, Gaussian h of σ = 0.7 px | 29.28 | 27.19 / 0.734 | 27.28 / 0.733 | 27.23 / 0.743 | **28.11** / 0.785 | GAT a = 0.67 |
<!-- END:poisson_noise -->

<!-- BEGIN:poisson_noise_white -->
Filtered shot noise with the matched variance but the white-noise sub-band power: 27.49 dB / 0.753, against 28.11 dB with the sub-band power of its covariance and 27.28 dB without denoising.
<!-- END:poisson_noise_white -->

The Poisson row reproduces [Sect. 5.9](05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter)
(same seeds). For the five models whose pixels are independent, the matched transform beats the
Poisson assumption wherever the two differ — by 0.11 dB with read noise, 1.11 dB for the EMCCD gain,
2.54 dB for the mixed Poisson law and 1.18 dB for afterpulsing — and raises the PSNR of the up-scaling
by 2.18–4.07 dB over no denoising and by 1.52–2.97 dB over bicubic interpolation of the noisy image.
The compound laws need only their dispersion: the EMCCD model (exponential marks) and the afterpulsing
model (Borel marks) have different mark laws, nearly the same dispersion (2 and 2.04), and gain the
same (3.16 and 3.22 dB). The quadratic variance of the mixed law needs its own transform: the Poisson
GAT recovers 1.53 dB of the 4.07 dB. The filtered shot noise is correlated across pixels: with the
matched variance but the white-noise sub-band power the denoiser gains 0.21 dB, with the sub-band
power of the covariance given by Campbell's theorem 0.83 dB, and the Poisson GAT loses 0.05 dB.

![Noise study](figures/poisson/p09_noise_study.png)

**A correction found by this study.** The closed-form inverse of the GAT (Mäkitalo and Foi, 2013) is
an approximation of the exact unbiased inverse for $`D`$ above $`f(0) = 2\sqrt{3/8}`$; below that point it
turns negative and then grows without bound as $`D \to 0`$. Denoised dark pixels can fall there, and
the earlier implementation returned large values for them — isolated bright pixels in dark regions.
The inverse is now held at zero for $`D \le 2\sqrt{3/8}`$ (no mean $`x \ge 0`$ has a smaller expected transform),
in Python and MATLAB. The measurements of [Sect. 5.9](05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter)
were repeated: the denoised results rise by 0.06–0.08 dB at a = 0.25 and a = 1, those at a = 4 and of
the compound setting do not change at two decimals, and the post-filter study is unchanged. (Release 1.2 changed the
filter bank of the noise removal as well, [Sect. 5.9](05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter);
the numbers of this section are those of the new bank.)

## 10.14 Every check

<details>
<summary>All closed-form checks of the eleven scenarios at full size (results/poisson/scenarios.csv)</summary>

<!-- BEGIN:poisson_checks -->
|  | quantity | theory | measured | error | tolerance | holds |
|---|---|---|---|---|---|---|
| S1 | E N(T), exponential gaps | 10 | 9.998 | 0.00015 (rel.) | 0.025 | yes |
| S1 | Var N(T), exponential gaps | 10 | 10.04 | 0.0039 (rel.) | 0.1146 | yes |
| S1 | E N(T), uniform order statistics | 10 | 10.02 | 0.00235 (rel.) | 0.025 | yes |
| S1 | Var N(T), uniform order statistics | 10 | 10.17 | 0.01654 (rel.) | 0.1146 | yes |
| S1 | TV(empirical law of N(T), Poisson(λT)) | 0 | 0.0226 | 0.0226 | 0.07297 | yes |
| S1 | mean gap 1/λ | 0.5 | 0.4985 | 0.002954 (rel.) | 0.05582 | yes |
| S1 | KS(gaps, Exp(λ)) | 0 | 0.01044 | 0.01044 | 0.0249 | yes |
| S1 | KS(arrival times / T, U(0, 1)) - conditional uniformity | 0 | 0.00389 | 0.00389 | 0.01115 | yes |
| S1 | corr(N(0, T/2), N(T/2, T)) - independent increments | 0 | -0.006673 | 0.006673 | 0.07906 | yes |
| S2 | Λ(T) = ∫ λ (trapezoid on 4001 points) | 40 | 40 | 1.42e-15 (rel.) | 1e-06 | yes |
| S2 | E N(T), thinning | 40 | 40.1 | 0.00245 (rel.) | 0.01443 | yes |
| S2 | Var N(T), thinning | 40 | 38.83 | 0.02922 (rel.) | 0.1299 | yes |
| S2 | E N(T), time change | 40 | 40.1 | 0.002592 (rel.) | 0.01443 | yes |
| S2 | acceptance rate Λ(T) / (λmax T) | 0.5714 | 0.5727 | 0.002202 (rel.) | 0.009546 | yes |
| S2 | KS(Λ(τ)/Λ(T), U(0, 1)) - arrivals follow λ(t) | 0 | 0.001612 | 0.001612 | 0.00643 | yes |
| S2 | KS(Λ(τi) − Λ(τi−1), Exp(1)) - time-rescaling theorem | 0 | 0.006343 | 0.006343 | 0.01113 | yes |
| S3 | E nearest-neighbour distance 1/(2√ρ) | 0.7071 | 0.709 | 0.002668 (rel.) | 0.04453 | yes |
| S3 | quadrat dispersion index Var/mean | 1 | 0.9865 | 0.01347 (rel.) | 0.3536 | yes |
| S3 | photon image: total count = b Σx (b = 10) | 2.4e+05 | 2.4e+05 | 0.002115 (rel.) | 0.0102 | yes |
| S3 | photon image: Σ(c − bx)² / Σ bx (b = 10) | 1 | 1.005 | 0.00454 (rel.) | 0.03686 | yes |
| S3 | points from the intensity image: Σ(c − bx)² / Σ bx | 1 | 0.9926 | 0.007364 (rel.) | 0.03686 | yes |
| S4 | superposition: E N = (λ1 + λ2) T | 35 | 35.09 | 0.002629 (rel.) | 0.01336 | yes |
| S4 | superposition: Var N = (λ1 + λ2) T | 35 | 33.88 | 0.03214 (rel.) | 0.1126 | yes |
| S4 | superposition: share of process 1 = λ1/(λ1 + λ2) | 0.2857 | 0.2858 | 0.000146 (rel.) | 0.02335 | yes |
| S4 | superposition: KS(gaps, Exp(λ1 + λ2)) | 0 | 0.01148 | 0.01148 | 0.02678 | yes |
| S4 | thinning: E kept = p λ T | 9 | 9.066 | 0.007361 (rel.) | 0.02635 | yes |
| S4 | thinning: E removed = (1 − p) λ T | 21 | 20.99 | 0.000571 (rel.) | 0.01725 | yes |
| S4 | thinning: corr(kept, removed) = 0 (independent processes) | 0 | -0.002008 | 0.002008 | 0.07906 | yes |
| S4 | marking: E count of colour 1 = 0.5 λ T | 20 | 20.08 | 0.003875 (rel.) | 0.01768 | yes |
| S4 | marking: E count of colour 2 = 0.3 λ T | 12 | 11.93 | 0.005625 (rel.) | 0.02282 | yes |
| S4 | marking: E count of colour 3 = 0.2 λ T | 8 | 7.969 | 0.003844 (rel.) | 0.02795 | yes |
| S4 | marking: max \|corr\| between colours | 0 | 0.009395 | 0.009395 | 0.07906 | yes |
| S4 | thinning with p(t) = t/T: E kept = λ T / 2 | 15 | 14.96 | 0.002983 (rel.) | 0.02041 | yes |
| S5 | degenerate: mean λ E[D] | 8 | 7.994 | 0.000763 (rel.) | 0.007906 | yes |
| S5 | degenerate: variance λ E[D²] | 16 | 15.97 | 0.001815 (rel.) | 0.02372 | yes |
| S5 | degenerate: skewness κ3/κ2^1.5 | 0.5 | 0.5001 | 7.37e-05 | 0.05809 | yes |
| S5 | degenerate: \|E e^(iuY) − exp(λ(φD(u) − 1))\|, u = 0.7 | 0 | 0.000507 | 0.000507 | 0.01581 | yes |
| S5 | gaussian: mean λ E[D] | 1.2 | 1.206 | 0.004729 (rel.) | 0.02751 | yes |
| S5 | gaussian: variance λ E[D²] | 4.36 | 4.382 | 0.005152 (rel.) | 0.0262 | yes |
| S5 | gaussian: skewness κ3/κ2^1.5 | 0.4073 | 0.381 | 0.02634 | 0.08117 | yes |
| S5 | gaussian: \|E e^(iuY) − exp(λ(φD(u) − 1))\|, u = 0.7 | 0 | 0.004354 | 0.004354 | 0.01581 | yes |
| S5 | gamma: mean λ E[D] | 4 | 3.997 | 0.000704 (rel.) | 0.01118 | yes |
| S5 | gamma: variance λ E[D²] | 8 | 7.953 | 0.005909 (rel.) | 0.02958 | yes |
| S5 | gamma: skewness κ3/κ2^1.5 | 1.061 | 1.047 | 0.01328 | 0.1162 | yes |
| S5 | gamma: \|E e^(iuY) − exp(λ(φD(u) − 1))\|, u = 0.7 | 0 | 0.002021 | 0.002021 | 0.01581 | yes |
| S5 | geometric: mean λ E[D] | 10 | 10.03 | 0.003358 (rel.) | 0.01 | yes |
| S5 | geometric: variance λ E[D²] | 40 | 39.96 | 0.001049 (rel.) | 0.02806 | yes |
| S5 | geometric: skewness κ3/κ2^1.5 | 0.9289 | 0.9155 | 0.01342 | 0.09992 | yes |
| S5 | geometric: \|E e^(iuY) − exp(λ(φD(u) − 1))\|, u = 0.7 | 0 | 0.001682 | 0.001682 | 0.01581 | yes |
| S5 | logarithmic: mean λ E[D] | 6.548 | 6.546 | 0.000359 (rel.) | 0.00977 | yes |
| S5 | logarithmic: variance λ E[D²] | 16.37 | 16.25 | 0.007154 (rel.) | 0.02931 | yes |
| S5 | logarithmic: skewness κ3/κ2^1.5 | 0.9886 | 0.9725 | 0.01609 | 0.1132 | yes |
| S5 | logarithmic: \|E e^(iuY) − exp(λ(φD(u) − 1))\|, u = 0.7 | 0 | 0.003145 | 0.003145 | 0.01581 | yes |
| S5 | rademacher: mean λ E[D] | 1.6 | 1.609 | 0.005837 (rel.) | 0.01976 | yes |
| S5 | rademacher: variance λ E[D²] | 4 | 4.015 | 0.003751 (rel.) | 0.02372 | yes |
| S5 | rademacher: skewness κ3/κ2^1.5 | 0.2 | 0.2005 | 0.000544 | 0.05809 | yes |
| S5 | rademacher: \|E e^(iuY) − exp(λ(φD(u) − 1))\|, u = 0.7 | 0 | 0.001808 | 0.001808 | 0.01581 | yes |
| S5 | geometric: max \|Panjer − Pólya–Aeppli closed form\| | 0 | 1.39e-16 | 1.39e-16 | 1e-12 | yes |
| S5 | geometric: TV(empirical, Pólya–Aeppli) | 0 | 0.006882 | 0.006882 | 0.02093 | yes |
| S5 | logarithmic: max \|Panjer − negative binomial\| | 0 | 1.25e-16 | 1.25e-16 | 1e-12 | yes |
| S5 | logarithmic: max \|FFT − Panjer\| | 0 | 4.16e-17 | 4.16e-17 | 1e-12 | yes |
| S5 | logarithmic: TV(empirical, negative binomial) | 0 | 0.005371 | 0.005371 | 0.01689 | yes |
| S5 | rademacher: max \|FFT (marks −1, +1 on a circle) − Skellam\| | 0 | 1.11e-16 | 1.11e-16 | 1e-12 | yes |
| S5 | rademacher: TV(empirical, Skellam) | 0 | 0.004391 | 0.004391 | 0.01237 | yes |
| S5 | degenerate: TV(empirical Y/α, Poisson(λ)) | 0 | 0.001996 | 0.001996 | 0.01198 | yes |
| S5 | gamma: P(Y = 0) = e^−λ (atom of the Tweedie law) | 0.01832 | 0.01809 | 0.01232 (rel.) | 0.1158 | yes |
| S5 | gamma: KS(empirical, Tweedie series) | 0 | 0.001928 | 0.001928 | 0.007152 | yes |
| S5 | gamma: Tweedie power p = (k + 2)/(k + 1) | 1.5 | 1.5 | 0 | 1e-12 | yes |
| S5 | gaussian: KS(empirical, Poisson mixture of Gaussians) | 0 | 0.002997 | 0.002997 | 0.008052 | yes |
| S6 | gamma-mixed Poisson: E N = m | 20 | 19.98 | 0.000797 (rel.) | 0.007906 | yes |
| S6 | gamma-mixed Poisson: Var N = m + m²/L | 100 | 100.1 | 0.000843 (rel.) | 0.02833 | yes |
| S6 | gamma-mixed Poisson: TV(empirical, NB(L, L/(L + m))) | 0 | 0.01018 | 0.01018 | 0.02677 | yes |
| S6 | LGCP: E λ = exp(μ + σ²/2) | 2.394 | 2.349 | 0.01903 (rel.) | 0.06031 | yes |
| S6 | LGCP: Var N(pixel) = Eλ + Var λ | 4.879 | 4.718 | 0.03307 (rel.) | 0.1429 | yes |
| S6 | LGCP: pair correlation g(4) = exp(σ² C(4)) | 1.324 | 1.272 | 0.03916 (rel.) | 0.1237 | yes |
| S6 | LGCP: Fano factor of 8×8 windows | 48.56 | 46.35 | 0.04551 (rel.) | 0.216 | yes |
| S6 | compound Cox: E Y = EΛ E D | 10 | 10 | 0.000292 (rel.) | 0.009682 | yes |
| S6 | compound Cox: Var Y = EΛ E D² + VarΛ (E D)² | 37.5 | 37.31 | 0.00513 (rel.) | 0.1073 | yes |
| S7 | E X = λ E[D] Σ h dt | 2.5 | 2.528 | 0.01107 (rel.) | 0.05196 | yes |
| S7 | Var X = λ E[D²] Σ h² dt | 1.875 | 1.932 | 0.03039 (rel.) | 0.1789 | yes |
| S7 | bin-averaged kernel: Σ h dt = ∫ h = τ, so E X = λ E[D] τ | 2.5 | 2.5 | 6.14e-06 (rel.) | 0.0001 | yes |
| S7 | bin-averaged kernel: Var X = λ E[D²] τ/2 to O(dt²/τ²) | 1.875 | 1.875 | 3.33e-05 (rel.) | 0.001 | yes |
| S7 | autocorrelation at lag τ = 0.5 (theory e^−1 for the continuous kernel) | 0.3679 | 0.3837 | 0.01577 | 0.1265 | yes |
| S7 | skewness κ3/κ2^1.5 at λ = 5 (Gaussian limit as λ grows) | 0.9737 | 0.9252 | 0.04974 (rel.) | 0.25 | yes |
| S7 | PSF shot noise: E y = h * x | 50 | 49.97 | 0.00059 (rel.) | 0.001768 | yes |
| S7 | PSF shot noise: Var y = Σh² x | 8.376 | 8.339 | 0.004413 (rel.) | 0.03024 | yes |
| S7 | PSF shot noise: correlation of neighbours = (h ⋆ h)(1)/Σh² | 0.5816 | 0.582 | 0.000413 | 0.03 | yes |
| S8 | jumps > ε form a CPP of rate a E1(b ε) | 12.66 | 12.71 | 0.003903 (rel.) | 0.02222 | yes |
| S8 | Γ(1) from the CPP of jumps > ε: mean a/b | 2 | 1.996 | 0.002008 (rel.) | 0.0559 | yes |
| S8 | Γ(1) from the CPP of jumps > ε: variance a/b² | 2 | 1.923 | 0.0387 (rel.) | 0.1768 | yes |
| S8 | KS(Γ(1), Gamma(a t, b)) | 0 | 0.01218 | 0.01218 | 0.03526 | yes |
| S8 | DP(1) by normalised gamma: E Σw² = 1/(1 + α) | 0.5 | 0.5039 | 0.00788 (rel.) | 0.03784 | yes |
| S8 | DP(1) by stick breaking: E Σw² = 1/(1 + α) | 0.5 | 0.5032 | 0.006332 (rel.) | 0.03819 | yes |
| S8 | DP(1) by normalised gamma: E max w = Golomb–Dickman | 0.6243 | 0.6282 | 0.006154 (rel.) | 0.0283 | yes |
| S8 | DP(1) by stick breaking: E max w = Golomb–Dickman | 0.6243 | 0.6261 | 0.002839 (rel.) | 0.02864 | yes |
| S8 | weak limit Dir(γ/K): E Σβ² = (γ/K + 1)/(γ + 1), K = 12 | 0.5417 | 0.5417 | 9.26e-05 (rel.) | 0.03443 | yes |
| S8 | CRP: E clusters after 100 customers = Σ α/(α + i) | 5.187 | 5.135 | 0.01016 (rel.) | 0.03264 | yes |
| S9 | Ogata thinning: rate μ/(1 − n) | 2 | 2.007 | 0.003408 (rel.) | 0.02887 | yes |
| S9 | branching: rate μ/(1 − n) | 2 | 2.005 | 0.002608 (rel.) | 0.02887 | yes |
| S9 | Fano factor of N(W), W = 1 | 2.104 | 2.119 | 0.007389 (rel.) | 0.0687 | yes |
| S9 | Fano factor of N(W), W = 16 | 3.812 | 3.907 | 0.02489 (rel.) | 0.4981 | yes |
| S9 | Fano factor limit 1/(1 − n)² | 4 | 4 | 7.5e-07 (rel.) | 0.0001 | yes |
| S9 | Borel cluster size: E C = 1/(1 − n) | 2 | 1.99 | 0.004775 (rel.) | 0.01581 | yes |
| S9 | Borel cluster size: Var C = n/(1 − n)³ | 4 | 3.941 | 0.01484 (rel.) | 0.08367 | yes |
| S9 | Borel: TV(empirical, Borel pmf) | 0 | 0.003098 | 0.003098 | 0.009916 | yes |
| S9 | afterpulsing pixel: E y = x | 20 | 19.99 | 0.000327 (rel.) | 0.005051 | yes |
| S9 | afterpulsing pixel: Var y = x/(1 − n)² | 40.82 | 41.09 | 0.006593 (rel.) | 0.02451 | yes |
| S10 | poisson: u(t) → 1/E[d] (t = 60) | 0.25 | 0.25 | 7.77e-16 | 0.002 | yes |
| S10 | poisson: segment-count law sums to 1 | 1 | 1 | 1.78e-15 | 1e-09 | yes |
| S10 | poisson: E segments on 60 bins (exact law vs simulation) | 15.47 | 15.48 | 0.000663 (rel.) | 0.01001 | yes |
| S10 | poisson: max \|boundary frequency − u(t)\| | 0 | 0.0169 | 0.0169 | 0.04564 | yes |
| S10 | negbin: u(t) → 1/E[d] (t = 60) | 0.25 | 0.25 | 5e-16 | 0.002 | yes |
| S10 | negbin: segment-count law sums to 1 | 1 | 1 | 1.33e-15 | 1e-09 | yes |
| S10 | negbin: E segments on 60 bins (exact law vs simulation) | 15.54 | 15.47 | 0.004123 (rel.) | 0.01308 | yes |
| S10 | negbin: max \|boundary frequency − u(t)\| | 0 | 0.02033 | 0.02033 | 0.04564 | yes |
| S10 | geometric: u(t) → 1/E[d] (t = 60) | 0.25 | 0.25 | 1.67e-16 | 0.002 | yes |
| S10 | geometric: segment-count law sums to 1 | 1 | 1 | 2e-15 | 1e-09 | yes |
| S10 | geometric: E segments on 60 bins (exact law vs simulation) | 15.75 | 15.75 | 0.000127 (rel.) | 0.01928 | yes |
| S10 | geometric: max \|boundary frequency − u(t)\| | 0 | 0.015 | 0.015 | 0.04564 | yes |
| S10 | geometric: max_d \|h(d) − 1/(1 + λ)\|, d ≤ 30 (memoryless) | 0 | 0 | 0 | 1e-12 | yes |
| S10 | poisson: hazard h(1) = P(d = 1) = e^−λ | 0.04979 | 0.04979 | 0 (rel.) | 1e-12 | yes |
| S10 | poisson: Var d (variance of the step) | 3 | 3 | 1.18e-15 (rel.) | 1e-09 | yes |
| S10 | negbin: Var d (variance of the step) | 5.25 | 5.25 | 6.77e-16 (rel.) | 1e-09 | yes |
| S10 | geometric: Var d (variance of the step) | 12 | 12 | 2.96e-16 (rel.) | 1e-09 | yes |
| S11 | poisson: E y = x (x = 50) | 50 | 50.01 | 0.000278 (rel.) | 0.001897 | yes |
| S11 | poisson: Var y = V(x) (x = 50) | 50 | 49.64 | 0.007187 (rel.) | 0.04 | yes |
| S11 | poisson: Var f(y) of the matched transform (x = 50) | 1 | 0.9927 | 0.007283 (rel.) | 0.06 | yes |
| S11 | poisson: inverse(E f(y)) = x (x = 50) | 50 | 50.03 | 0.000615 (rel.) | 0.02 | yes |
| S11 | poisson_gaussian: E y = x (x = 50) | 50 | 50 | 3.81e-05 (rel.) | 0.00218 | yes |
| S11 | poisson_gaussian: Var y = V(x) (x = 50) | 66 | 66.12 | 0.001813 (rel.) | 0.04 | yes |
| S11 | poisson_gaussian: Var f(y) of the matched transform (x = 50) | 1 | 1.004 | 0.003657 (rel.) | 0.06 | yes |
| S11 | poisson_gaussian: inverse(E f(y)) = x (x = 50) | 50 | 50.01 | 0.00022 (rel.) | 0.02 | yes |
| S11 | emccd: E y = x (x = 50) | 50 | 50.01 | 0.000243 (rel.) | 0.002683 | yes |
| S11 | emccd: Var y = V(x) (x = 50) | 100 | 100.2 | 0.002217 (rel.) | 0.04 | yes |
| S11 | emccd: Var f(y) of the matched transform (x = 50) | 1 | 0.9916 | 0.008351 (rel.) | 0.06 | yes |
| S11 | emccd: inverse(E f(y)) = x (x = 50) | 50 | 50.05 | 0.001031 (rel.) | 0.02 | yes |
| S11 | negbin: E y = x (x = 50) | 50 | 50.02 | 0.0005 (rel.) | 0.002683 | yes |
| S11 | negbin: Var y = V(x) (x = 50) | 100 | 99.84 | 0.001552 (rel.) | 0.04 | yes |
| S11 | negbin: Var f(y) of the matched transform (x = 50) | 1 | 0.9975 | 0.002516 (rel.) | 0.06 | yes |
| S11 | negbin: inverse(E f(y)) = x (x = 50) | 50 | 50.03 | 0.000564 (rel.) | 0.02 | yes |
| S11 | afterpulse: E y = x (x = 50) | 50 | 50.02 | 0.000397 (rel.) | 0.002711 | yes |
| S11 | afterpulse: Var y = V(x) (x = 50) | 102 | 102.2 | 0.001763 (rel.) | 0.04 | yes |
| S11 | afterpulse: Var f(y) of the matched transform (x = 50) | 1 | 0.989 | 0.01099 (rel.) | 0.06 | yes |
| S11 | afterpulse: inverse(E f(y)) = x (x = 50) | 50 | 50.06 | 0.00123 (rel.) | 0.02 | yes |
| S11 | correlated_shot: E y = x (x = 50) | 50 | 49.96 | 0.000776 (rel.) | 0.003797 | yes |
| S11 | correlated_shot: Var y = V(x) (x = 50) | 33.5 | 33.45 | 0.001657 (rel.) | 0.03247 | yes |
<!-- END:poisson_checks -->

</details>

## 10.15 Reproducing this chapter

```bash
python -m pytest python/tests/test_poisson_family.py -q        # one smoke test per scenario, the two studies
python python/scripts/run_poisson.py scenarios                  # results/poisson/scenarios.csv (10 s)
python python/scripts/run_synthetic.py e05-durations            # results/synthetic/e05_step_laws.csv
python python/scripts/run_poisson.py filter --jobs 2            # results/poisson/durations_filter.csv (needs T91, Set5, Set14)
python python/scripts/run_poisson.py noise                      # results/poisson/noise_family*.csv (needs Set5, Set14)
python python/scripts/figures_poisson.py                        # docs/figures/poisson/*.png
python python/scripts/make_diagrams.py poisson_family           # docs/diagrams/poisson_family.png
python python/scripts/make_tables.py                            # the tables of this chapter and of the README
```

```python
import numpy as np
from dwt_hdpcpp.poisson import compound as cp, scenarios

rng = np.random.default_rng(0)
y = cp.cpp_values(4.0, cp.logarithmic(0.6), 100000, rng)          # CPP with logarithmic marks
law = cp.negbin_from_logarithmic(4.0, 0.6)                          # = negative binomial
print(y.mean(), law.mean(), y.var(), law.var())
res = scenarios.s9_hawkes(1.0)                                     # any scenario: checks and figure data
print(all(c.ok for c in res.checks))
```

## References

* J. F. C. Kingman, *Poisson Processes*, Oxford University Press (1992). [doi:10.1093/oso/9780198536932.001.0001](https://doi.org/10.1093/oso/9780198536932.001.0001)
* D. J. Daley, D. Vere-Jones, *An Introduction to the Theory of Point Processes*, Vol. I, 2nd ed., Springer (2003). [doi:10.1007/b97277](https://doi.org/10.1007/b97277)
* P. A. W. Lewis, G. S. Shedler, "Simulation of nonhomogeneous Poisson processes by thinning", *Naval Res. Logist. Q.* 26 (1979). [doi:10.1002/nav.3800260304](https://doi.org/10.1002/nav.3800260304)
* E. N. Brown, R. Barbieri, V. Ventura, R. E. Kass, L. M. Frank, "The time-rescaling theorem and its application to neural spike train data analysis", *Neural Comput.* 14 (2002). [doi:10.1162/08997660252741149](https://doi.org/10.1162/08997660252741149)
* H. H. Panjer, "Recursive evaluation of a family of compound distributions", *ASTIN Bull.* 12 (1981). [doi:10.1017/S0515036100006796](https://doi.org/10.1017/S0515036100006796)
* B. Jørgensen, "Exponential dispersion models", *J. R. Stat. Soc. B* 49 (1987). [doi:10.1111/j.2517-6161.1987.tb01685.x](https://doi.org/10.1111/j.2517-6161.1987.tb01685.x)
* M. H. Quenouille, "A relation between the logarithmic, Poisson, and negative binomial series", *Biometrics* 5 (1949). [doi:10.2307/3001917](https://doi.org/10.2307/3001917)
* J. G. Skellam, "The frequency distribution of the difference between two Poisson variates belonging to different populations", *J. R. Stat. Soc.* 109 (1946). [doi:10.2307/2981372](https://doi.org/10.2307/2981372)
* D. R. Cox, "Some statistical methods connected with series of events", *J. R. Stat. Soc. B* 17 (1955). [doi:10.1111/j.2517-6161.1955.tb00188.x](https://doi.org/10.1111/j.2517-6161.1955.tb00188.x)
* J. Møller, A. R. Syversveen, R. P. Waagepetersen, "Log Gaussian Cox processes", *Scand. J. Stat.* 25 (1998). [doi:10.1111/1467-9469.00115](https://doi.org/10.1111/1467-9469.00115)
* S. O. Rice, "Mathematical analysis of random noise", *Bell Syst. Tech. J.* 23 (1944). [doi:10.1002/j.1538-7305.1944.tb00874.x](https://doi.org/10.1002/j.1538-7305.1944.tb00874.x)
* T. S. Ferguson, M. J. Klass, "A representation of independent increment processes without Gaussian components", *Ann. Math. Stat.* 43 (1972). [doi:10.1214/aoms/1177692395](https://doi.org/10.1214/aoms/1177692395)
* T. S. Ferguson, "A Bayesian analysis of some nonparametric problems", *Ann. Stat.* 1 (1973). [doi:10.1214/aos/1176342360](https://doi.org/10.1214/aos/1176342360)
* J. Sethuraman, "A constructive definition of Dirichlet priors", *Stat. Sin.* 4 (1994).
* J. F. C. Kingman, "Random discrete distributions", *J. R. Stat. Soc. B* 37 (1975). [doi:10.1111/j.2517-6161.1975.tb01024.x](https://doi.org/10.1111/j.2517-6161.1975.tb01024.x)
* L. A. Shepp, S. P. Lloyd, "Ordered cycle lengths in a random permutation", *Trans. Amer. Math. Soc.* 121 (1966). [doi:10.1090/S0002-9947-1966-0195117-8](https://doi.org/10.1090/S0002-9947-1966-0195117-8)
* Y. W. Teh, M. I. Jordan, M. J. Beal, D. M. Blei, "Hierarchical Dirichlet processes", *J. Amer. Stat. Assoc.* 101 (2006). [doi:10.1198/016214506000000302](https://doi.org/10.1198/016214506000000302)
* A. G. Hawkes, "Spectra of some self-exciting and mutually exciting point processes", *Biometrika* 58 (1971). [doi:10.1093/biomet/58.1.83](https://doi.org/10.1093/biomet/58.1.83)
* Y. Ogata, "On Lewis' simulation method for point processes", *IEEE Trans. Inf. Theory* 27 (1981). [doi:10.1109/TIT.1981.1056305](https://doi.org/10.1109/TIT.1981.1056305)
* M. J. Johnson, A. S. Willsky, "Bayesian nonparametric hidden semi-Markov models", *J. Mach. Learn. Res.* 14 (2013). [arXiv:1203.1365](https://arxiv.org/abs/1203.1365)
* F. J. Anscombe, "The transformation of Poisson, binomial and negative-binomial data", *Biometrika* 35 (1948). [doi:10.1093/biomet/35.3-4.246](https://doi.org/10.1093/biomet/35.3-4.246)
* M. Mäkitalo, A. Foi, "Optimal inversion of the Anscombe transformation in low-count Poisson image denoising", *IEEE Trans. Image Process.* 20 (2011). [doi:10.1109/TIP.2010.2056693](https://doi.org/10.1109/TIP.2010.2056693)
* M. Mäkitalo, A. Foi, "Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise", *IEEE Trans. Image Process.* 22 (2013). [doi:10.1109/TIP.2012.2202675](https://doi.org/10.1109/TIP.2012.2202675)
* M. Hirsch, R. J. Wareham, M. L. Martin-Fernandez, M. P. Hobson, D. J. Rolfe, "A stochastic model for electron multiplication charge-coupled devices – from theory to practice", *PLoS ONE* 8 (2013). [doi:10.1371/journal.pone.0053671](https://doi.org/10.1371/journal.pone.0053671)
