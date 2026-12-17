# 6. The compound Poisson process

The compound Poisson process (CPP) appears twice in the method: as the prior that places the
clusters of the wavelet coefficients along the frequency axis (the intra-scale phase), and as the
model of image formation behind the Poisson noise that the method removes. This chapter builds it
up from its definition, with the numbers that the code and the tests use.
[Chapter 10](10_poisson_family.md) extends it to the whole Poisson family — from the homogeneous
Poisson process through the inhomogeneous, spatial, mixed, Cox, shot-noise, Lévy and Hawkes processes
to the renewal steps of the segmentation — with a scenario, a figure and a smoke test for every
variant, the negative-binomial step law that connects the HDP-HMM and the HDP-CPP, and six noise
models of the family through the up-scaling.

## 6.1 Definition

A **counting Poisson process** $`N(t)`$ with rate $`\lambda`$ counts events whose inter-arrival times
are independent exponential variables with mean $`1/\lambda`$; $`N(t) \sim \mathrm{Poisson}(\lambda t)`$.
A **compound Poisson process** attaches an independent, identically distributed amount $`D_i`$ (the
*mark*) to every event and accumulates the marks:

```math
Y(t) = \sum_{i=1}^{N(t)} D_i .
```

Its paths are piecewise constant: flat between events, with a jump $`D_i`$ at event $`i`$
(figure, panel a: three paths with rate 0.6 and $`D \sim \mathcal N(0.3, 1)`$). The article writes
it as $`\mathrm{CPP}: Y(n) = \sum_{i=1}^{N(n)} D_i`$ with Gaussian marks, "the mean of clusters".

![The compound Poisson process](figures/fig03_compound_poisson_process.png)

## 6.2 Moments and law

Conditioning on $`N(t) = n`$ and using the independence of the marks,

```math
\mathbb E[Y(t)] = \lambda t\,\mathbb E[D],\qquad
\mathrm{Var}[Y(t)] = \lambda t\,\mathbb E[D^2],\qquad
\varphi_{Y(t)}(u) = \exp\!\big(\lambda t\,(\varphi_D(u) - 1)\big),
```

and for Gaussian marks $`D \sim \mathcal N(\mu_D, \sigma_D^2)`$ the law is a Poisson mixture of Gaussians,

```math
p\big(Y(t) = y\big) = \sum_{n \ge 0} \frac{(\lambda t)^n e^{-\lambda t}}{n!}\ \mathcal N\big(y;\ n\mu_D,\ n\sigma_D^2\big)
\quad(n = 0:\ \text{a point mass at } 0).
```

The variance-to-mean ratio $`\mathbb E[D^2]/\mathbb E[D]`$ — the *dispersion* — is what matters for
noise: with $`D \equiv \alpha`$ it is $`\alpha`$ (scaled Poisson noise), and Gaussian spread of the marks adds
$`\sigma_D^2/\alpha`$.

## 6.3 Along the coefficients: Poisson steps

On the frequency axis of the filter the "time" is discrete — the index of the coefficient ("events
that unfold across a span of time (reflected in the distance of coefficients) and exhibit a varying
number of occurrences", Sect. 2). The discrete renewal process whose steps are

```math
d = 1 + \mathrm{Poisson}(\lambda),\qquad \mathbb E[d] = 1 + \lambda,\qquad \mathrm{Var}[d] = \lambda ,
```

places the cluster boundaries: every segment covers at least one coefficient, and its length is
Poisson-distributed around $`1 + \lambda`$. The marks are the jumps between the Gaussian values of
consecutive clusters. Panel b shows profiles drawn from this prior on the eight bins of the ×2
filter: runs of tied coefficients with Gaussian jumps between them — the shape of the article's
Fig. 3c, where the central coefficients share one value.

**Poisson against geometric steps.** If the steps were geometric with the same mean,
$`P(d) = p(1-p)^{d-1}`$ with $`p = 1/(1+\lambda)`$, the process would be memoryless: at every coefficient
the current cluster continues with probability $`1 - p`$, which is a hidden Markov chain with
self-transition probability $`\lambda/(1+\lambda)`$ — the HDP-HMM of the earlier article [3]. Panel c
compares the two: the geometric law always puts its largest mass on $`d = 1`$ and has a long tail;
the Poisson law has a mode near $`1 + \lambda`$ and a light tail. With $`\lambda = 3`$ the probability
of a one-coefficient segment is 0.05 under the Poisson law and 0.25 under the geometric one. The
CPP therefore expresses "clusters of a typical width" rather than "clusters that may end at any
coefficient", and its rate $`\lambda_k`$ is learned per cluster ("Update λ rate of CPP", Fig. 2).

## 6.4 The CPP as a prior over tied coefficients

Combining the Poisson steps with the hierarchical Dirichlet process over cluster states gives the
generative model of Sect. 2.6:

```math
z^{(i+1)} \mid z^{(i)} = k \sim \pi_k\ (\pi_{kk} = 0),\qquad
d_i \mid z^{(i)} = k \sim 1 + \mathrm{Poisson}(\lambda_k),\qquad
y_{jt} \mid z_t = k \sim \mathcal N(\mu_k, \sigma_k^2/w_{jt}),
```

so that the coefficient profile $`t \mapsto \mu_{z_t}`$ is a compound Poisson path. Three properties
follow and are used by the sampler:

* **exact block updates.** The likelihood of a segment depends only on its start, length and state,
  so the posterior over all segmentations is computed by the backward recursion of Sect. 2.7 in
  $`O(T^2K + TK^2)`$ — the segmentation is sampled as one block, not coefficient by coefficient;
* **conjugate rates.** Given the segments, $`\lambda_k \sim \mathrm{Ga}\big(a + \sum_i (d_i - 1),\ b + n_k\big)`$;
* **censoring.** The last segment may continue past the last free bin; its likelihood uses the
  survival function $`P(d \ge d_\mathrm{obs}) = P(\mathrm{Poisson}(\lambda) \ge d_\mathrm{obs} - 1)`$, the
  regularised lower incomplete gamma function $`P(d_\mathrm{obs} - 1, \lambda)`$.

The tests check the backward messages against the brute-force sum over all paths, both for Poisson
and for geometric steps, and check that geometric steps reproduce the forward algorithm of the
equivalent HMM (`python/tests/test_hdpcpp.py`, `matlab/tests/smoke_test.m`).

## 6.5 What the learned CPP looks like

The learned profiles of the bundled models (`models/filter_learning_*.npz`;
[figure 4](figures/fig04_filter_learning.png), [figure 6](figures/fig06_sampler_diagnostics.png)):

* **x2, ideal degradation**: six segments; the stop-band bins 6 and 7 (6π/8, 7π/8) share one
  cluster (boundary probability 0.002 between them), and each pass-band and transition bin (1–5)
  is a segment of its own. The CPP rate of the shared stop-band cluster is the largest of the
  occupied clusters.
* **x2, bicubic degradation**: seven segments — every free bin is its own cluster, because the
  learned filter has a different value at every bin (it rises to 1.32 at 3π/8 to undo the bicubic
  blur).
* **x3** (both degradations): the five free stop-band bins 6, 7, 9, 10 and 11 (bin 8 is the fixed
  alias zero) share one cluster around zero (boundary probabilities 0.002–0.057); bins 1–5, the
  pass band and the transition, are resolved bin by bin.

The CPP thus ties coefficients exactly where the data allow it — the stop band — and leaves the
transition band, which decides the PSNR, at full resolution.

## 6.6 The CPP as a model of image formation: Poisson noise

"Poisson noise is a result of nonlinear responses in image recording and detection, leading to a
regionally specific impact on the image. When this type of noise is present, brighter regions tend
to exhibit higher noise levels than darker regions" (Sect. 2). A detector pixel whose mean value is
$`x`$ collects $`N \sim \mathrm{Poisson}(x/\alpha)`$ events, each worth a Gaussian amount
$`D_i \sim \mathcal N(\alpha, \sigma_D^2)`$, and adds read-out noise:

```math
y = \sum_{i=1}^{N} D_i + n_r,\qquad \mathbb E[y] = x,\qquad \mathrm{Var}[y] = (\alpha + \sigma_D^2/\alpha)\,x + \sigma_r^2 .
```

`degradation.compound_poisson_noise` draws exactly this; `test_compound_poisson_moments` checks
mean and variance on 200,000 draws ($`\alpha = 2`$, $`\sigma_D = 1`$, $`\sigma_r = 3`$: variance
$`100 \cdot 2.5 + 9 = 259`$ at $`x = 100`$, measured within 3 %). The method removes this noise in the
learned wavelet domain (Sect. 2.11): the generalised Anscombe transform with the dispersion
$`a = \alpha + \sigma_D^2/\alpha`$ makes it approximately unit Gaussian (variance within 6 % of 1 from
10 events per pixel on, `test_gat_stabilises_and_inverts`), the two-state model of Eq. (2) separates
small (red) from large (blue) coefficients in every sub-band, and the exact unbiased inverse returns
to the grey-level scale. [Sect. 5.9](05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter) measures the effect on Set5 and Set14.

## 6.7 Summary

| Role | Index | Events | Marks | Learned |
|---|---|---|---|---|
| prior of tied coefficients (intra-scale) | frequency bin of the filter | cluster boundaries, steps $`1 + \mathrm{Poisson}(\lambda_k)`$ | jumps between Gaussian cluster values | $`\lambda_k`$, $`\mu_k`$, $`\sigma_k`$, segmentation |
| image formation (noise) | pixel exposure | detected events, $`\mathrm{Poisson}(x/\alpha)`$ | Gaussian gains $`\mathcal N(\alpha, \sigma_D^2)`$ | — (the dispersion is an input) |

Other step laws (negative binomial, with a learned shape), other mark laws (gamma, geometric,
logarithmic, ±1) and other noise models (mixed Poisson, afterpulsing, filtered shot noise) are in
[chapter 10](10_poisson_family.md).
