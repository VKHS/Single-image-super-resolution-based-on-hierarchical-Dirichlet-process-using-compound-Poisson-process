# 11. The mathematics of the method

[Chapter 2](02_methodology.md) says what the method computes; [chapter 10](10_poisson_family.md) shows
the Poisson family it is built from. This chapter proves what can be proved about it. Every block of
the method gets a theorem with its proof, a function in
[`dwt_hdpcpp.theory`](../python/dwt_hdpcpp/theory) that evaluates it, and an experiment on
**synthetic data** — images and sequences whose law is known, tagged as such — that checks it
([chapter 12](12_synthetic_data.md)).

| | Result | Block of the method | Code | Checked in |
|---|---|---|---|---|
| [T1](#111-the-poisson-limit) | Poisson limit with an error bound | photon counts, rare events | `laws.poisson_limit` | E1 |
| [T2](#112-the-laplace-functional) | Laplace functional: superposition, marking, Campbell | the CPP itself | `poisson.*` | chapter 10 |
| [T3](#113-decompounding) | marks from the law of the sum, with standard errors | identifying the noise | `laws.decompound` | E1 |
| [T4](#114-tilting-and-tails) | tilting; tails | outliers of the noise | `laws.tilt`, `laws.tail` | E1 |
| [T5](#115-the-normal-limit) | normal limit and its error | when noise is Gaussian | `laws.normal_error` | E1 |
| [T6](#116-the-transform-matched-to-the-marks) | offset of the square root matched to the marks | noise removal | `stabilise.MatchedVST` | E2 |
| [T7](#117-why-wavelet-coefficients-have-two-states) | wavelet coefficients of a CPP have an atom at 0 | the two states of Eq. (2) | `prior.haar_cpp` | E1 |
| [T8](#118-the-covariance-of-the-prior) | covariance of the CPP prior | the coefficients along frequency | `prior.mosaic_correlation` | E4 |
| [T9](#119-what-the-steps-can-tell) | marginal step law, information per step | Poisson against geometric steps | `prior.marginal_step` | E5 |
| [T10](#1110-the-exact-posterior-of-a-path) | posterior of a path in closed form | reference for the sampler | `exact.posterior` | E3 |
| [T11](#1111-an-exact-sweep) | a sweep that leaves the posterior invariant | blocked Gibbs sampling | `hdpcpp`, `native` | E3 |
| [T12](#1112-the-price-of-a-boundary) | the price of a segment boundary | number of clusters | `detect` | E4 |
| [T13](#1113-the-transform-is-diagonal) | zero padding, bicubic and DCT are diagonal up to folding | 2D-DWT, up-scaling | `risk.folding` | E6 |
| [T14](#1114-exact-risk-and-the-best-filter) | exact risk of every linear up-scaler; the best filter | learned filter | `risk.risk`, `risk.optimal_filter` | E6 |
| [T15](#1115-sufficient-statistics-and-the-learning-curve) | sufficient statistics; learning curve; what the weights of the pairs mean | image bank | `risk.pair_statistics` | E7 |
| [T16](#1116-what-the-detail-path-can-gain) | no detail path can gain on Gaussian fields | inter-scale HDP | `risk.lmmse_risk` | E8 |
| [P17](#1117-the-noise-of-one-image) | blind noise estimate and its bound | noise removal | `noise.estimate_noise` | E9 |
| [T18](#1118-the-truncation-of-the-dirichlet-process) | distance between the weak limit and the Dirichlet process | the 12 atoms | `prior.truncation` | E3 |
| [T19](#1119-self-validation-across-scales) | when self-validation is right, what a blur does to it, two corrections | gains ρ of the detail bands | `scales.gains`, `Model.calibrate` | E11 |
| [P20](#1120-the-tight-frame-next-to-the-learned-bank) | the tight frame closest to a filter bank | noise removal | `dwt.tight_bank` | [Sect. 5.9](05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter) |

*Notation.* $`\mathrm{Ga}(a, b)`$ has rate $`b`$; $`(x)^{(n)} = x(x+1)\cdots(x+n-1)`$; $`\kappa_m`$ is the
$`m`$-th cumulant; $`d_{TV}`$ the total variation distance; $`[z^s]\,G`$ the coefficient of $`z^s`$ in $`G(z)`$;
$`(x)_+ = \max(x, 0)`$; $`H_n = \sum_{j \le n} 1/j`$.

---

# Part I — the compound Poisson process

## 11.1 The Poisson limit

A detector pixel counts many possible events, each unlikely. That is why its count is Poisson, and the
error can be bounded.

**Theorem 1.** *Let $`X_1, \dots, X_n`$ be independent Bernoulli variables with means $`p_i`$, $`W = \sum X_i`$
and $`\lambda = \sum p_i`$. Then*

```math
d_{TV}\big(W, \mathrm{Poisson}(\lambda)\big) \;\le\; \frac{1 - e^{-\lambda}}{\lambda} \sum_{i=1}^{n} p_i^2 \;\le\; \sum_{i=1}^{n} p_i^2 .
```

*Proof.* *The weaker bound, by coupling (Le Cam, 1960).* A Bernoulli($`p`$) and a Poisson($`p`$) variable
differ in total variation by $`p - p e^{-p} \le p^2`$: at 0 the Poisson mass $`e^{-p} \ge 1 - p`$ is the
larger one, at 1 the Bernoulli mass is, and beyond 1 only the Poisson law has mass. Couple each $`X_i`$ with
$`Y_i \sim \mathrm{Poisson}(p_i)`$ so that $`P(X_i \ne Y_i) \le p_i^2`$. Then $`\sum Y_i \sim \mathrm{Poisson}(\lambda)`$
and $`P(W \ne \sum Y_i) \le \sum p_i^2`$.

*The factor, by the Stein–Chen method (Barbour and Hall, 1984).* For $`A \subset \mathbb N`$ let $`g`$ solve
$`\lambda g(k+1) - k g(k) = 1_A(k) - P(\mathrm{Poisson}(\lambda) \in A)`$; its increments satisfy
$`|g(k+1) - g(k)| \le (1 - e^{-\lambda})/\lambda`$. With $`W_i = W - X_i`$, independence gives
$`\mathbb E[X_i g(W)] = p_i \mathbb E[g(W_i + 1)]`$, so

```math
P(W \in A) - P(\mathrm{Poisson}(\lambda) \in A) = \mathbb E[\lambda g(W+1) - W g(W)]
= \sum_i p_i\, \mathbb E[g(W+1) - g(W_i+1)] = \sum_i p_i^2\, \mathbb E[g(W_i+2) - g(W_i+1)],
```

because $`W`$ and $`W_i`$ differ only when $`X_i = 1`$. Bound the increments. ∎

The bound is within a constant of the truth: Barbour and Hall also show that the distance is at least
$`\tfrac1{32}\min(1, \lambda^{-1})\sum p_i^2`$.

## 11.2 The Laplace functional

**Theorem 2.** *Let $`\Pi`$ be a Poisson process on $`E`$ with a σ-finite mean measure $`\Lambda`$. For every
measurable $`f \ge 0`$*

```math
\mathbb E \exp\Big(-\sum_{x \in \Pi} f(x)\Big) = \exp\Big(-\int_E \big(1 - e^{-f(x)}\big)\,\Lambda(dx)\Big),
```

*and this functional determines the law of $`\Pi`$.*

*Proof.* If $`\Lambda(E) = L < \infty`$, the number of points is Poisson($`L`$) and, given it, the points are
independent with law $`\Lambda/L`$. The left side is
$`\sum_n e^{-L} \tfrac{L^n}{n!} \big(\tfrac1L\int e^{-f} d\Lambda\big)^n = \exp(-L + \int e^{-f}d\Lambda)`$. For a
σ-finite measure take sets $`E_n \uparrow E`$ of finite measure; both sides converge monotonically. With
$`f = \sum_i t_i 1_{A_i}`$ the functional is the joint Laplace transform of the counts in $`A_1, A_2, \dots`$, which
determines the process. ∎

Everything that chapter 10 uses follows by inserting a function:

* **superposition** — independent processes multiply their functionals, so the measures add;
* **marking** — give each point $`x`$ an independent mark with law $`K(x, \cdot)`$. Conditioning on $`\Pi`$ replaces
  $`e^{-f(x)}`$ by $`\int e^{-f(x, m)}K(x, dm)`$; the result is the functional of a Poisson process on
  $`E \times M`$ with measure $`\Lambda(dx)K(x, dm)`$. **Thinning** is marking with $`\{0, 1\}`$: kept and removed points
  live on disjoint sets of a Poisson process, so they are independent;
* **Campbell's theorem** — for $`S = \sum_i D_i\, h(x_i)`$ with independent marks $`D_i`$ (analytic continuation
  $`f \to -iu\,d\,h`$)

```math
\log \mathbb E\, e^{iuS} = \int \big(\varphi_D(u\, h(x)) - 1\big)\,\Lambda(dx),\qquad
\kappa_m(S) = \mathbb E[D^m] \int h(x)^m\, \Lambda(dx);
```

* the **compound Poisson process** is $`h = 1`$ on a set of measure $`\lambda`$:
  $`\log \mathbb E e^{iuY} = \lambda(\varphi_D(u) - 1)`$ and $`\kappa_m = \lambda\, \mathbb E[D^m]`$. Splitting $`\lambda`$ into $`n`$ equal
  parts shows that it is infinitely divisible.

## 11.3 Decompounding

Can the marks be recovered from the sum? For noise this asks which detector made an image; the law of
the counts of a flat field is all one can observe.

**Theorem 3.** *Let $`Y`$ be compound Poisson with rate $`\lambda`$ and marks with pmf $`f`$ on $`1, 2, \dots`$; let
$`g_s = P(Y = s)`$, $`G(z) = \sum_s g_s z^s`$ and $`h_s = \lambda f_s`$. Then $`\lambda = -\log g_0`$ and*

```math
h_s = \frac{1}{g_0}\Big(g_s - \frac1s \sum_{j=1}^{s-1} j\, h_j\, g_{s-j}\Big),\qquad s = 1, 2, \dots
```

*If $`g`$ is replaced by the frequencies of $`n`$ independent observations, the estimates are asymptotically normal
with*

```math
n\,\mathrm{Var}(\hat\lambda) \to e^{\lambda} - 1,\qquad
n\,\mathrm{Var}(\hat h_s) \to \sum_{j=0}^{s} w_{s-j}^2\, g_j ,\qquad \sum_k w_k z^k = \frac{1}{G(z)} .
```

*Proof.* $`\log G(z) = -\lambda + \sum_s h_s z^s`$. Differentiate: $`z G'(z) = G(z) \sum_s s\, h_s z^s`$, i.e.
$`s\,g_s = \sum_{j=1}^{s} j\, h_j\, g_{s-j}`$ — the Panjer recursion, solved here for the last term.
A perturbation gives $`\delta \log G = \delta G / G`$, hence $`\partial h_s/\partial g_j = w_{s-j}`$ and
$`\partial\lambda/\partial g_0 = -1/g_0`$. The frequencies have covariance
$`(\mathrm{diag}(g) - g g^{\mathsf T})/n`$, so by the delta method
$`n\,\mathrm{Var}(\hat h_s) \to \sum_j w_{s-j}^2 g_j - \big(\sum_j w_{s-j} g_j\big)^2`$, and the last sum is
$`[z^s]\,(1/G)G = 0`$ for $`s \ge 1`$. For $`\hat\lambda`$ the same formula has $`w_0^2 g_0 - 1 = 1/g_0 - 1`$. ∎

Since $`1/G(z) = e^{\lambda}e^{-\lambda F(z)}`$, the errors grow like $`e^{\lambda/2}`$: the marks can be read from **dark**
fields, with about one event per pixel, not from bright ones. In bright fields only the first
cumulants survive, and [Sect. 11.6](#116-the-transform-matched-to-the-marks) shows that three of them
are enough for the noise removal. The estimation problem in general is treated by Buchmann and Grübel (2003).

## 11.4 Tilting and tails

**Theorem 4.** *Let $`M(\theta) = \mathbb E e^{\theta D} < \infty`$ and $`K(\theta) = \lambda(M(\theta) - 1)`$. Under the tilted
measure $`dP_\theta = e^{\theta Y - K(\theta)} dP`$ the variable $`Y`$ is again compound Poisson, with rate
$`\lambda M(\theta)`$ and marks $`e^{\theta d} f(d)/M(\theta)`$. Consequently, for $`K'(\theta) = y > \mathbb E Y`$,*

```math
P(Y \ge y) = \mathbb E_\theta\big[e^{-\theta Y + K(\theta)}\,;\, Y \ge y\big] \le e^{K(\theta) - \theta y} .
```

*Proof.* $`\mathbb E_\theta e^{uY} = e^{K(\theta+u) - K(\theta)} = \exp\big(\lambda M(\theta)\,[M(\theta+u)/M(\theta) - 1]\big)`$, the
transform of the stated law. The identity is the change of measure; on $`\{Y \ge y\}`$ and for $`\theta \ge 0`$ the
weight is at most $`e^{K(\theta) - \theta y}`$, which is smallest where $`K'(\theta) = y`$. ∎

So a compound Poisson tail is simulated by a *different compound Poisson process* in which it is typical: the
weights are bounded by the Chernoff bound, and the relative error stays bounded up to a polynomial factor however
rare the event is. The saddlepoint formula of Lugannani and Rice (1980) with Daniels' (1987) lattice correction
turns the same $`\theta`$ into a closed-form tail; `laws.tail` returns the exact value, the bound, the formula and the
estimate side by side.

## 11.5 The normal limit

**Theorem 5.** *Let $`D`$ have a density component and four moments. As $`\lambda \to \infty`$ the standardised
CPP satisfies*

```math
\sup_x \big|P\big((Y - \kappa_1)/\sqrt{\kappa_2} \le x\big) - \Phi(x)\big|
= \frac{|\kappa_3|}{6\,\kappa_2^{3/2}\sqrt{2\pi}} + O(\lambda^{-1}),\qquad \kappa_m = \lambda\,\mathbb E[D^m].
```

*Proof.* Write $`Y`$ as a sum of $`\lfloor\lambda\rfloor`$ independent CPPs of equal rate in $`[1, 2)`$. Their characteristic
function $`\exp(r(\varphi_D(u) - 1))`$ is bounded away from 1 in modulus for large $`u`$ (Cramér's condition, from the
density component), so the Edgeworth expansion holds uniformly:
$`F(x) = \Phi(x) - \tfrac{\kappa_3}{6\kappa_2^{3/2}}(x^2 - 1)\varphi(x) + O(\lambda^{-1})`$, and
$`\sup_x|(x^2-1)\varphi(x)| = \varphi(0) = 1/\sqrt{2\pi}`$. ∎

The skewness $`\kappa_3/\kappa_2^{3/2}`$ decides: it falls as $`\lambda^{-1/2}`$, and for symmetric marks it is zero and the
limit is reached at the rate $`\lambda^{-1}`$.

---

# Part II — the noise

## 11.6 The transform matched to the marks

The method removes compound Poisson noise after a square-root transform that makes its variance constant. The
generalised Anscombe transform uses the dispersion of the noise. The third moment of the marks also matters.

Let $`Y`$ have mean $`x`$, variance $`a x + \sigma^2`$ and third and fourth cumulants $`a_3 x`$, $`a_4 x`$, where
$`a = \mathbb E D^2/\mathbb E D`$, $`a_m = \mathbb E D^m/\mathbb E D`$, and let

```math
f_c(y) = \frac{2}{\sqrt a}\sqrt{y + \tfrac{\sigma^2}{a} + c}\, .
```

**Theorem 6.** *As $`x \to \infty`$*

```math
\mathrm{Var}\, f_c(Y) = 1 + \Big(\frac{7a}{8} - \frac{a_3}{2a} - c\Big)\frac1x + O(x^{-2}),\qquad
\text{so}\quad \boxed{\,c^{*} = \frac{7a}{8} - \frac{a_3}{2a}\,}
```

*removes the first-order error. The mean satisfies $`\mathbb E f_c(Y) = \tfrac{2}{\sqrt a}\sqrt u\,(1 - \tfrac{a}{8u} + O(u^{-2}))`$
with $`u = x + \sigma^2/a + c`$, and the asymptotically unbiased inverse is
$`x = \tfrac a4 D^2 + \tfrac a4 - c - \tfrac{\sigma^2}{a}`$.*

*Proof.* Let $`Z = Y - x`$, so $`\kappa_2 = ax + \sigma^2 = a(u - c)`$, $`\mathbb E Z^3 = a_3 x`$,
$`\mathbb E Z^4 = 3\kappa_2^2 + a_4 x`$. Expand $`\sqrt{u + Z}`$:

```math
\frac{\mathbb E\sqrt{u+Z}}{\sqrt u} = 1 - \frac{\kappa_2}{8u^2} + \frac{a_3 x}{16u^3} - \frac{15\kappa_2^2}{128u^4} + O(u^{-3})
= 1 - \frac{a}{8u} + \Big(\frac{ac}{8} + \frac{a_3}{16} - \frac{15a^2}{128}\Big)\frac{1}{u^2} + O(u^{-3}).
```

Since $`\mathbb E(u + Z) = u`$ exactly, $`\mathrm{Var}\sqrt{u+Z} = u - (\mathbb E\sqrt{u+Z})^2`$. Squaring the expansion,

```math
\mathrm{Var}\sqrt{u+Z} = \frac a4 - \Big(\frac{a^2}{64} + \frac{ac}{4} + \frac{a_3}{8} - \frac{15a^2}{64}\Big)\frac1u + O(u^{-2})
= \frac a4\Big[1 + \Big(\frac{7a}{8} - \frac{a_3}{2a} - c\Big)\frac1u\Big] + O(u^{-2}),
```

and multiplying by $`4/a`$ gives the variance of $`f_c`$ ($`1/u = 1/x + O(x^{-2})`$). Solving
$`D = \tfrac{2}{\sqrt a}\sqrt u\,(1 - \tfrac a{8u})`$ for $`u`$ gives $`u = \tfrac a4D^2 + \tfrac a4 + O(u^{-1})`$. ∎

At $`c^*`$ the next coefficient is $`(13a^4 - 13a^2a_3 + 5a\,a_4 - 4a_3^2 + 8a_3\sigma^2)/(16a^2)`$, computed by
computer algebra and confirmed numerically; for Poisson counts it is Anscombe's $`1/16`$.

| marks | $`a`$ | $`a_3/a`$ | matched offset $`c^*`$ | generalised Anscombe $`3a/8`$ |
|---|---|---|---|---|
| one size $`\alpha`$ (Poisson) | $`\alpha`$ | $`\alpha`$ | $`3\alpha/8`$ | $`3\alpha/8`$ |
| $`\mathrm{Exp}(g)`$ (EMCCD) | $`2g`$ | $`3g`$ | $`g/4`$ | $`3g/4`$ |
| $`\mathcal N(\alpha, \sigma_D^2)`$ (the article), $`\rho = \sigma_D^2/\alpha^2`$ | $`\alpha(1+\rho)`$ | $`\alpha\frac{1+3\rho}{1+\rho}`$ | $`\alpha\big[\tfrac{7(1+\rho)}{8} - \tfrac{1+3\rho}{2(1+\rho)}\big]`$ | $`\tfrac{3\alpha(1+\rho)}{8}`$ |
| Borel($`n`$) (afterpulses) | $`(1-n)^{-2}`$ | $`\tfrac{1+2n}{(1-n)^2}`$ | $`\tfrac{3/8 - n}{(1-n)^2}`$ | $`\tfrac{3/8}{(1-n)^2}`$ |

The generalised Anscombe transform is matched only when $`a_3 = a^2`$, i.e. when all marks have one size. Three
remarks make the theorem practical.

1. **The marks need not be known.** Without read noise $`a = \kappa_2/\kappa_1`$ and $`a_3 = \kappa_3/\kappa_1`$, so
   $`c^* = \tfrac{7\kappa_2}{8\kappa_1} - \tfrac{\kappa_3}{2\kappa_2}`$ is read off the first three cumulants of a flat field
   (`laws.cumulant_offset`).
2. **The inverse can be exact.** $`x \mapsto \mathbb E[f_c(Y) \mid x]`$ is a Poisson mixture that `CompoundNoise.expect`
   evaluates from the law itself — the FFT of the characteristic function for lattice marks, the Bessel density
   for exponential marks, Gauss–Hermite quadrature for Gaussian marks and for the read noise. Its inverse is
   unbiased at every count, the construction of Mäkitalo and Foi (2013) for a whole family of laws.
3. **It corrects the variance, not the PSNR.** The term removed is $`O(1/x)`$: it matters where a pixel has a few events, and there the
   variance of EMCCD noise at $`x = 5`$ rises from 0.860 to 0.979. The denoiser forgives such errors: in E2 the PSNR changes by −0.01 to
   +0.33 dB, most in very dark images. The generalised Anscombe transform stays the default of the method.

---

# Part III — the prior and its posterior

## 11.7 Why wavelet coefficients have two states

Eq. (2) of the article models wavelet coefficients by two states: many small ones (red), few large ones (blue).
For an image built by a compound Poisson process this is not an approximation.

**Theorem 7.** *(a) Let $`Y`$ be a CPP path with rate $`\lambda`$ per sample and marks with a continuous law of mean 0. Its
Haar coefficient over a block of $`L = 2^j`$ samples is shot noise,
$`w = -\sum_i D_i\,\Psi_{m_i}`$, $`\Psi_m = \min(m, L-m)/\sqrt L`$, with*

```math
P(w = 0) = e^{-\lambda(L-1)},\qquad
\mathrm{Var}(w) = \lambda\,\mathbb E[D^2]\,\frac{L^2+2}{12},\qquad
\text{excess kurtosis} = \frac{\mathbb E[D^4]}{\lambda\,\mathbb E[D^2]^2}\,\frac{\sum_m\Psi_m^4}{(\sum_m\Psi_m^2)^2} .
```

*(b) In a Poisson line mosaic of intensity $`\tau`$ (mean length of the lines per unit area) all wavelet
coefficients of an $`L \times L`$ pixel block vanish together with probability $`\exp(-4\tau(L-1)/\pi)`$ or more.*

*Proof.* (a) The Haar vector sums to zero, so jumps before the block do not count. A jump $`D`$ between samples
$`m-1`$ and $`m`$ of the block adds $`D\sum_{n \ge m}\psi_n = -D\,\Psi_m`$. The numbers of jumps in the $`L-1`$ gaps are
independent Poisson($`\lambda`$) variables, so $`w`$ is a filtered Poisson process and Campbell's theorem gives its
cumulants; $`\sum_m\min(m, L-m)^2/L = (L^2+2)/12`$. With continuous marks the sum is zero only if there is no jump.
(b) The lines that hit a convex set $`W`$ are Poisson with mean $`\tfrac\tau\pi\,\mathrm{per}(W)`$: the line measure is
$`\tfrac\tau\pi\,dp\,d\theta`$, and $`\int_0^\pi \mathrm{width}_\theta(W)\,d\theta = \mathrm{per}(W)`$ (Cauchy). The hull of the pixel
centres is a square of side $`L-1`$. If no line hits it the block is constant and every zero-mean wavelet
gives 0. ∎

The probability of the red state is $`e^{-\lambda(L-1)}`$: at fine scales almost all coefficients are exactly zero
and the few others are large — the excess kurtosis is proportional to $`1/(\lambda L)`$. At coarse scales
many jumps add up, the atom disappears and the coefficients become Gaussian (Theorem 5). The two-state mixture of
the denoiser (Sect. 2.11) is this law with the atom widened by the noise. The same mechanism, sparsity from a
finite rate of innovation, is studied by Unser and Tafti (2014).

## 11.8 The covariance of the prior

The HDP-CPP puts a compound Poisson path on the filter's coefficients along frequency. What does it assume about
them?

**Theorem 8.** *Under the prior, $`\mathrm{Cov}(\mu_{z_s}, \mu_{z_t}) = v_H\, P(z_s = z_t)`$ with
$`v_H = b_0/((a_0 - 1)\kappa_0)`$. If the chain moves to each of the $`K - 1`$ other states with equal probability,*

```math
P(z_s = z_t) = \sum_{m \ge 0} P\big(N(s,t] = m\big)\Big[\tfrac1K + \big(1 - \tfrac1K\big)\big(\tfrac{-1}{K-1}\big)^m\Big],
```

*$`N(s, t]`$ being the number of boundaries; and in the stationary regime with $`K \to \infty`$*

```math
\mathrm{Corr}(h) = \frac{\mathbb E\,(d - h)_+}{\mathbb E\, d} .
```

*Proof.* Given the path, the cluster means are independent with variance $`v_H = \mathbb E\sigma^2/\kappa_0`$, so the
covariance is $`v_H\,\mathbb E 1\{z_s = z_t\}`$. The matrix $`(\mathbf 1\mathbf 1^{\mathsf T} - I)/(K-1)`$ has the eigenvalue 1
on constants and $`-1/(K-1)`$ on their complement; its $`m`$-th power has the stated diagonal. For $`K \to \infty`$ only
$`m = 0`$ remains: both bins lie in one segment. The segment that covers a typical bin has the size-biased length
law $`d\,p(d)/\mathbb E d`$ and the bin is uniform in it, so
$`P(\text{no boundary in a stretch of length } h) = \sum_d p(d)\,(d-h)_+/\mathbb E d`$. ∎

For geometric steps the correlation is $`(1-p)^h`$, that of a first-order autoregression; for Poisson steps it falls
almost linearly and is negligible beyond $`1 + \lambda + 2\sqrt\lambda`$ bins. The best *linear* estimate under the prior is
therefore Kriging with one of these covariances. The CPP prior has the same covariance but is not Gaussian: it
knows that the coefficients are *equal* inside a segment. Experiment E4 measures what that knowledge is worth.

## 11.9 What the steps can tell

**Theorem 9.** *(a) If a cluster is visited once, its step has the prior law*

```math
P(d) = \int \mathrm{Poisson}(d-1; \lambda)\,\mathrm{Ga}(\lambda; a, b)\,d\lambda = \mathrm{NB}\big(d-1;\ a,\ \tfrac{b}{1+b}\big),
```

*which for the method's $`a = 1`$ is the geometric law with $`p = b/(1+b)`$. (b) Let the true steps have law $`p`$ and let
$`q`$ be the closest member of another step family. The log-evidence ratio after $`n`$ observed steps of one cluster is
$`n\,\mathrm{KL}(p \,\|\, q) + O_p(\sqrt n)`$.*

*Proof.* (a) is the Gamma–Poisson mixture. (b) Both marginal likelihoods equal their maxima up to
$`O_p(\log n)`$ (Laplace), and by the law of large numbers the maximised log-ratio per step converges to
$`\mathbb E_p\log(p/q^*)`$, with $`q^*`$ the Kullback–Leibler projection of $`p`$ on the family. ∎

Part (a) explains an observation of chapters 5 and 10. The learned filters have six or seven segments on seven to ten free bins, and
no cluster is visited twice, so **a single visit under the Poisson step is statistically a memoryless step**: the
HDP-CPP and the HDP-HMM differ only in the prior of that one length, which 28 image pairs overrule. The step law
can matter only for sequences in which clusters recur, and E5 measures how many recurrences it takes.

## 11.10 The exact posterior of a path

**Theorem 10.** *With all parameters integrated out, a path with segments $`(z^{(i)}, d_i)`$ has posterior weight*

```math
\underbrace{\mathbb E_{\beta}\Big[\beta_{z^{(1)}} \prod_j \frac{\prod_{k \ne j} (\alpha\beta_k)^{(n_{jk})}}{(\alpha(1-\beta_j))^{(n_{j\cdot})}}\Big]}_{\text{transitions}}
\ \prod_k\ \underbrace{\mathrm{NIG}_k(\text{data of cluster } k)}_{\text{emissions}}\
\underbrace{\frac{b^a\,\Gamma(a + S_k)}{\Gamma(a)\,(b + M_k)^{a+S_k}\prod_i (d_i - 1)!}\ \bar F_k}_{\text{steps}},
```

*with $`\beta \sim \mathrm{Dir}(\gamma/K, \dots, \gamma/K)`$, $`n_{jk}`$ the transition counts, $`M_k`$ and $`S_k`$ the number and the sum of
$`d_i - 1`$ over the complete segments of cluster $`k`$, and
$`\bar F_k = P\big(\mathrm{NB}(a + S_k, \tfrac{b+M_k}{b+M_k+1}) \ge d_{\mathrm{last}} - 1\big)`$ for the cluster of the censored last segment, 1
otherwise.*

*Proof.* Given the path the likelihood factorises into transitions, observations and lengths, and the priors of
their parameters are independent. The row $`\pi_j \sim \mathrm{Dir}((\alpha\beta_k)_{k \ne j})`$ integrates to the Pólya ratio;
$`\mathbb E[\pi_{0k} \mid \beta] = \beta_k`$; the Normal–inverse-Gamma and Gamma–Poisson evidences are standard; and the
censored length has the predictive law of a further step, a negative binomial, of which only the survival
function enters. ∎

For up to 8 bins and 4 states all paths can be listed (365 classes of paths up to relabelling for 7 bins and 3
states), the expectation over $`\beta`$ is a Gauss–Jacobi quadrature in stick-breaking coordinates and the
concentrations a Gauss–Laguerre quadrature. The result is the reference that a sampler has to reproduce.

## 11.11 An exact sweep

The rows of the semi-Markov chain have a zero diagonal, which breaks the conjugacy of the hierarchical Dirichlet
process. Johnson and Willsky (2013) restore it by drawing how many self-transitions each departure skipped. That
number has no scale: with $`\alpha(1-\beta_j)`$ small it exceeds any bound. The following augmentation never draws it.

**Lemma.** *Let $`n = \sum_{k \ne j} n_{jk} \ge 1`$. Then*

```math
\frac{\prod_{k\ne j}(\alpha\beta_k)^{(n_{jk})}}{(\alpha(1-\beta_j))^{(n)}}
= \frac{1}{\Gamma(n)}\int_0^1 w^{\alpha - 1}(1-w)^{n-1} \sum_{m_{jj}\ge0} \frac{(\alpha\beta_j L)^{m_{jj}}}{m_{jj}!}
\prod_{k \ne j}\sum_{m_{jk}} \genfrac{[}{]}{0pt}{}{n_{jk}}{m_{jk}}(\alpha\beta_k)^{m_{jk}}\,dw,\qquad L = -\log w,
```

*with unsigned Stirling numbers of the first kind. Read as a joint law of $`(w, m)`$ given $`(\alpha, \beta)`$ it says*

```math
w_j \sim \mathrm{Beta}\big(\alpha(1-\beta_j),\, n_{j\cdot}\big),\quad
m_{jj} \mid w_j \sim \mathrm{Poisson}(\alpha\beta_j L_j),\quad
m_{jk} \sim \mathrm{CRT}(n_{jk}, \alpha\beta_k)\ (k \ne j);
```

*read as a function of $`(\alpha, \beta)`$ it is $`\alpha^{\sum m}\, e^{-\alpha\sum_j L_j} \prod_k \beta_k^{m_{\cdot k}}`$.*

*Proof.* $`\Gamma(x)/\Gamma(x+n) = \tfrac1{\Gamma(n)}\int_0^1 w^{x-1}(1-w)^{n-1}dw`$ with $`x = \alpha - \alpha\beta_j`$;
$`w^{-\alpha\beta_j} = e^{\alpha\beta_jL} = \sum_m(\alpha\beta_jL)^m/m!`$; and $`(x)^{(n)} = \sum_m \genfrac{[}{]}{0pt}{}{n}{m} x^m`$, whose
normalised terms are the law of the number of tables in a Chinese restaurant. ∎

$`m_{jj}`$ is the number of tables of the skipped self-transitions; that a negative binomial count has a Poisson number
of tables is the Poisson–logarithmic identity of Zhou and Carin (2015).

**Theorem 11.** *The sweep*

1. *path given all parameters (backward messages, forward sampling);*
2. *$`(\mu_k, \sigma_k^2)`$ and $`\lambda_k`$ given the path and the data;*
3. *$`(w, m)`$ given the path, $`\alpha`$, $`\beta`$ — the Lemma;*
4. *$`\gamma \sim \mathrm{Ga}\big(a_\gamma + \sum_k m'_k,\ b_\gamma + L_0\big)`$ with $`m'_k \sim \mathrm{CRT}(m_{\cdot k}, \gamma/K)`$, $`e^{-L_0} \sim \mathrm{Beta}(\gamma, m_{\cdot\cdot})`$;
   then $`\beta \sim \mathrm{Dir}(\gamma/K + m_{\cdot k})`$;*
5. *$`\alpha \sim \mathrm{Ga}\big(a_\alpha + \sum_{jk} m_{jk},\ b_\alpha + \sum_j L_j\big)`$;*
6. *$`\pi_0 \sim \mathrm{Dir}(\alpha\beta + e_{z^{(1)}})`$, $`\pi_j \sim \mathrm{Dir}\big((\alpha\beta_k + n_{jk})_{k\ne j}\big)`$*

*leaves the posterior of the weak-limit model invariant (the first segment adds one table to $`m_{\cdot z^{(1)}}`$ but not to the sum in step 5).*

*Proof.* Steps 1 and 2 are draws from full conditionals. Steps 3–5 work on the posterior with $`\pi`$ integrated
out; there the Lemma gives the joint law of $`(w, m, \alpha, \beta, \gamma)`$ given the path. Step 3 is a conditional of it. Given
$`m`$, the pair $`(\gamma, \beta)`$ has density $`\propto p(\gamma)\,\mathrm{Dir}(\beta; \gamma/K)\prod\beta_k^{m_{\cdot k}}`$; integrating $`\beta`$ leaves
$`p(\gamma)\,\Gamma(\gamma)/\Gamma(\gamma + m_{\cdot\cdot})\prod_k(\gamma/K)^{(m_{\cdot k})}`$, to which the Lemma applies with $`m'`$ and $`L_0`$ (no zero
diagonal, so no Poisson term); step 4 is therefore a Gibbs update of $`\gamma`$ followed by an exact draw of
$`\beta \mid \gamma, m`$. Given $`(m, w)`$ the density in $`\alpha`$ is $`p(\alpha)\,\alpha^{\sum m}e^{-\alpha\sum L}`$, free of $`\beta`$. Step 6 redraws $`\pi`$ from its full
conditional *after* everything that was drawn with $`\pi`$ integrated out, so the path of the next sweep is drawn
given a $`\pi`$ that belongs to the current $`(\alpha, \beta)`$. ∎

**What release 1.0 did.** It drew the weights $`\beta, \pi`$ first and the concentrations last, each from the right
*marginal* conditional. Then $`(\alpha, \pi)`$ is not a draw from the joint law: $`\pi`$ belongs to the old $`\alpha`$, and
conditioning the next path on it breaks the invariance — the ordering error that van Dyk and Park (2008) describe
for partially collapsed samplers. It also used the number of occupied atoms for $`\sum_k m'_k`$, which is right only as
$`K \to \infty`$, and clamped the odds of the skipped steps at $`10^9`$. Experiment E3 measures the consequences: the
posterior of $`\alpha`$, $`\gamma`$ and of weakly supported boundaries was biased; the learned filters were not, because 28 pairs
determine their boundaries. The old update is kept as `exact_hyper=False` to reproduce the bundled models.

## 11.12 The price of a boundary

When does the HDP-CPP open a new cluster?

**Theorem 12.** *Two neighbouring groups with $`N_1`$ and $`N_2`$ observations of variance $`\sigma^2`$ have sample means that
differ by $`\hat\Delta`$. With cluster means $`\sim \mathcal N(m_0, \sigma^2/\kappa_0)`$ the Bayes factor of two clusters against one is, up to a
factor $`1 + O(\kappa_0)`$,*

```math
\mathrm{BF} = \sqrt{\frac{\kappa_0(\kappa_0 + N)}{(\kappa_0 + N_1)(\kappa_0 + N_2)}}\ e^{z^2/2},\qquad
z^2 = \frac{N_1N_2}{N}\,\frac{\hat\Delta^2}{\sigma^2},\qquad N = N_1 + N_2 .
```

*So a boundary costs*
$`c = \tfrac12\log\tfrac{(\kappa_0+N_1)(\kappa_0+N_2)}{\kappa_0(\kappa_0+N)} - \log(\text{prior odds})`$ *nats, and a true difference $`\Delta`$ is found
with probability*

```math
\Phi(\delta - z_c) + \Phi(-\delta - z_c),\qquad \delta = \frac{|\Delta|}{\sigma}\sqrt{\frac{N_1N_2}{N}},\quad z_c = \sqrt{2c}\, .
```

*Proof.* A group with sum $`S`$ has evidence
$`(2\pi\sigma^2)^{-n/2}\sqrt{\kappa_0/(\kappa_0+n)}\,\exp\{-\tfrac1{2\sigma^2}[\sum y^2 + \kappa_0m_0^2 - (\kappa_0m_0+S)^2/(\kappa_0+n)]\}`$. In the ratio the
square roots give the stated factor and the exponents give
$`\tfrac1{2\sigma^2}\big[S_1^2/N_1 + S_2^2/N_2 - (S_1+S_2)^2/N\big] + O(\kappa_0) = z^2/2 + O(\kappa_0)`$. Since
$`z \sim \mathcal N(\delta, 1)`$, $`P(z^2/2 > c)`$ is the stated sum. ∎

With the method's $`\kappa_0 = 10^{-3}`$ a boundary between two single bins of 28 pairs costs 4.8 nats
($`z_c = 3.1`$): the prior is a test at about the 0.2 % level, and it becomes *stricter* as $`\kappa_0`$ decreases and
as $`N`$ grows (like $`\tfrac12\log N`$, the Bayesian information criterion). Each cluster also has its own variance,
whose price grows like $`\tfrac12\log N`$ as well (`detect.variance_price`).

---

# Part IV — the filter

## 11.13 The transform is diagonal

Up-scaling by zero padding is a sparse matrix product (Sect. 2.4). In the right basis it is a multiplication.

Let $`N = s\,n`$ and let $`e_u(x) = c_u\cos\frac{\pi u(2x+1)}{2N}`$ be the orthonormal DCT-II vectors of length $`N`$ and
$`\omega_u = \pi u/N`$. Every HR index $`u`$ is **folded** onto one LR index $`v(u)`$:

```math
u = 2nj + v \mapsto v,\ \epsilon_u = (-1)^j;\qquad u = 2n(j+1) - v \mapsto v,\ \epsilon_u = (-1)^{j+1};
```

with weight $`\rho_u = 1`$, except $`\rho_u = \sqrt2`$ for $`v = 0, u > 0`$ and $`\rho_u = 0`$ when $`u`$ is an odd multiple of $`n`$.

**Theorem 13.** *Let $`h`$ be symmetric with taps at the offsets $`t \in \mathbb Z + \frac{s-1}{2}`$ from the centre of an LR pixel and
amplitude $`\hat h(\omega) = \sum_t h(t)\cos\omega t`$. Under the half-sample symmetric extension the operator $`A_h`$
(filter, keep one sample in $`s`$) maps*

```math
A_h\, e^{(N)}_u = \frac{\epsilon_u\,\rho_u}{\sqrt s}\ \hat h(\omega_u)\ e^{(n)}_{v(u)} .
```

*Hence with $`y = \mathrm{DCT}(Y)`$, $`x = s\,\mathrm{DCT}(X)`$, degradation amplitude $`g`$ and interpolation amplitude $`a = \hat h/\sqrt s`$*

```math
x_v = \sum_{u \to v}\epsilon_u\rho_u\, g(\omega_{u_1})g(\omega_{u_2})\, y_u,\qquad
\hat y_u = \epsilon_u\rho_u\, a(\omega_{u_1})a(\omega_{u_2})\, x_{v(u)} .
```

*Proof.* The extension of $`e_u`$ to the real line is $`c_u\cos\frac{\omega_u(2\xi+1)}{2}`$. At the centre
$`\xi_k = sk + \frac{s-1}2`$ of LR pixel $`k`$,
$`\sum_t h(t)\cos\frac{\omega_u(2\xi_k + 2t + 1)}{2} = \hat h(\omega_u)\cos\frac{\omega_u(2\xi_k+1)}{2}`$, the sine terms cancelling by symmetry.
And $`\omega_u(2\xi_k+1)/2 = \pi u(2k+1)/(2n)`$; for $`u = 2nj \pm v`$ the cosine of it is
$`\cos(\pi j(2k+1))\cos\frac{\pi v(2k+1)}{2n} = (-1)^j\cos\frac{\pi v(2k+1)}{2n}`$, which vanishes for $`v = n`$. The ratio of the
normalisations $`c^{(N)}_u/c^{(n)}_v`$ is $`1/\sqrt s`$, or $`\sqrt{2/s}`$ for $`v = 0 < u`$. The second statement is the first and its
transpose in both directions: $`\mathrm{WZP}_s(X; h) = A_h^{\mathsf T}(sX)A_h`$. ∎

The theorem covers more than the learned filter. MATLAB's antialiased bicubic reduction, bicubic and Lanczos
interpolation with their border folding, and DCT interpolation are operators of the same form; `risk.py` gives
their amplitudes in closed form, and the largest entry outside the folding pattern is 5e-15 for all of them.
That DCTs diagonalise symmetric filters is classical (Martucci, 1994; Strang, 1999); the folding is what
decimation adds.

## 11.14 Exact risk and the best filter

**Theorem 14.** *Let $`Y`$ be a random image with finite second moments. The expected squared error of any separable linear
up-scaler is a sum over the folding classes of quadratic forms in $`\mathbb E[y_uy_{u'}]`$, $`u, u' \to v`$. If the DCT
coefficients are uncorrelated with variances $`S_u`$ and the LR image has white noise of variance $`\nu`$,*

```math
\mathbb E\lVert Y - \hat Y\rVert^2 = \sum_v\Big\{\sum_{u\to v}S_u - 2\sum_{u\to v}\rho_u^2\,a_ug_uS_u
+ \Big(\sum_{u\to v}\rho_u^2a_u^2\Big)\Big(\sum_{u\to v}\rho_u^2g_u^2S_u + s^2\nu\Big)\Big\},
```

*$`a_u = a(\omega_{u_1})a(\omega_{u_2})`$, $`g_u`$ likewise. The best multiplier is*
$`a_u^\circ = g_uS_u\big/\big(\sum_{u'\to v}\rho_{u'}^2g_{u'}^2S_{u'} + s^2\nu\big)`$.

*Proof.* Insert Theorem 13 in $`\sum_u\mathbb E(y_u - \hat y_u)^2`$ (the DCT is orthonormal). Each class is a separate least-squares
problem in $`a_u`$. ∎

For a stationary field with covariance $`C`$ the class covariances are exact on the finite grid too:
$`\mathbb E[y_uy_{u'}] = \sum_{d}C(d)R_{u_1u_1'}(d_1)R_{u_2u_2'}(d_2)`$ with $`R_{uu'}(d) = \sum_xe_u(x)e_{u'}(x+d)`$, and

```math
R_{uu}(d) = \Big(1 - \frac dN\Big)\cos\frac{\pi ud}{N} - \frac{\sin(\pi ud/N)}{N\sin(\pi u/N)}\quad(u \ge 1),\qquad R_{00}(d) = 1 - \frac dN .
```

So the error of bicubic, Lanczos, DCT or HDP-CPP LL interpolation on, say, a Poisson line mosaic is a **number that
can be computed**, without generating an image. Three consequences:

**(a) Ideal degradation.** With $`g = 1`$ on the pass band and 0 beyond, $`a^\circ = g`$: DCT interpolation is the best linear
up-scaler, and its error is the energy above the band edge. This is why no filter of chapter 5 beats it on the mean.

**(b) The band edge.** An FIR filter has a continuous amplitude. Near the edge the pair $`\pi/s \mp \varepsilon`$ costs
$`S\,[(1 - a_-)^2 + a_+^2]`$; with $`a_- = a_+ = a(\pi/s)`$ the minimum is at

```math
a(\pi/s) = \tfrac12 .
```

An orthonormal scaling filter such as Daub-8 satisfies $`a_-^2 + a_+^2 = 1`$ and has $`a(\pi/s) = 1/\sqrt2 = 0.707`$: it
preserves energy, which is the wrong goal for estimating the pass band and leaving the rest alone. The learned filters
have 0.473 (×2) and 0.493 (×3). For a degradation with $`g(\pi/s) = g_0`$ the same argument gives $`a = 1/(2g_0)`$: 1.03 for
bicubic down-sampling, which the finite filters approach from below (0.91).

**(c) The filter follows from the spectrum of edges.** An image made of regions with sharp boundaries has a covariance with a
corner at 0, $`C(r) = \sigma^2(1 - c\,r + \dots)`$, and therefore a power spectrum that falls as $`|\omega|^{-3}`$: for
$`C(r) = \sigma^2e^{-cr}`$ it is $`2\pi c\sigma^2(c^2 + |\omega|^2)^{-3/2}`$. Minimising the exact risk over the free amplitudes for such a
field — a computation that uses no image — gives the filter that the method learns from the 28 images of T91 (E6).

## 11.15 Sufficient statistics and the learning curve

**Theorem 15.** *Write $`a(\omega) = \sum_ka_kK_k(\omega)`$. (a) The squared error of a pair is*

```math
\mathrm{SSE}(a) = \lVert y\rVert^2 - 2\sum_{kl}a_ka_lB_{kl} + \sum_{kk'll'}a_ka_{k'}a_la_{l'}Q_{kk'll'},
```

*with $`B = K_1\,(y \circ x_{v,v})\,K_2^{\mathsf T}`$ and $`Q = T_1^{\mathsf T}(x \circ x)T_2`$, $`T_v^{kk'} = \sum_{u\to v}\rho_u^2K_kK_{k'}`$; for several pairs the
statistics add. (b) Let $`\hat a_J`$ minimise the pooled error of $`J`$ independent pairs, $`a^*`$ the expected error $`R`$ per pair. With
$`H = \nabla^2R(a^*)`$ positive definite and $`V = \mathrm{Cov}(\nabla\mathrm{SSE}(a^*))`$,*

```math
\sqrt J(\hat a_J - a^*) \Rightarrow \mathcal N(0, H^{-1}VH^{-1}),\qquad
J\cdot\mathbb E[R(\hat a_J) - R(a^*)] \to \tfrac12\,\mathrm{tr}(H^{-1}V) .
```

*(c) For a Gaussian field $`V_{kk'} = 2\sum_v\,\mathrm{tr}(M_k^vC^vM_{k'}^vC^v)`$, where the gradient of class $`v`$ is the quadratic form
$`y^{\mathsf T}M_k^vy`$ and $`C^v`$ its covariance (classes independent).*

*(d) Let pair $`j`$ have $`n_j`$ pixels with independent Gaussian errors of unknown variance. If the variance is common to all pairs, the
maximum-likelihood filter is the one with the smallest pooled error. If every pair has a variance of its own, it minimises
$`\sum_jn_j\log\mathrm{SSE}_j(a)`$: it has the highest mean PSNR (images weighted by their size). To first order in the distances from the
filters $`\hat a_j`$ of the single pairs the two are the averages of the $`\hat a_j`$ with the weights $`H_j`$ and $`n_jH_j/\mathrm{SSE}_j`$,
$`H_j = \nabla^2\mathrm{SSE}_j(\hat a_j)`$. If one pair has $`\mathrm{SSE}_j(\hat a_j) = 0`$ and $`H_j > 0`$, the second average is the filter of this pair, whatever
the others say, and the second likelihood is unbounded there; a pair with $`\mathrm{SSE}_j = 0`$ and $`H_j = 0`$ has no part in either.*

*Proof.* (a) Insert $`a(\omega_{u_1})a(\omega_{u_2}) = \sum a_ka_lK_k(\omega_{u_1})K_l(\omega_{u_2})`$ in Theorem 13 and collect. (b) Expand
$`0 = \sum_j\nabla\mathrm{SSE}_j(\hat a)`$ around $`a^*`$: $`\hat a - a^* = -H^{-1}\tfrac1J\sum_j\nabla\mathrm{SSE}_j(a^*) + o_p(J^{-1/2})`$; apply the central limit
theorem and $`R(a^* + \delta) - R(a^*) = \tfrac12\delta^{\mathsf T}H\delta + o(\lVert\delta\rVert^2)`$. (c) $`\mathrm{Cov}(y^{\mathsf T}My, y^{\mathsf T}M'y) = 2\,\mathrm{tr}(MCM'C)`$ for
Gaussian $`y`$. (d) The likelihood $`\prod_j\sigma_j^{-n_j}e^{-\mathrm{SSE}_j(a)/2\sigma_j^2}`$ is largest at
$`\sigma_j^2 = \mathrm{SSE}_j(a)/n_j`$ and is there a constant times $`\prod_j\mathrm{SSE}_j(a)^{-n_j/2}`$; the PSNR of a pair is a constant minus
$`10\log_{10}\mathrm{SSE}_j(a)`$. Near $`\hat a_j`$ the gradient of $`\mathrm{SSE}_j`$ is $`H_j(a - \hat a_j)`$, so the two stationarity conditions
$`\sum_j\nabla\mathrm{SSE}_j = 0`$ and $`\sum_jn_j\nabla\mathrm{SSE}_j/\mathrm{SSE}_j = 0`$ are the two averages. For $`\mathrm{SSE}_i(\hat a_i) \to 0`$
the weight of pair $`i`$ grows without bound, and so does the likelihood at $`\hat a_i`$. For $`H_j = 0`$ the factor $`\mathrm{SSE}_j(a)`$ is the same for all $`a`$. ∎

Part (a) compresses a pair of any size to 1361 numbers (×2). It changes nothing in the result — the highest-PSNR filter
and its Laplace covariance agree with the image-domain Levenberg–Marquardt fit to 1e-13 — but the pooled filter of the 28
T91 pairs takes 0.05 s. `FilterLearningConfig(engine="native")` uses it together with the C sampler.

Part (b) is the sandwich formula of White (1982) and Murata, Yoshizawa and Amari (1994). $`V`$ contains fourth moments, so two
fields with the same spectrum can learn at different speeds; E7 finds that images with edges need several times more pairs
than Gaussian fields. It also says what a prior can do for the filter: tying coefficients removes directions from the trace.
The gain is at most the variance term, which with the 28 real images of the method is 0.0004 to 0.0024 dB.

Part (d) says what the precision weights of the method mean. The HDP-CPP sees the filters of the single pairs with their Laplace precision
$`J_j^{\mathsf T}J_j/\hat\sigma_j^2`$, $`\hat\sigma_j^2 = \mathrm{SSE}_j(\hat a_j)/(n_j - T)`$, which are the weights of the second average: it looks for the filter with
the highest *mean PSNR*, the number by which up-scalers are compared. With `FilterLearningConfig(pair_variance="common")` it looks for the lowest pooled error.
`risk.least_squares_filter` and `risk.mean_psnr_filter` compute the two filters themselves, the second as the local maximum next to the first.

The last sentence of (d) has a practical side. An image without an edge — a constant one — has neither error nor curvature, a weight of 0/0. The pseudo-inverse of release 1.0 made it infinite, so that one
such image in a bank would have destroyed the filter; [E7](12_synthetic_data.md#1210-e7--learning-curves) found this on small synthetic images, and such a pair is now left out. The other case, known from
Gaussian mixtures with free variances, needs an image that some filter of the family reproduces almost exactly. It is rarer still (one of 3000 line mosaics of 48 × 48 pixels), and the common variance is safe against it.

## 11.16 What the detail path can gain

**Theorem 16.** *Let $`L`$ be the best linear estimator of $`Y`$ from $`X`$. For every estimator $`f`$*

```math
\mathbb E\lVert Y - f(X)\rVert^2 = \mathbb E\lVert Y - LX\rVert^2 - \mathbb E\lVert\mathbb E[Y|X] - LX\rVert^2 + \mathbb E\lVert\mathbb E[Y|X] - f(X)\rVert^2 .
```

*If $`(X, Y)`$ is jointly Gaussian the middle term is zero: no estimator beats the linear one.*

*Proof.* The errors $`Y - \mathbb E[Y|X]`$ are orthogonal to every function of $`X`$. Apply this to $`f(X)`$ and to $`LX`$ and subtract. For
Gaussian vectors $`\mathbb E[Y|X] = LX`$. ∎

The covariance fixes the linear risk; everything a detail path, a neural network or any other method gains beyond it comes from
the *non-Gaussian* part of the image law. E8 makes the comparison pure: a mosaic with edges and a Gaussian field with exactly
the same covariance, up-scaled by the same model. The bound for both is `risk.lmmse_risk`.

---

# Part V — the noise of one image

## 11.17 The noise of one image

The noise removal needs the dispersion $`a`$ and the read noise $`\sigma^2`$. They can be estimated from the noisy image itself.

**Proposition 17.** *Let the pixels be independent with $`\mathrm{Var}\,y = V(x) = \sigma^2 + ax`$, and let $`w_k`$ be an orthonormal DCT coefficient
of a $`4\times4`$ block with basis function $`e_k`$. (a) $`\mathbb E w_k^2 = \sigma^2 + a\sum_{ij}e_k(i,j)^2x_{ij} + (\text{clean } w_k)^2`$. (b) On a flat block with
Gaussian noise $`w_k`$ is independent of all other coefficients of the block. (c) The Fisher information of
$`\theta = (\sigma^2, a)`$ in three such coefficients of each block $`i`$ is $`\tfrac32\sum_iz_iz_i^{\mathsf T}/V(x_i)^2`$, $`z_i = (1, x_i)`$.*

*Proof.* (a) The noise parts of the pixels are independent with variances $`V(x_{ij})`$ and $`\sum e_k^2 = 1`$. (b) The transform is orthonormal, so the
coefficients of white Gaussian noise are independent. (c) For $`w \sim \mathcal N(0, V)`$ the information on $`V`$ is $`1/(2V^2)`$; use the
chain rule and add. ∎

(a) says that the law of the marks does not matter; (b) that blocks can be *selected* by the energy of their other coefficients
without biasing $`w_k^2`$, which removes the blocks with edges; and (a) again that whatever structure is left can only raise the
estimate. `noise.estimate_noise` iterates the selection and a robust fit; `Model.upscale(X, noise="auto")` uses it. On an image without
noise the iteration runs towards zero; an estimate with $`a < 0.001`$ and $`\sigma < 0.1`$ grey levels, less than the rounding of an image, is returned as zero, and the image stays as it is.
Fitting a variance function to one image goes back at least to Foi et al. (2008).

---

# Part VI — two more blocks

## 11.18 The truncation of the Dirichlet process

The model has $`K = 12`$ atoms where the Dirichlet process has infinitely many. Every table of the restaurant franchise takes its
dish from $`\beta \sim \mathrm{Dir}(\gamma/K, \dots, \gamma/K)`$, and this is the only place where $`K`$ enters the prior.

**Theorem 18.** *Let $`n`$ labels be drawn from $`\beta`$. A partition of them into blocks of sizes $`n_1, \dots, n_m`$ has the probability
of the Chinese restaurant process of concentration $`\gamma`$ times*

```math
R_K = \prod_{i=0}^{m-1}\Big(1 - \frac iK\Big)\ \prod_{i=1}^{m}\prod_{j=1}^{n_i - 1}\Big(1 + \frac{\gamma}{jK}\Big),
```

*so the two laws are at the distance*

```math
d_{TV} = \tfrac12\,\mathbb E\lvert R_K - 1\rvert
= \frac{1}{2K}\,\mathbb E\Big\lvert \gamma\sum_{i=1}^{m}H_{n_i - 1} - \binom m2\Big\rvert + O(K^{-2}),
```

*expectations under the Chinese restaurant process.*

*Proof.* The $`m`$ blocks can take $`K(K-1)\cdots(K-m+1)`$ ordered sets of atoms, and given one of them the labels have probability
$`\prod_i(\gamma/K)^{(n_i)}/\gamma^{(n)}`$ (Dirichlet–multinomial). Write
$`(\gamma/K)^{(n_i)} = \tfrac\gamma K(n_i - 1)!\prod_{j<n_i}(1 + \tfrac{\gamma}{jK})`$ and divide by the probability
$`\gamma^m\prod_i(n_i - 1)!/\gamma^{(n)}`$ of the Chinese restaurant. The total variation distance is half the mean of
$`\lvert R_K - 1\rvert`$; expand the logarithm. ∎

The truncation removes partitions into many blocks and makes large blocks more likely. Both laws have mass 1, so
$`\mathbb E\,\gamma\sum H_{n_i-1} = \mathbb E\binom m2`$: an identity for the Chinese restaurant that falls out of the proof. For the ten
tables of a filter and $`\gamma \approx 3.3`$ the distance at $`K = 12`$ is 0.26. That is not small; the twelve atoms are a modelling
choice, not a numerical approximation. What the data make of it is measured in [E3](12_synthetic_data.md#126-e3--the-sampler-against-exact-answers).

## 11.19 Self-validation across scales

The predicted detail bands are multiplied by a gain that is measured inside the LR image, on the relation 2 → 1 (Sect. 2.10). When is
that the right gain?

**Theorem 19.** *(a) Let $`P_b`$ be the predicted and $`T_b`$ the true coefficients of band $`b`$ in the relation 1 → 0, and let the synthesis be
orthonormal. Adding the band with gain $`\rho`$ changes the squared error by*

```math
\lVert P_b\rVert^2\,(\rho^2 - 2\rho\rho_b^*),\qquad \rho_b^* = \frac{\langle P_b, T_b\rangle}{\lVert P_b\rVert^2} .
```

*It helps exactly for $`0 < \rho < 2\rho_b^*`$, and it loses $`(\rho - \rho_b^*)^2\lVert P_b\rVert^2`$ against the best gain.*

*(b) Let the HR image, the LR image and its LL band be samples, filtered alike, of one stationary ergodic field $`Z`$ at the spacings $`1, s, s^2`$.
If the dilation $`Z \mapsto Z(s\,\cdot)`$ changes the law of the pairs $`(P_b, T_b)`$ only by a grey-value factor and by the share of pixels where both
vanish, then the gain $`\hat\rho_b`$ of the relation 2 → 1 and $`\rho_b^*`$ converge to the same number as the image grows.*

*(c) Let such a field be blurred by a kernel of width $`w`$ HR pixels, and let $`f(w)`$ be the limit of $`\rho_b^*`$. Then $`\hat\rho_b \to f(w/s)`$:*
**self-validation finds the best gain of an image with $`1/s`$ of the blur.**

*(d) If moreover $`f(w) = f(0)\,e^{-(w/w_0)^2}`$ and $`\hat\rho'`$ is the gain of the relation 3 → 2, the best gain follows from the LR image alone:*

```math
\rho^* = \hat\rho\,\Big(\frac{\hat\rho}{\hat\rho'}\Big)^{s^2}.
```

*(e) Among all gains $`\kappa\hat\rho_{jb}`$ proportional to the measured ones, the total squared error over the images $`j`$ is smallest for*
$`\kappa = \sum_{jb}\hat\rho_{jb}\langle P_{jb}, T_{jb}\rangle\big/\sum_{jb}\hat\rho_{jb}^2\lVert P_{jb}\rVert^2`$.

*Proof.* (a) $`\lVert T - \rho P\rVert^2 - \lVert T\rVert^2 = \rho^2\lVert P\rVert^2 - 2\rho\langle P, T\rangle`$; complete the square. (b) By the ergodic theorem
$`\rho_b^* \to \mathbb E[PT]/\mathbb E[P^2]`$. Shrink the plane by the factor $`s`$: the LR image and its LL band become the HR and the LR image of the field
$`Z(s\,\cdot)`$, so $`\hat\rho_b`$ converges to the same quotient under the law of that field. A grey-value factor $`c`$ multiplies its numerator and denominator by
$`c^2`$ (the operators are linear, and up to the floor $`\epsilon`$ the gating sees only the normalised patch), and a change of the share of zeros multiplies both by the same number. (c) The dilation turns the blur $`w`$ into $`w/s`$.
(d) The logarithms of $`\hat\rho/\hat\rho'`$ and $`\rho^*/\hat\rho`$ are $`-(w/w_0)^2(s^{-2} - s^{-4})`$ and $`-(w/w_0)^2(1 - s^{-2})`$; their quotient is $`s^2`$. (e) Sum (a) over $`j`$
and $`b`$ with $`\rho = \kappa\hat\rho_{jb}`$: a parabola in $`\kappa`$. ∎

Two kinds of images satisfy (b): self-similar fields, whose increments change by a factor $`s^H`$, and images made of edges that are straight over the size of
a patch, where a dilation only changes how many pixels see an edge. This is why the gain can be learned from the image itself. A blur is not scale-free. An image that is out of focus by a pixel looks sharp one octave
lower, and there the prediction works; at full resolution there is nothing left to predict. Part (c) says by how much the gain is then overestimated,
with nothing to fit.

Parts (d) and (e) turn the theorem into two corrections of the method, one for each assumption that can fail.

* **The image is blurred.** Then $`\hat\rho < \hat\rho'`$: the gain keeps growing towards the coarse scales, and (d) extrapolates it back. The Gaussian law for $`f`$ is what E11
  measures; it is what one expects if the predicted details and the true ones each have one effective frequency, since a Gaussian blur multiplies them by
  $`e^{-w^2\omega^2/2}`$. `upscale(X, gains="three-scales")` applies the factor when it is below 1. It needs no training data.
* **The LR image was made by another filter than its LL band.** Part (b) wants the images of the two relations "filtered alike". Under the ideal degradation they are. Bicubic
  down-sampling damps the upper octave of the LR image, which holds the true details of the relation 2 → 1, while the learned filter, its inverse, amplifies the upper octave of the LL band from which they are
  predicted. So the gain comes out too small, for every image. One number learned from the training pairs with (e) repairs that: 1.45 for the bicubic ×2 model. `upscale(X, gains="calibrated")` multiplies by it.

[E11](12_synthetic_data.md#1214-e11--self-validation-across-scales) checks all parts on synthetic fields and measures the corrections on the four image banks.

## 11.20 The tight frame next to the learned bank

The learned filter is not orthonormal, and should not be: it amplifies what the down-sampling has weakened. For the noise removal this is
a fault. The denoiser of Sect. 2.11 subtracts the synthesis of the coefficients it has removed, and with a bank that amplifies it subtracts the noise
more than once.

Let $`f_0, \dots, f_{s-1}`$ be the filters of a bank with stride $`s`$ on the integers, $`F_b(\omega)`$ their responses, and $`A`$ the analysis operator.
At every frequency the bank is described by the $`s \times s`$ matrix

```math
M(\omega) = \frac{1}{\sqrt s}\,\Big(F_b\big(\omega + \tfrac{2\pi k}{s}\big)\Big)_{b,k = 0..s-1} ,
```

and $`A^{\mathsf T}\!A`$ acts on the vector $`\big(X(\omega + \tfrac{2\pi k}{s})\big)_k`$ of the spectrum of a signal through $`M(\omega)^*M(\omega)`$, up to a complex conjugation. The bank is a tight frame,
$`A^{\mathsf T}\!A = I`$, exactly when all $`M(\omega)`$ are unitary.

**Proposition 20.** *(a) For $`s = 2`$ and the mirror pair $`g[n] = (-1)^n h[L-1-n]`$ with $`L`$ even, $`M^*M = P(\omega)\,I`$ with*
$`P(\omega) = \tfrac12\big(|H(\omega)|^2 + |H(\omega+\pi)|^2\big)`$: *whatever $`h`$ is, no alias is left, and synthesis after analysis is a filter with the response $`P`$.*

*(b) Let all $`M(\omega)`$ be invertible. The filters with the matrices $`M(M^*M)^{-1/2}`$ are a tight frame, and no tight frame $`(q_b)`$ is closer:
they minimise $`\sum_b \lVert f_b - q_b\rVert^2`$. For the pair of (a) they are $`H/\sqrt P`$ and $`G/\sqrt P`$, again a mirror pair, and symmetric if $`h`$ is.*

*(c) A denoiser that finds the noise $`n`$ in the coefficients exactly and subtracts its synthesis returns $`x + (I - A^{\mathsf T}\!A)\,n`$: the clean signal for a tight frame,
and more noise than it was given at frequencies where $`A^{\mathsf T}\!A`$ is larger than 2.*

*Proof.* (a) From $`g[n] = (-1)^n h[L-1-n]`$ follows $`G(\omega) = (-1)^{L-1} e^{-i\omega(L-1)}\,\overline{H(\omega+\pi)}`$, so
$`|G(\omega)| = |H(\omega+\pi)|`$ and $`\overline{G(\omega)}\,G(\omega+\pi) = (-1)^{L-1}\,\overline{H(\omega)}\,H(\omega+\pi)`$. For even $`L`$ the sum
$`\overline{H(\omega)}\,H(\omega+\pi) + \overline{G(\omega)}\,G(\omega+\pi)`$ is zero: the off-diagonal entries of $`M^*M`$ vanish, and both diagonal entries are $`P(\omega)`$.
(b) $`U = M(M^*M)^{-1/2}`$ is unitary. By Parseval's theorem $`\sum_b\lVert f_b - q_b\rVert^2 = \tfrac{s}{2\pi}\int_0^{2\pi/s}\lVert M(\omega) - Q(\omega)\rVert_F^2\,d\omega`$, and at every frequency
$`\lVert M - Q\rVert_F^2 = \lVert M\rVert_F^2 + s - 2\,\mathrm{Re}\,\mathrm{tr}(Q^*M)`$. With the singular values $`\sigma_k`$ of $`M`$, $`\mathrm{Re}\,\mathrm{tr}(Q^*M) \le \sum_k \sigma_k`$ for
every unitary $`Q`$, with equality for $`Q = U`$. In (a) $`(M^*M)^{-1/2} = P^{-1/2} I`$; $`P`$ has the period $`\pi`$, so $`H/\sqrt P`$ and $`G/\sqrt P`$ still satisfy the relation of a mirror pair, and
$`1/\sqrt P`$ is real and even, the response of a symmetric filter. (c) The coefficients of the noise are $`An`$; the output is $`x + n - A^{\mathsf T}\!A\,n`$. ∎

A separable two-dimensional transform multiplies the gains of the two directions. For the trained models $`A^{\mathsf T}\!A`$ lies between these bounds:

| Model | in one direction | in two |
|---|---|---|
| ×2, ideal | 0.45 to 1.16 | up to 1.34 |
| ×2, bicubic | 1.00 to 1.80 | up to 3.24 |
| ×3, ideal | 0.18 to 1.22 | up to 1.49 |
| ×3, bicubic | 0.86 to 3.22 | up to 10.4 |

With the models of bicubic images the noise removal of releases 1.0 and 1.1 therefore overshot: at ×3 it left more noise than there was. With the tight frame it works for
all models, and for the ideal ones it is better than before ([Sect. 5.9](05_experiments_and_ablation.md#59-compound-poisson-noise-and-the-post-filter)). The up-scaling itself keeps the learned bank.

## 11.21 What the theory explains

| Observation in the experiments | Explanation |
|---|---|
| The learned ×2 and ×3 filters pass 0.47 and 0.49 at the band edge, not Daub-8's 0.71 | Theorem 14 (b) |
| Under the ideal degradation nothing linear beats DCT interpolation | Theorem 14 (a) |
| A few training images give the final filter (Sect. 5.7) | Theorem 15: the variance term falls as $`1/J`$ from a small constant (0.005 to 0.013 dB at $`J = 2`$ on T91) |
| HDP-CPP, HDP-HMM and least squares learn the same filter | Theorem 15 (little variance left to remove) and Theorem 9 (single visits do not see the step law) |
| The ×3 stop band has one uncertain boundary (Sect. 10.12) | Theorem 12: its evidence is close to its price |
| The detail path gains on edges and loses on textures | Theorem 16 |
| Self-validation removes the losses of the detail path (Sect. 5.5) | Theorem 19 (a), (b) |
| It still keeps too much detail in soft images, and too little in all images after bicubic down-sampling | Theorem 19 (c) to (e) |
| Two noise models with the same dispersion gain the same (Sect. 10.13) | Theorem 6: the marks enter only at the order $`1/x`$ |
| Eq. (2)'s two states fit wavelet coefficients | Theorem 7 |
| Noise removal with the bank of a bicubic model adds noise | Proposition 20 (c) |

## References

* F. J. Anscombe, "The transformation of Poisson, binomial and negative-binomial data", *Biometrika* 35, 1948. [doi:10.1093/biomet/35.3-4.246](https://doi.org/10.1093/biomet/35.3-4.246)
* A. D. Barbour and P. Hall, "On the rate of Poisson convergence", *Math. Proc. Camb. Phil. Soc.* 95, 1984. [doi:10.1017/S0305004100061806](https://doi.org/10.1017/S0305004100061806)
* B. Buchmann and R. Grübel, "Decompounding: an estimation problem for Poisson random sums", *Annals of Statistics* 31, 2003. [doi:10.1214/aos/1059655905](https://doi.org/10.1214/aos/1059655905)
* H. E. Daniels, "Tail probability approximations", *International Statistical Review* 55, 1987. [doi:10.2307/1403269](https://doi.org/10.2307/1403269)
* A. Foi, M. Trimeche, V. Katkovnik and K. Egiazarian, "Practical Poissonian-Gaussian noise modeling and fitting for single-image raw-data", *IEEE Trans. Image Processing* 17, 2008. [doi:10.1109/TIP.2008.2001399](https://doi.org/10.1109/TIP.2008.2001399)
* M. J. Johnson and A. S. Willsky, "Bayesian nonparametric hidden semi-Markov models", *Journal of Machine Learning Research* 14, 2013. [arXiv:1203.1365](https://arxiv.org/abs/1203.1365)
* L. Le Cam, "An approximation theorem for the Poisson binomial distribution", *Pacific Journal of Mathematics* 10, 1960. [doi:10.2140/pjm.1960.10.1181](https://doi.org/10.2140/pjm.1960.10.1181)
* R. Lugannani and S. Rice, "Saddle point approximation for the distribution of the sum of independent random variables", *Advances in Applied Probability* 12, 1980. [doi:10.2307/1426607](https://doi.org/10.2307/1426607)
* M. Mäkitalo and A. Foi, "Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise", *IEEE Trans. Image Processing* 22, 2013. [doi:10.1109/TIP.2012.2202675](https://doi.org/10.1109/TIP.2012.2202675)
* S. A. Martucci, "Symmetric convolution and the discrete sine and cosine transforms", *IEEE Trans. Signal Processing* 42, 1994. [doi:10.1109/78.295213](https://doi.org/10.1109/78.295213)
* N. Murata, S. Yoshizawa and S. Amari, "Network information criterion — determining the number of hidden units for an artificial neural network model", *IEEE Trans. Neural Networks* 5, 1994. [doi:10.1109/72.329683](https://doi.org/10.1109/72.329683)
* H. H. Panjer, "Recursive evaluation of a family of compound distributions", *ASTIN Bulletin* 12, 1981. [doi:10.1017/S0515036100006796](https://doi.org/10.1017/S0515036100006796)
* G. Strang, "The discrete cosine transform", *SIAM Review* 41, 1999. [doi:10.1137/S0036144598336745](https://doi.org/10.1137/S0036144598336745)
* Y. W. Teh, M. I. Jordan, M. J. Beal and D. M. Blei, "Hierarchical Dirichlet processes", *Journal of the American Statistical Association* 101, 2006. [doi:10.1198/016214506000000302](https://doi.org/10.1198/016214506000000302)
* M. Unser and P. D. Tafti, *An Introduction to Sparse Stochastic Processes*, Cambridge University Press, 2014. [doi:10.1017/CBO9781107415805](https://doi.org/10.1017/CBO9781107415805)
* D. A. van Dyk and T. Park, "Partially collapsed Gibbs samplers: theory and methods", *Journal of the American Statistical Association* 103, 2008. [doi:10.1198/016214508000000409](https://doi.org/10.1198/016214508000000409)
* H. White, "Maximum likelihood estimation of misspecified models", *Econometrica* 50, 1982. [doi:10.2307/1912526](https://doi.org/10.2307/1912526)
* M. Zhou and L. Carin, "Negative binomial process count and mixture modeling", *IEEE Trans. Pattern Analysis and Machine Intelligence* 37, 2015. [doi:10.1109/TPAMI.2013.211](https://doi.org/10.1109/TPAMI.2013.211)
