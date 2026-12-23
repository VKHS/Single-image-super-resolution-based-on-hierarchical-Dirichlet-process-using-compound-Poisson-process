"""The mathematics of the method as code (docs/11): every theorem has a function here and a check on synthetic data.

laws         Poisson limit, decompounding, tilting and tails, normal limit, offset from cumulants  (Theorems 1-6)
stabilise    the square-root transform matched to the marks, its exact mean and inverse            (Theorem 6)
prior        Haar coefficients of a compound Poisson path, covariance of the prior, marginal steps,
             truncation of the Dirichlet process                                                   (Theorems 7-9, 18)
exact        the posterior of a short sequence by enumeration of its paths                         (Theorem 10)
detect       Bayes factor, price and detection probability of a segment boundary                   (Theorem 12)
risk         folding of the DCT, exact risk of separable up-scalers, optimal filters, sufficient
             statistics, learning curve                                                            (Theorems 13-16)
scales       the gain of the detail bands and its estimate inside the LR image                     (Theorem 19)
noise        dispersion and read noise estimated from one image, Cramer-Rao bound                  (Proposition 17)

The exact sweep of Theorem 11 is the sampler itself: ``dwt_hdpcpp.hdpcpp`` and its C twin ``dwt_hdpcpp.native``.
"""

from . import detect, exact, laws, noise, prior, risk, scales, stabilise

__all__ = ["detect", "exact", "laws", "noise", "prior", "risk", "scales", "stabilise"]
