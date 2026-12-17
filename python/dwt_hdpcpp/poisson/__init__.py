"""The Poisson family, from the Poisson process to the compound Poisson process of the HDP-CPP.

Modules (scenarios of docs/10_poisson_family.md)

processes   S1 homogeneous, S2 inhomogeneous, S3 spatial Poisson processes and photon-limited
            imaging, S4 superposition, thinning and marking
compound    S5 compound Poisson process: mark families, cumulants, Panjer recursion, FFT law,
            Tweedie, Polya-Aeppli, negative binomial and Skellam laws
mixed       S6 mixed Poisson laws, Cox processes (log-Gaussian), compound Cox
shot_noise  S7 filtered Poisson process, Campbell's theorem, PSF shot noise in the plane
levy        S8 gamma process as a limit of CPPs, normalised gamma = Dirichlet process
hawkes      S9 Hawkes process (Ogata thinning, branching), Borel clusters, afterpulsing
renewal     S10 discrete renewal processes - the Poisson, negative-binomial and geometric steps
imaging     S11 image-formation noise models and their variance-stabilising transforms
scenarios   the eleven scenarios with closed-form checks (run by the smoke tests)
"""

from . import compound, hawkes, imaging, levy, mixed, processes, renewal, scenarios, shot_noise

__all__ = ["compound", "hawkes", "imaging", "levy", "mixed", "processes", "renewal", "scenarios", "shot_noise"]
