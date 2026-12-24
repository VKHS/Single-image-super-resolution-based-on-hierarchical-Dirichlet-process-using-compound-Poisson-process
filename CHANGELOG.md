# Changes

## 1.2.0

**Reproducible with one command.** `python reproduce.py` recomputes the published numbers, models and figures in a copy of the repository and compares
them value by value with the published files ([chapter 13](docs/13_reproducibility.md)). The versions are pinned with checksums
(`requirements-lock.txt`), the 310 fetched images are checked by SHA-256, the figures no longer depend on the fonts and settings of the machine,
and there is a container (`Dockerfile`). GitHub runs the tests on Linux, ARM, macOS and Windows with every push, the standard level of the reproduction with every
change of the code, and the full level with every release.

**Easier to try and to reuse.**

* a demo in the browser ([`docs/demo`](docs/demo/index.html)): the up-scaling in JavaScript, checked against the Python package;
* a notebook for Colab, five example scripts, and `pip install` from GitHub with the models inside the package;
* `dwt-hdpcpp benchmark` and `dwt_hdpcpp.evaluation.compare` score any up-scaler with the protocol of the repository;
* `dwt-hdpcpp train --images FOLDER` learns a model from your own pictures;
* `dwt_hdpcpp.segment` finds the change points of any signal with the sampler of the method.

**Corrected.** The noise removal decomposed the image with the learned filter bank. That bank amplifies on purpose, so the noise was subtracted more than once: a
little too much with the models for the ideal degradation, and so much with those for bicubic LR images that the noise grew. The noise removal now uses the
tight frame closest to the learned bank ([Proposition 20](docs/11_mathematics.md#1120-the-tight-frame-next-to-the-learned-bank)). It gains up to 0.5 dB with the first and 0.8 to 6.2 dB
with the second kind of models; the tables on noise in chapters 5, 10 and 12 are measured again. `denoise(..., tight=False)` gives the old behaviour.

The samplers draw gamma and Poisson variates whose parameters can be as large as 10²⁰⁰ (the tables of a state with a tiny weight). The accept-reject tests for them subtracted huge numbers
that are nearly equal, so rounding decided, and after some thousand sweeps of the exact update a chain on another machine was another chain: equally valid draws, but not the published numbers.
The first run of all steps on four systems found this. The tests now keep their relative precision, in C, Python and MATLAB. With an artificial error in the last digit of every logarithm and
exponential, twelve chains of a million sweeps stay together to nine digits. Everything that uses the exact update is computed again (parts of experiments E3, E4, E5, E7 and E10).

The least-squares fit of a training pair stopped when the squared error no longer fell, which near the minimum is decided by rounding: its eighth digit depended on the processor. On ARM, macOS and
Windows that was enough to send the chain of the detail operators on another path in one of 28 trainings. The fit now ends with Gauss–Newton steps without that test, and its coefficients
are the same to 14 digits everywhere. The four models trained on photographs do not change.

The noise estimated from an image without noise ran towards zero and stopped at a value such as 10⁻⁵ that rounding decided about. An estimate below the rounding of an image to grey levels is now zero, and
`noise="auto"` leaves such an image as it is.

The MATLAB sampler could stand still in GNU Octave, in a sweep in which a state gets a tiny weight: `psi` of Octave adds 1/k up to its argument, here up to 10¹⁴. The number of tables
now comes from the asymptotic series.

**Changed.**

* The command line assumes LR images from bicubic down-sampling (`--degradation bicubic`), the usual case, and keeps colour images in colour. The library
  function `Model.bundled` does the same.
* `pyproject.toml` is in the root of the repository: `pip install .` in place of `pip install ./python`.
* `python -m dwt_hdpcpp fetch` fetches the image banks; `python/scripts/fetch_data.py` calls it.
* The C sampler is compiled without fused multiply-add, so that ARM and Intel processors compute the same.

## 1.1.0

* **Mathematics with proofs** ([chapter 11](docs/11_mathematics.md)): 19 results, from the Poisson limit to self-validation across scales, each with a function in
  `dwt_hdpcpp.theory` and a check.
* **Tagged synthetic data** ([chapter 12](docs/12_synthetic_data.md)): 68 images and random fields with a known covariance, twelve experiments, four models trained
  on synthetic images only. Every data file, table row, model and figure carries a tag.
* The sampler in C (`engine="native"`), noise laws with matched transforms, noise estimated from one image (`noise="auto"`), corrected gains of the detail
  bands (`gains="three-scales"`, `"calibrated"`).
* Corrected: the update of the concentrations in the Gibbs sweep, which biased the posterior (`exact_hyper=False` keeps the old one; the learned filters are the
  same), and the infinite weight of an image without an edge in the filter learning.

## 1.0.0

* The method of the article in Python and MATLAB for ×2 and ×3, four trained models, measurements on Set5, Set14, BSD100 and Urban100, an ablation study,
  chapters 1 to 9.
* Added afterwards: the Poisson family ([chapter 10](docs/10_poisson_family.md)), eleven scenarios with closed-form checks, negative-binomial segment lengths, six
  noise models; the inverse of the Anscombe transform held at zero for dark pixels.
