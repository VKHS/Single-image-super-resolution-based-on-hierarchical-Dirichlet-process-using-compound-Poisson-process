# Contributing

Questions, corrections and extensions are welcome, as an issue or as a pull request. A question about an equation is as
welcome as a line of code.

## Set-up

```bash
git clone https://github.com/VKHS/Single-image-super-resolution-based-on-hierarchical-Dirichlet-process-using-compound-Poisson-process.git hdpcpp
cd hdpcpp
python -m pip install -r requirements-lock.txt      # the pinned packages, or: pip install -e ".[experiments]" for your own versions
python -m pytest -q                                 # about three minutes
python reproduce.py                                 # recompute and compare, a minute or two
```

A C compiler (`cc`, `gcc` or `clang`) makes the sampler 10 to 50 times faster (`results/synthetic/e03_speed.csv`); without one it runs in Python. The MATLAB code
is tested with GNU Octave: `octave --eval "cd matlab/tests; run_all_tests"`.

## What happens with a change

* **The code moved no number.** `python reproduce.py` says so for the quick level, `--level standard` and `--level full` for the rest
  ([chapter 13](docs/13_reproducibility.md)).
* **The code moved a number on purpose.** Run the step that makes it (`python reproduce.py --list`), copy the new tables from
  `reproduced/results/` to `results/`, and run `python python/scripts/make_tables.py`: it writes every table of the README and of the chapters.
  No number in a table is typed by hand. Then read the sentences around the table again.
* **New data, tables or figures** get a tag in [`data/TAGS.csv`](data/TAGS.csv): `synthetic`, `real`, `real+synthetic-noise` or `mixed`.
* **The page of the browser demo** is built: change `web/page.html` or `web/engine.js`, then run `python web/build.py`.
* **A pull request** starts the tests on four systems and, if it touches the code or the results, the standard level of `reproduce.py`.
* **A release** begins with a tag such as `v1.2.0`, set with git or on the page *Releases*. It starts the full level, about two hours. If nothing differs, the
  release gets its part of the [change log](CHANGELOG.md), the package and the report.

## Where to add what

| You want to add | Look at |
|---|---|
| your up-scaler to the comparison | [`examples/benchmark_my_method.py`](examples/benchmark_my_method.py); nothing in the package has to change |
| a law of the segment lengths | `HDPCPP.duration_tables` and `sample_params` in [`hdpcpp.py`](python/dwt_hdpcpp/hdpcpp.py), `poisson/renewal.py`, and `hdpcpp_kernel.c` for the C sampler |
| a mark of the compound Poisson process | [`poisson/compound.py`](python/dwt_hdpcpp/poisson/compound.py): sampler, moments and characteristic function; scenario S5 then checks it |
| a noise model of a camera | `CompoundNoise` in [`theory/stabilise.py`](python/dwt_hdpcpp/theory/stabilise.py): the matched transform follows from the moments of the marks |
| a random field with a known covariance | [`synthetic/fields.py`](python/dwt_hdpcpp/synthetic/fields.py): sampler and correlation; experiment E0 then checks it |
| an experiment | a pair of functions (tasks, one task) in [`synthetic/studies.py`](python/dwt_hdpcpp/synthetic/studies.py), one line in `STUDIES`, one step in [`reproduce.py`](reproduce.py) |
| a theorem | statement and proof in [chapter 11](docs/11_mathematics.md), the function in [`theory/`](python/dwt_hdpcpp/theory), the check in `python/tests/test_theory.py` |

## Ideas for a fork

None of this exists in the repository yet.

1. **×4 up-scaling.** `modulated_bank` builds an even bank for any factor; the start filter, the models and the protocol for ×4 are missing.
2. **Other degradations.** The filter learning takes any LR–HR pairs. A Gaussian blur, a JPEG round trip or the optics of a real camera only
   need a new function in `degradation.py`.
3. **Counts instead of grey values.** `segment` assumes Gaussian noise. A Poisson emission with a gamma prior would segment event counts, a
   Bernoulli emission would segment on/off data.
4. **Several channels.** The same change points in several signals with different levels: a multivariate emission in `hdpcpp.py`.
5. **A faster detail path.** `InterscaleModel.predict` spends the time on the gate of 4 × 32 Gaussian components. A tree over the atoms, Numba,
   JAX or WebGPU for the browser demo.
6. **Variational inference** for the mixture of the detail path, compared with the Gibbs sampler on the synthetic images.
7. **Video.** The self-validation works across scales; the previous frame is another place where the answer is known.
8. **Colour noise.** The denoiser works on the luma; a camera with a Bayer pattern has compound Poisson noise in each raw channel.
9. **Another language.** `matlab/tests/golden` has inputs and outputs of every deterministic stage: a test suite for a port to Julia, R or Rust.

If you start one of these, open an issue, so that others can join.

## Style

Code that reads like the mathematics it implements; a docstring that says what a function returns and where the formula stands; lines of at
most 130 characters. Text in plain words.
