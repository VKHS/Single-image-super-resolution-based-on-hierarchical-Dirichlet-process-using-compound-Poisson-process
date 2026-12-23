# Python implementation

Package `dwt_hdpcpp` (NumPy, SciPy, Pillow). See [docs/07_python_guide.md](../docs/07_python_guide.md).

```bash
python -m pip install -e "python[experiments]"
python -m dwt_hdpcpp upscale data/test_images/camera.png camera_x2.png --scale 2
python -m pytest python/tests -q
```

| Module | Contents |
|---|---|
| `filters.py` | symmetric s-band scaling filters, frequency-domain coefficients, Daub-8 start, two-state seed, modulated bank |
| `dwt.py` | sparse analysis operators, 2D-DWT, wavelet zero padding, two-level decomposition |
| `degradation.py` | ideal-LPF (DCT) and bicubic degradations, compound-Poisson noise, colour conversions |
| `resize.py` | MATLAB-compatible `imresize` |
| `hdp.py` | weak-limit HDP machinery: NIG posteriors, CRT counts, exact concentration updates |
| `hdpcpp.py` | the HDP-CPP (HDP hidden semi-Markov model with Poisson steps) and its blocked Gibbs sampler |
| `filter_learning.py` | highest-PSNR coefficients per pair (Levenberg-Marquardt), sequential HDP-CPP learning |
| `interscale.py` | inter-scale HDP mixture of Gaussian operators, least-squares sub-band targets |
| `denoise.py` | generalised Anscombe transform, two-state shrinkage, post-filter |
| `model.py` | `Model`: training, up-scaling with self-validation and (blind) noise removal, storage |
| `native/` | the sampler in C, compiled on first use; tests of invariance (Geweke's chain, independent runs) |
| `poisson/` | the Poisson family of [chapter 10](../docs/10_poisson_family.md) |
| `theory/` | the theorems of [chapter 11](../docs/11_mathematics.md): exact risk, optimal filters, sufficient statistics, matched transforms, exact posterior, price of a boundary, blind noise |
| `synthetic/` | tagged synthetic images, random fields with known covariance, the experiments of [chapter 12](../docs/12_synthetic_data.md) |
| `baselines.py`, `metrics.py`, `datasets.py`, `imageio_utils.py`, `cli.py` | baselines, PSNR/SSIM, image banks, I/O, command line |
| `scripts/` | data fetching, training, experiments (`run_experiments`, `run_poisson`, `run_synthetic`), figures, diagrams, tables, MATLAB export |
| `tests/` | unit, sampler-correctness and smoke tests |
