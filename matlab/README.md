# MATLAB implementation

Base MATLAB (R2016b or newer) or GNU Octave 6+; no toolbox. See
[docs/08_matlab_guide.md](../docs/08_matlab_guide.md).

```matlab
>> cd matlab; setup_paths
>> demo_quickstart        % x2 up-scaling with the bundled model
>> demo_walkthrough       % the method step by step
>> demo_train             % train on the T91 image bank (after python/scripts/fetch_data.py)
>> run_all_tests          % parity with Python + smoke test
```

| Folder | Contents |
|---|---|
| `core/` | `hc_*` functions: filters, DWT operators, degradations, metrics, HDP-CPP sampler, filter learning, inter-scale training and prediction, denoising, up-scaling |
| `demos/` | quick start, walkthrough, training |
| `tests/` | `test_parity.m` (golden vectors written by `python/scripts/export_matlab.py`), `smoke_test.m`, `run_all_tests.m` |

The bundled models are read from `models/hdpcpp_<degradation>_x<s>.mat`.
