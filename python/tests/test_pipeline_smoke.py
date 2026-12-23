"""Smoke tests: the whole method end to end, the bundled models and the command line."""

import numpy as np
import pytest

from dwt_hdpcpp import Model, ModelConfig, cli
from dwt_hdpcpp.baselines import upscale as baseline
from dwt_hdpcpp.datasets import REPO_ROOT, example_image, lr_hr
from dwt_hdpcpp.degradation import quantize
from dwt_hdpcpp.imageio_utils import load_rgb, load_y, save_gray, upscale_color
from dwt_hdpcpp.metrics import psnr


def _tiny_config(scale, degradation):
    # the filter keeps the 100 sweeps per pair of ``fast``: after 30, one chain in eight has not yet given the
    # transition coefficient an atom of its own
    cfg = ModelConfig.fast(scale, degradation)
    cfg.interscale.n_per_relation = 4000
    cfg.interscale.sweeps = 10
    cfg.interscale.burn_in = 5
    cfg.interscale.keep = 2
    cfg.interscale.K = 8
    return cfg


@pytest.mark.parametrize("scale,degradation", [(2, "ideal"), (2, "bicubic"), (3, "ideal")])
def test_train_and_upscale_end_to_end(small_gallery, tmp_path, scale, degradation):
    pairs = small_gallery(scale, degradation, n=4, size=72 if scale == 2 else 108)
    model = Model.train(pairs, _tiny_config(scale, degradation))
    X, Y = lr_hr(example_image("coffee")[:150, :210], scale, degradation)
    ll = quantize(model.upscale(X, details=False))
    full = quantize(model.upscale(X))
    assert ll.shape == Y.shape == full.shape
    assert np.isfinite(full).all() and model.last_rho.shape == (scale * scale - 1,)
    assert np.all((model.last_rho >= 0) & (model.last_rho <= 1))
    assert psnr(Y, ll, scale) > psnr(Y, quantize(baseline(X, scale, "bicubic")), scale)
    path = tmp_path / "m.npz"
    model.save(path)
    again = Model.load(path)
    assert np.array_equal(quantize(again.upscale(X)), full)


def test_odd_sizes_and_colour(small_gallery):
    model = Model.train(small_gallery(2, "ideal", n=3, size=64), _tiny_config(2, "ideal"))
    X = example_image("text")[:37, :51]
    assert model.upscale(X).shape == (74, 102)
    rgb = load_rgb(REPO_ROOT / "data" / "test_images" / "color" / "coffee.png")[:40, :60]
    assert upscale_color(model, rgb).shape == (80, 120, 3)


def test_noisy_input_is_denoised(small_gallery):
    from dwt_hdpcpp.degradation import compound_poisson_noise
    model = Model.train(small_gallery(2, "ideal", n=3, size=64), _tiny_config(2, "ideal"))
    X, Y = lr_hr(example_image("camera"), 2, "ideal")
    Xn = compound_poisson_noise(X, 1.0, rng=np.random.default_rng(0))
    plain = psnr(Y, quantize(model.upscale(Xn)), 2)
    clean = psnr(Y, quantize(model.upscale(Xn, noise={"a": 1.0})), 2)
    assert clean > plain + 1.0


BUNDLED = sorted((REPO_ROOT / "models").glob("hdpcpp_*_x*.npz"))


@pytest.mark.skipif(not BUNDLED, reason="no bundled models")
@pytest.mark.parametrize("path", BUNDLED, ids=lambda p: p.stem)
def test_bundled_models_beat_bicubic(path):
    model = Model.load(path)
    s, deg = model.scale, model.meta["degradation"]
    X, Y = lr_hr(example_image("astronaut"), s, deg)
    out = quantize(model.upscale(X))
    assert psnr(Y, out, s) > psnr(Y, quantize(baseline(X, s, "bicubic")), s) + 0.2


@pytest.mark.skipif(not BUNDLED, reason="no bundled models")
def test_command_line(tmp_path, capsys):
    src = REPO_ROOT / "data" / "test_images" / "horse.png"
    out = tmp_path / "horse_x2.png"
    assert cli.main(["upscale", str(src), str(out), "--scale", "2"]) == 0
    assert load_y(out).shape[0] == 2 * load_y(src).shape[0]
    assert cli.main(["evaluate", str(src), "--scale", "2"]) == 0
    assert "HDP-CPP" in capsys.readouterr().out
    assert cli.main(["info", "--scale", "3"]) == 0
    save_gray(tmp_path / "x.png", np.zeros((8, 8)))
