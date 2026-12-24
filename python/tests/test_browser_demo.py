"""The browser demo: its JavaScript engine gives the image of the Python package (needs Node.js)."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from dwt_hdpcpp import Model
from dwt_hdpcpp.datasets import example_image
from dwt_hdpcpp.degradation import bicubic_degrade, modcrop, quantize, rgb_to_ycbcr, ycbcr_to_rgb
from dwt_hdpcpp.imageio_utils import load_rgb
from dwt_hdpcpp.metrics import psnr
from dwt_hdpcpp.paths import REPO_ROOT, TEST_IMAGES
from dwt_hdpcpp.resize import imresize

node = shutil.which("node")
pytestmark = pytest.mark.skipif(node is None, reason="needs Node.js")
sys.path.insert(0, str(REPO_ROOT / "web"))

SCRIPT = """
const fs = require("fs"), H = require(process.argv[1]), q = JSON.parse(fs.readFileSync(0, "utf8"));
const img = a => ({ r: a.length, c: a[0].length, d: Float64Array.from(a.flat()) });
const list = X => { const o = []; for (let i = 0; i < X.r; i++) o.push(Array.from(X.d.subarray(i * X.c, (i + 1) * X.c))); return o; };
const out = {};
if (q.model) { const t = H.upscale(img(q.x), H.decode(q.model)); out.y = list(t.image); out.rho = t.rho; }
if (q.resize) out.y = list(H.resize(img(q.x), q.resize));
if (q.psnr) out.psnr = H.psnr(img(q.x), img(q.psnr), q.border);
if (q.rgba) { const [Y, U, V] = H.fromRGBA(q.rgba, q.r, q.c); out.ycc = [Y, U, V].map(list); out.back = Array.from(H.toRGBA(Y, U, V)); }
process.stdout.write(JSON.stringify(out));
"""


def js(**q) -> dict:
    run = subprocess.run([node, "-e", SCRIPT, str(REPO_ROOT / "web" / "engine.js")], input=json.dumps(q), capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize("scale", [2, 3])
def test_engine_gives_the_image_of_the_package(scale):
    from build import model_data
    X = quantize(bicubic_degrade(modcrop(example_image("camera")[80:220, 180:331], scale), scale))
    model = Model.bundled(scale, "bicubic")
    Y = model.upscale(X)
    out = js(model=model_data(scale), x=X.tolist())
    y = np.array(out["y"])
    assert y.shape == Y.shape and np.allclose(out["rho"], model.last_rho, atol=1e-5)
    assert np.abs(y - Y).max() < 2e-3                                               # grey levels; the page stores 32-bit numbers
    assert np.mean(quantize(y) == quantize(Y)) > 0.999


@pytest.mark.parametrize("factor", [2, 3, 1 / 2, 1 / 3])
def test_resize_is_the_one_of_the_package(factor):
    X = example_image("coins")[:42, :54]
    assert np.allclose(js(x=X.tolist(), resize=factor)["y"], imresize(X, factor, "bicubic"), atol=1e-9)


def test_colour_and_psnr():
    rgb = load_rgb(TEST_IMAGES / "color" / "coffee.png")[100:120, 200:230]
    rgba = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255.0)], axis=-1)
    out = js(rgba=rgba.ravel().tolist(), r=20, c=30, x=[[0.0]])
    assert np.allclose(np.moveaxis(np.array(out["ycc"]), 0, -1), rgb_to_ycbcr(rgb), atol=1e-9)
    back = np.array(out["back"], dtype=float).reshape(20, 30, 4)[..., :3]
    assert np.array_equal(back, quantize(ycbcr_to_rgb(rgb_to_ycbcr(rgb)))) and np.array_equal(back, rgb)
    a, b = example_image("coins")[:40, :50], example_image("coins")[1:41, :50]
    assert js(x=a.tolist(), psnr=b.tolist(), border=2)["psnr"] == pytest.approx(psnr(a, b, 2), abs=1e-9)


def test_page_agrees_with_its_sources():
    run = subprocess.run([sys.executable, str(REPO_ROOT / "web" / "build.py"), "--check"], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_what_counts_as_the_same_page():
    from build import OUT, agree
    page = OUT.read_text(encoding="utf-8")
    k = page.index('"bank":[[') + len('"bank":[[')
    number = page[k:page.index(",", k)]
    assert agree(page, page.replace(number, repr(float(number) + 1e-16), 1))                                  # the last digit
    assert not agree(page, page.replace(number, repr(float(number) + 1e-3), 1))
    w = page.index('"weights":"') + len('"weights":"') + 100
    assert not agree(page, page[:w] + ("A" if page[w] != "A" else "B") + page[w + 1:])                        # one weight
    assert not agree(page, page.replace("<title>", "<title>x", 1))
