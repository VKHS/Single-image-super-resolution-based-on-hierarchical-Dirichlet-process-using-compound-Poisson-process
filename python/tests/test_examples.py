"""The scripts of examples/ and the notebook run and give what they say."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from dwt_hdpcpp.datasets import example_image
from dwt_hdpcpp.evaluation import compare, load_method
from dwt_hdpcpp.imageio_utils import load_rgb, save_gray
from dwt_hdpcpp.paths import REPO_ROOT

EXAMPLES = REPO_ROOT / "examples"


def run(name, *args, cwd):
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "python"), PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, str(EXAMPLES / name), *map(str, args)], cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_upscale_photo(tmp_path):
    save_gray(tmp_path / "a.png", example_image("coins")[:48, :60])
    assert "enlarged x2" in run("upscale_photo.py", tmp_path / "a.png", cwd=tmp_path)
    for name in ("hdpcpp", "bicubic"):
        assert load_rgb(tmp_path / "example_output" / f"a_x2_{name}.png").shape == (96, 120, 3)


def test_benchmark_my_method():
    name, fn = load_method(f"{EXAMPLES / 'benchmark_my_method.py'}:sharpened_bicubic")
    r = compare({name: fn}, [[("coins", example_image("coins")[:96, :96])]])
    assert r.mean("images", name)["psnr"] > r.mean("images", "bicubic")["psnr"]


def test_segment_signal(tmp_path):
    y = np.repeat([3.0, 8.0], 30) + np.random.default_rng(0).standard_normal(60)
    (tmp_path / "v.csv").write_text("value\n" + "\n".join(f"{v:.4f}" for v in y) + "\n")
    out = run("segment_signal.py", tmp_path / "v.csv", cwd=tmp_path)
    assert "change at 30" in out or "change at 29" in out or "change at 31" in out


def test_denoise_low_light(tmp_path):
    lines = {s.strip().rsplit("  ", 1)[0].strip(): float(s.split()[-2]) for s in run("denoise_low_light.py", cwd=tmp_path).splitlines() if s.endswith("dB")}
    known, blind = lines["HDP-CPP, noise law of the camera"], lines["HDP-CPP, noise estimated from the image"]
    assert min(known, blind) > lines["bicubic interpolation"] + 2.0 and abs(known - blind) < 0.3


def test_train_on_your_images(tmp_path):
    (tmp_path / "photos").mkdir()
    for n in ("camera", "coins", "text"):
        save_gray(tmp_path / "photos" / f"{n}.png", example_image(n)[:128, :128])
    out = run("train_on_your_images.py", tmp_path / "photos", cwd=tmp_path)
    assert "learned" in out and (tmp_path / "example_model.npz").is_file()


def test_notebook(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    monkeypatch.chdir(tmp_path)
    nb = json.loads((REPO_ROOT / "notebooks" / "quickstart.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert cells[0].startswith("%pip install") and len(cells) == 7
    space = {"example_coins": example_image("coins")[:64, :64]}
    for c in cells[1:]:
        exec(compile(c.replace('banks="test_images"', 'banks=[[("coins", example_coins)]]'), "cell", "exec"), space)
    assert [t for t, _ in space["s"].changes()][0] == 40
