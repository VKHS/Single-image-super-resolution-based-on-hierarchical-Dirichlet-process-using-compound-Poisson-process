"""Chapter 12: the synthetic images, their tags, and a small run of every experiment."""

import csv

import numpy as np
import pytest

from dwt_hdpcpp import Model, native, synthetic
from dwt_hdpcpp.degradation import quantize
from dwt_hdpcpp.synthetic import dataset, studies, tags
from dwt_hdpcpp.synthetic.fields import Field


# ------------------------------------------------------------------------- tags
def test_every_data_result_model_and_figure_file_has_a_tag():
    missing = [str(p) for p in tags.files() if tags.tag_of(p) not in tags.TAGS]
    assert not missing, missing


def test_result_tables_carry_the_tag_column():
    for p in tags.files():
        rel = p.relative_to(tags.REPO_ROOT).as_posix()
        if p.suffix != ".csv" or not rel.startswith(("results/", "data/synthetic")):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        got = {r["data_tag"] for r in rows}
        want = tags.tag_of(p)
        assert got <= set(tags.ROW_TAGS), rel
        assert (len(got) > 1 or want == "mixed") if want == "mixed" else got == {want}, rel


def test_figures_say_what_they_were_drawn_from():
    """The tag inside a PNG is the one of the registry; every figure of chapters 10 to 12 has it."""
    inside = 0
    for p in tags.files():
        rel = p.relative_to(tags.REPO_ROOT).as_posix()
        if p.suffix != ".png" or not rel.startswith("docs/figures/"):
            continue
        t = tags.read_png_tags(p).get("data_tag")
        assert t is None or t == tags.tag_of(p), rel
        assert t is not None or not rel.startswith(("docs/figures/synthetic", "docs/figures/poisson")), rel
        inside += t is not None
    assert inside >= 23


def test_synthetic_images_are_named_and_tagged():
    rows = synthetic.manifest()
    assert len(rows) == 28 + 36 + 4
    for r in rows:
        p = dataset.ROOT / r["file"]
        t = tags.read_png_tags(p)
        assert p.name.startswith("syn_") and r["data_tag"] == t["data_tag"] == "synthetic" and synthetic.is_synthetic(p)
        assert t["family"] == r["family"] and t["seed"] == r["seed"] and int(r["clipped_pixels"]) == 0
    assert synthetic.tag_of(tags.REPO_ROOT / "data/test_images/camera.png") == "real"
    assert synthetic.is_synthetic("data/test_images/zoneplate.png") or synthetic.is_synthetic(
        tags.REPO_ROOT / "data/test_images/zoneplate.png")


def test_a_copied_file_keeps_its_tag(tmp_path):
    src = dataset.ROOT / dataset.manifest("charts")[0]["file"]
    dst = tmp_path / "renamed.png"
    dst.write_bytes(src.read_bytes())
    assert synthetic.tag_of(dst) == "synthetic"


def test_the_images_are_reproduced_from_the_manifest():
    import hashlib
    rows = {r["file"]: r for r in synthetic.manifest()}
    for e in dataset.entries()[::9]:
        img = quantize(dataset.generate(e)).astype(np.uint8)
        assert hashlib.sha256(img.tobytes()).hexdigest() == rows[dataset.file_name(e)]["sha256_pixels"]


# ------------------------------------------------------------------------- fields
@pytest.mark.parametrize("name", ["lines", "grid", "leaves", "boolean", "shot", "cluster", "gauss-lines"])
def test_covariance_of_the_random_fields(name):
    if name == "leaves":
        f = Field("leaves", {"rmin": 2.0, "rmax": 20.0})
    else:
        f = studies.study_fields()[name]
    rng, n, lags = np.random.default_rng(3), 64, ((0, 1), (3, 2), (0, 10))
    c = []
    for _ in range(200):
        z = f.sample((n, n), rng) - f.mean
        c.append([np.mean(z[:n - dy, :n - dx] * z[dy:, dx:]) for dy, dx in lags])
    c = np.array(c)
    ex = np.array([float(f.covariance(dx, dy)) for dy, dx in lags])
    assert np.all(np.abs(c.mean(axis=0) - ex) < 5 * c.std(axis=0, ddof=1) / np.sqrt(len(c)))


# ------------------------------------------------------------------------- experiments
NEEDS_BANKS = {"e03-filters", "e03-atoms", "e06-filters", "e06-spectrum", "e07-gallery",
               "e07-weights", "e11-real"}


@pytest.mark.parametrize("key", list(studies.STUDIES))
def test_every_experiment_runs(key):
    if not native.available():
        pytest.skip("no C compiler")
    tasks, fn, _file, tag = studies.STUDIES[key]
    if key in NEEDS_BANKS and not (tags.REPO_ROOT / "data" / "external" / "T91").exists():
        pytest.skip("needs the fetched image banks")
    rows = fn(tasks(0.01)[0])
    assert rows and all(isinstance(r, dict) for r in rows)
    assert (tag(rows[0]) if callable(tag) else tag) in tags.ROW_TAGS
    for r in rows:
        assert all(np.isfinite(v) for v in r.values() if isinstance(v, (float, np.floating)))


def test_training_on_synthetic_images_only():
    """The synthetic gallery is a drop-in for T91: a small model beats the Daub-8 start on a photograph."""
    from dwt_hdpcpp import ModelConfig, psnr
    from dwt_hdpcpp.datasets import example_image, lr_hr
    cfg = ModelConfig.fast(2, "ideal")
    cfg.details, cfg.filter.engine = False, "native" if native.available() else "python"
    m = Model.train(synthetic.gallery(2, "ideal")[:8], cfg)
    X, Y = lr_hr(example_image("camera"), 2, "ideal")
    assert psnr(Y, quantize(m.upscale(X)), 2) > psnr(Y, quantize(Model.start(2).upscale(X)), 2) + 0.2


def test_blind_and_matched_noise_removal(rng):
    from dwt_hdpcpp import psnr
    from dwt_hdpcpp.datasets import lr_hr
    from dwt_hdpcpp.theory.stabilise import CompoundNoise
    m = studies.bundled("ideal", 2)
    X, Y = lr_hr(synthetic.load("test", "lines")[0][1], 2, "ideal")
    law = CompoundNoise("exponential", {"g": 1.0}, 3.0)
    Xn = law.sample(X, rng)
    p = {k: psnr(Y, quantize(m.upscale(Xn, noise=v)), 2)
         for k, v in (("none", None), ("known", {"a": 2.0, "sigma_r": 3.0}), ("matched", law), ("blind", "auto"))}
    assert abs(m.last_noise["a"] - 2.0) < 0.4
    assert min(p["known"], p["matched"], p["blind"]) > p["none"] + 2.0 and abs(p["blind"] - p["known"]) < 0.5
