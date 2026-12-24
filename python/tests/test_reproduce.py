"""Tests of reproduce.py: every published result has a step that makes it, and the comparison finds a changed value."""

import importlib.util
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from dwt_hdpcpp.paths import REPO_ROOT


@pytest.fixture(scope="module")
def rep():
    spec = importlib.util.spec_from_file_location("reproduce", REPO_ROOT / "reproduce.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["reproduce"] = module
    spec.loader.exec_module(module)
    return module


def test_every_published_result_has_a_step(rep):
    made = {f for s in rep.STEPS for f in rep.published(s)}
    results = {p.relative_to(REPO_ROOT).as_posix() for pattern in ("results/*.csv", "results/poisson/*.csv", "results/synthetic/*.csv",
               "models/*.npz", "models/*.mat", "matlab/tests/golden/*.mat", "data/synthetic/**/*.*", "docs/figures/**/*.*") for p in REPO_ROOT.glob(pattern)}
    assert len(results) > 200 and not results - made
    assert all(rep.matching(m) for s in rep.STEPS for m in s.makes)                  # and no step names a file that is not there


def test_steps_are_consistent(rep):
    names = [s.name for s in rep.STEPS]
    assert len(set(names)) == len(names)
    level = {s.name: rep.LEVELS.index(s.level) for s in rep.STEPS}
    for s in rep.STEPS:
        assert all(level[a] <= level[s.name] for a in s.after)
        assert not s.needs or s.level != "quick"                                     # quick downloads nothing
        assert (REPO_ROOT / s.command[0]).is_file()


def test_pinned_versions(rep):
    pin = rep.pinned()
    assert {"numpy", "scipy", "pillow", "matplotlib", "pytest"} <= set(pin)
    assert not rep.unpinned({p: pin[p] for p in ("numpy", "scipy", "pillow", "matplotlib")})
    assert rep.unpinned(dict(pin, numpy="1.0")) == [f"numpy 1.0 instead of {pin['numpy']}"]


@pytest.mark.parametrize("text,status", [
    ("name,psnr,seconds\nSet5,33.1234,1.0\n", "identical"),
    ("name,psnr,seconds\nSet5,33.1234,9.9\n", "identical"),          # times are not compared
    ("name,psnr,seconds\nSet5,33.1238,1.0\n", "equal"),              # 0.0004 dB
    ("name,psnr,seconds\nSet5,33.1334,1.0\n", "DIFFERENT"),          # 0.01 dB
    ("name,psnr,seconds\nSet14,33.1234,1.0\n", "DIFFERENT"),
    ("name,psnr,seconds\n", "DIFFERENT"),
    ("name,psnr\nSet5,33.1234\n", "DIFFERENT"),
    ("name,psnr,seconds\nSet5,nan,1.0\n", "DIFFERENT"),
])
def test_comparison_of_tables(rep, tmp_path, text, status):
    (tmp_path / "ref.csv").write_text("name,psnr,seconds\nSet5,33.1234,1.0\n")
    (tmp_path / "new.csv").write_text(text)
    r = rep.compare(tmp_path / "new.csv", tmp_path / "ref.csv", "results/a.csv")
    assert r.status == status and (status != "DIFFERENT" or r.worst)


def test_comparison_of_numbers_inside_a_cell(rep, tmp_path):
    ref, new = tmp_path / "ref.csv", tmp_path / "new.csv"
    ref.write_text('tag,h,params\nx2,1 0.5 -0.25,"{""tau"": 0.1}"\n')
    for text, status in (('tag,h,params\nx2,1 0.5000001 -0.25,"{""tau"": 0.10000000000000002}"\n', "equal"),
                         ('tag,h,params\nx2,1 0.6 -0.25,"{""tau"": 0.1}"\n', "DIFFERENT"),
                         ('tag,h,params\nx3,1 0.5 -0.25,"{""tau"": 0.1}"\n', "DIFFERENT")):
        new.write_text(text)
        assert rep.compare(new, ref, "results/a.csv").status == status
    ref.write_text("psnr,ssim\n30.0,0.9\n31.0,0.8\n")                             # a missing value is not hidden by a later rounding
    new.write_text("psnr,ssim\nnan,0.9\n31.0001,0.8\n")
    assert rep.compare(new, ref, "results/a.csv").status == "DIFFERENT"


def test_comparison_of_models_and_images(rep, tmp_path):
    a = np.linspace(-1, 1, 12).reshape(3, 4)
    np.savez(tmp_path / "ref.npz", h=a, meta='{"scale": 2, "seconds": 1.5}')
    for change, meta, status in ((0.0, '{"scale": 2, "seconds": 7.0}', "identical"), (1e-9, '{"scale": 2, "seconds": 1.5}', "equal"),
                                 (1e-3, '{"scale": 2, "seconds": 1.5}', "DIFFERENT"), (0.0, '{"scale": 3, "seconds": 1.5}', "DIFFERENT")):
        np.savez(tmp_path / "new.npz", h=a + change, meta=meta)
        assert rep.compare(tmp_path / "new.npz", tmp_path / "ref.npz", "models/a.npz").status == status
    for x, y, status in ((np.nan, np.nan, "identical"), (np.nan, 0.5, "DIFFERENT"), (0.5, np.nan, "DIFFERENT"), (np.inf, 0.5, "DIFFERENT")):
        for name, v in (("ref", x), ("new", y)):                                     # one entry without a value on one side only
            b = a.copy()
            b[1, 1], b[0, 0] = v, b[0, 0] + (1e-12 if name == "new" and status == "DIFFERENT" else 0.0)
            np.savez(tmp_path / f"{name}.npz", h=b)
        assert rep.compare(tmp_path / "new.npz", tmp_path / "ref.npz", "models/a.npz").status == status
    x = np.zeros((8, 8), dtype=np.uint8)
    Image.fromarray(x).save(tmp_path / "ref.png")
    y = x.copy()
    y[3, 3] = 1
    Image.fromarray(y).save(tmp_path / "new.png")
    assert rep.compare(tmp_path / "ref.png", tmp_path / "ref.png", "data/synthetic/a.png").status == "identical"
    assert rep.compare(tmp_path / "new.png", tmp_path / "ref.png", "data/synthetic/a.png").status == "DIFFERENT"     # data: every pixel
    assert rep.compare(tmp_path / "new.png", tmp_path / "ref.png", "docs/figures/a.png").status == "equal"           # a drawing: on average
    assert rep.compare(tmp_path / "none.png", tmp_path / "ref.png", "docs/figures/a.png").status == "missing"


def test_reports_of_several_machines(rep, tmp_path):
    """--combine: a column for each machine, a line for each file or pattern of the steps that ran."""
    env = {"python": "3.13.0", "numpy": "2.5.3", "scipy": "1.18.1", "pillow": "13.0.0", "matplotlib": "3.11.2", "cores": 4, "compiler": None}
    models = rep.matching("models/*.mat")
    files = []
    for system, processor, status in (("Linux-7.0-x86_64", "x86_64", "identical"), ("macOS-26.7.3-arm64", "arm64", "equal")):
        made = [rep.Result(f, status if i == 0 else "identical", 10, ratio=0.25 if status == "equal" and i == 0 else 0.0) for i, f in enumerate(models)]
        report = {"environment": {**env, "system": system, "processor": processor}, "seconds": 90, "steps": [
            {"step": "tables", "status": "identical", "results": []}, {"step": "matlab-files", "status": status, "results": [vars(r) for r in made]}]}
        files.append(tmp_path / f"{processor}.json")
        files[-1].write_text(json.dumps(report))
    text = rep.combine(files)
    n = len(models)
    assert text.startswith("|  | Linux x86-64 | macOS ARM |")
    assert f"| identical | {n} | {n - 1} |" in text and "| equal | 0 | 1 |" in text and "| DIFFERENT | 0 | 0 |" in text
    assert f"| `matlab-files` | `models/*.mat`, {n} files | {10 * n} | {n} identical | {n - 1} identical, 1 equal (25 % of the tolerance) |" in text
    assert "`benchmarks`" not in text and "All with Python 3.13.0, numpy 2.5.3" in text
    assert rep.combine([f"old laptop={files[0]}"]).startswith("|  | old laptop |")


def test_one_step_from_the_command_line(tmp_path):
    pytest.importorskip("matplotlib")
    run = subprocess.run([sys.executable, str(REPO_ROOT / "reproduce.py"), "tables", "--work", str(tmp_path / "copy")], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    report = (tmp_path / "copy" / "REPORT.md").read_text(encoding="utf-8")
    assert "the documents agree with the results" in report
    readme = tmp_path / "copy" / "README.md"                                         # a changed number in a document is found
    text = readme.read_text(encoding="utf-8")
    at = text.index("|", text.index("<!-- BEGIN:")) + 1
    readme.write_text(text[:at] + " changed " + text[at:], encoding="utf-8")
    check = subprocess.run([sys.executable, "python/scripts/make_tables.py", "--check"], cwd=tmp_path / "copy", capture_output=True, text=True)
    assert check.returncode == 1 and "differs: README.md" in check.stdout
    shutil.rmtree(tmp_path / "copy")
