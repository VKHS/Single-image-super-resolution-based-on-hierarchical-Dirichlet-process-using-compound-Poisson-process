"""Tests of the tools around the method: image banks, benchmark of your own up-scaler, command line."""

import hashlib
import json

import numpy as np
import pytest

from dwt_hdpcpp import Model, __version__, cli, fetch
from dwt_hdpcpp.datasets import TEST_SET, example_image, folder_gallery
from dwt_hdpcpp.evaluation import compare, load_bank, load_method
from dwt_hdpcpp.imageio_utils import load_rgb, load_y, save_gray, save_rgb


# ------------------------------------------------------------------------------- image banks
def test_registry_of_the_image_banks():
    rows = fetch.registry()
    assert {b: sum(r["bank"] == b for r in rows) for b in fetch.BANKS} == {"T91": 91, "Set5": 5, "Set14": 14, "B100": 100, "U100": 100}
    assert len({r["file"] for r in rows}) == len(rows)
    assert all(len(r["sha256"]) == 64 and len(r["commit"]) == 40 and int(r["bytes"]) > 0 for r in rows)
    with pytest.raises(ValueError, match="unknown image bank"):
        fetch.registry(["Set99"])


def test_fetch_refuses_a_file_with_another_content(tmp_path, monkeypatch):
    good = b"the right content"
    row = dict(bank="Set5", file="benchmarks/Set5/a.png", repository="somebody/images", commit="0" * 40, path="a.png",
               bytes=str(len(good)), sha256=hashlib.sha256(good).hexdigest())
    monkeypatch.setattr(fetch, "registry", lambda banks=None: [row])
    copy, root = tmp_path / "copy", tmp_path / "external"
    copy.mkdir()
    (copy / "a.png").write_bytes(b"the wrong content")
    with pytest.raises(OSError, match="SHA-256"):
        fetch.fetch(["Set5"], root, {"somebody/images": copy}, verbose=False)
    assert not (root / row["file"]).exists() and not fetch.available("Set5", root)
    (copy / "a.png").write_bytes(good)
    assert fetch.fetch(["Set5"], root, {"somebody/images": copy}, verbose=False) == 1
    assert fetch.fetch(["Set5"], root, {"somebody/images": copy}, verbose=False) == 0        # already there
    assert fetch.available("Set5", root) and fetch.main(["Set5"], root, check_only=True) == 0
    (root / row["file"]).write_bytes(b"changed afterwards")
    assert fetch.main(["Set5"], root, check_only=True) == 1


# ------------------------------------------------------------------------------- benchmark
def nearest(x, scale):
    return np.kron(x, np.ones((scale, scale)))


def test_compare_scores_a_method_next_to_the_references(tmp_path):
    images = [(n, example_image(n)[:96, :120]) for n in ("camera", "coins")]
    result = compare({"nearest": nearest}, [images], scale=2, degradation="bicubic")
    assert [r["method"] for r in result.rows[:5]] == ["bicubic", "Lanczos-3", "ideal (DCT)", "HDP-CPP", "nearest"]
    psnr = {m: result.mean("images", m)["psnr"] for m in ("bicubic", "HDP-CPP", "nearest")}
    assert psnr["HDP-CPP"] > psnr["bicubic"] > psnr["nearest"]
    table = result.table().splitlines()
    assert table[0].count("|") == table[1].count("|") == table[2].count("|") == 7 and "images (2)" in table[2]
    result.save(tmp_path / "scores.csv")
    assert len((tmp_path / "scores.csv").read_text().splitlines()) == 11
    with pytest.raises(ValueError, match="expected"):
        compare({"same size": lambda x, s: x}, [images])


def test_published_scores_of_the_test_images():
    """The benchmark function gives the numbers of results/test_images.csv."""
    import csv

    from dwt_hdpcpp.paths import REPO_ROOT
    with open(REPO_ROOT / "results" / "test_images.csv", encoding="utf-8") as f:
        published = {(r["image"], r["method"]): (float(r["psnr"]), float(r["ssim"])) for r in csv.DictReader(f)
                     if r["scale"] == "2" and r["degradation"] == "ideal"}
    label = {"bicubic": "bicubic", "Lanczos-3": "lanczos3", "ideal (DCT)": "ideal", "HDP-CPP": "hdpcpp"}
    result = compare(banks=[[(n, example_image(n)) for n in TEST_SET[:2]]], scale=2, degradation="ideal")
    assert len(result.rows) == 8
    for r in result.rows:
        assert (r["psnr"], r["ssim"]) == pytest.approx(published[r["image"], label[r["method"]]], abs=1e-3), r


def test_banks_by_name_and_by_folder(tmp_path):
    assert [len(load_bank(b)[1]) for b in ("test_images", "synthetic")] == [len(TEST_SET), 36]
    save_gray(tmp_path / "a.png", example_image("camera")[:40, :40])
    name, images = load_bank(tmp_path)
    assert name == tmp_path.name and [n for n, _ in images] == ["a"] and images[0][1].shape == (40, 40)
    with pytest.raises(ValueError, match="unknown image bank"):
        load_bank("no such bank")


def test_method_from_a_file(tmp_path):
    f = tmp_path / "mine.py"
    f.write_text("import numpy as np\n\ndef upscale(x, scale):\n    return np.kron(x, np.ones((scale, scale)))\n")
    name, fn = load_method(f"{f}:upscale")
    assert name == "upscale" and fn(np.ones((3, 4)), 2).shape == (6, 8)
    for wrong in (f"{f}", f"{f}:missing", f"{tmp_path / 'none.py'}:upscale"):
        with pytest.raises(ValueError):
            load_method(wrong)


# ------------------------------------------------------------------------------- command line
def test_upscale_command_names_the_output_and_keeps_colour(tmp_path, capsys):
    rgb = load_rgb(next(p for p in (cli.MODELS.parent / "data" / "test_images" / "color").glob("coffee.png")))[:40, :56]
    save_rgb(tmp_path / "photo.png", rgb)
    save_gray(tmp_path / "grey.png", example_image("camera")[:40, :40])
    assert cli.main(["upscale", str(tmp_path / "photo.png")]) == 0
    assert load_rgb(tmp_path / "photo_x2.png").shape == (80, 112, 3)
    assert cli.main(["upscale", str(tmp_path / "grey.png"), "--scale", "3"]) == 0
    assert load_y(tmp_path / "grey_x3.png").shape == (120, 120)
    assert "photo_x2.png" in capsys.readouterr().out


def test_commands_report_errors_without_a_traceback(tmp_path, capsys):
    assert cli.main(["upscale", str(tmp_path / "missing.png")]) == 2
    assert cli.main(["benchmark", "--banks", "nothing"]) == 2
    assert cli.main(["benchmark", "--method", "nothing.py:f"]) == 2
    out = capsys.readouterr().out
    assert out.count("error:") == 3 and "Traceback" not in out
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and __version__ in capsys.readouterr().out


def test_info_and_benchmark_commands(tmp_path, capsys):
    assert cli.main(["info"]) == 0
    assert json.loads(capsys.readouterr().out)["scale"] == 2
    save_gray(tmp_path / "a.png", example_image("coins")[:64, :64])
    (tmp_path / "mine.py").write_text("import numpy as np\n\ndef nearest(x, s):\n    return np.kron(x, np.ones((s, s)))\n")
    assert cli.main(["benchmark", "--method", f"{tmp_path / 'mine.py'}:nearest", "--banks", str(tmp_path), "--output", str(tmp_path / "s.csv")]) == 0
    assert "nearest" in capsys.readouterr().out and len((tmp_path / "s.csv").read_text().splitlines()) == 6


def test_training_from_a_folder_of_images(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    for n in ("camera", "coins", "text", "coffee"):
        save_gray(folder / f"{n}.png", example_image(n)[:128, :128])
    pairs = folder_gallery(folder, 2, "bicubic", J=3, crop=96)
    assert len(pairs) == 3 and all(x.shape == (48, 48) and y.shape == (96, 96) for x, y in pairs)
    with pytest.raises(FileNotFoundError):
        folder_gallery(tmp_path / "nothing", 2)
    save_gray(folder / "small.png", example_image("coins")[:20, :20])
    with pytest.raises(ValueError, match="too small"):
        folder_gallery(folder, 2, J=5)


def test_bundled_models():
    for scale in (2, 3):
        for degradation in ("bicubic", "ideal"):
            assert Model.bundled(scale, degradation).scale == scale
    assert Model.bundled(2, "bicubic", train="synthetic").meta["degradation"] == "bicubic"
    with pytest.raises((FileNotFoundError, ValueError)):
        Model.bundled(5)
