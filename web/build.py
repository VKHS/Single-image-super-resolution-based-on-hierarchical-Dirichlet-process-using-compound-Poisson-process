"""Build the browser demo: one self-contained page, docs/demo/index.html.

    python web/build.py            write the page
    python web/build.py --check    exit status 1 if the page is not the one that the sources give

``page.html`` is the page, ``engine.js`` the up-scaling (tested against the Python package by
python/tests/test_browser_demo.py).  The script puts the engine, the trained models and a few pictures into the page, so
that it works from any place: a web server, a mail attachment, a double click.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
OUT = ROOT / "docs" / "demo" / "index.html"
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdpcpp import Model  # noqa: E402
from dwt_hdpcpp.filters import daub8_start  # noqa: E402
from dwt_hdpcpp.imageio_utils import load_rgb  # noqa: E402
from dwt_hdpcpp.paths import SYNTHETIC_IMAGES, TEST_IMAGES  # noqa: E402

# name, file, top left corner and size of the part that is shown, words under the picture
SAMPLES = [
    ("Coffee", TEST_IMAGES / "color" / "coffee.png", (48, 150, 276, 276)),
    ("Cat", TEST_IMAGES / "color" / "chelsea.png", (6, 90, 276, 276)),
    ("Handwriting", TEST_IMAGES / "text.png", (0, 24, 156, 276)),
    ("Poisson lines", SYNTHETIC_IMAGES / "test" / "syn_lines_12.png", (0, 0, 276, 276)),
]


def model_data(scale: int, degradation: str = "bicubic") -> dict:
    """What engine.js needs of a trained model: the filter bank, and the mixture as one array of 32-bit floats."""
    model = Model.bundled(scale, degradation)
    q = model.interscale
    parts = [q.f_mean, q.f_std, *(np.stack([getattr(s, a) for s in q.samples]) for a in ("pi0", "m", "v", "B"))]
    weights = np.concatenate([np.asarray(a, dtype="<f4").ravel() for a in parts])
    K, p, nb = q.samples[0].B.shape
    return {"scale": scale, "K": K, "S": len(q.samples), "p": p, "nb": nb, "patch": q.patch, "eps": q.eps, "x_scale": q.x_scale,
            "w_scale": q.w_scale, "bank": [[float(v) for v in f] for f in model.bank],
            "start": [float(v) for v in model.spec.half_to_full(daub8_start(model.spec))],
            "weights": base64.b64encode(weights.tobytes()).decode()}


def sample_data() -> list[dict]:
    from PIL import Image
    out = []
    for name, path, (r, c, h, w) in SAMPLES:
        a = load_rgb(path)[r:r + h, c:c + w].astype(np.uint8)
        im = Image.fromarray(a)
        if (a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all():
            im = im.convert("L")
        f = io.BytesIO()
        im.save(f, "PNG", optimize=True)
        out.append({"name": name, "width": w, "height": h, "src": "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()})
    return out


def gain(scale: int) -> str:
    """Smallest and largest average gain over bicubic interpolation on the four benchmark sets (results/main_summary.csv)."""
    with open(ROOT / "results" / "main_summary.csv", encoding="utf-8") as f:
        psnr = {(r["dataset"], r["method"]): float(r["psnr"]) for r in csv.DictReader(f) if r["scale"] == str(scale) and r["degradation"] == "bicubic"}
    d = [psnr[b, "hdpcpp"] - psnr[b, "bicubic"] for b in ("Set5", "Set14", "B100", "U100")]
    return f"{min(d):.1f} to {max(d):.1f}"


def page() -> str:
    text = (WEB / "page.html").read_text(encoding="utf-8")
    parts = {"ENGINE": (WEB / "engine.js").read_text(encoding="utf-8").strip(),
             "MODELS": json.dumps({f"x{s}": model_data(s) for s in (2, 3)}, separators=(",", ":")),
             "SAMPLES": json.dumps(sample_data(), separators=(",", ":"))}
    for name, value in parts.items():
        mark = f"/*{name}*/"
        assert text.count(mark) == 1, mark
        text = text.replace(mark, value.replace("</", "<\\/"))
    for s in (2, 3):
        assert text.count(f"{{{{x{s}}}}}") == 1
        text = text.replace(f"{{{{x{s}}}}}", gain(s))
    return text


def content(text: str) -> tuple[list, np.ndarray]:
    """(what must agree exactly, the numbers) of a page.  The pictures count by their pixels, because versions of zlib
    compress differently; the coefficients of the filters are computed, so their last digit depends on the processor."""
    from PIL import Image
    exact, numbers = [], []

    def take(m):
        data = base64.b64decode(m.group(1))
        if m.group(0).startswith("data:image"):
            with Image.open(io.BytesIO(data)) as im:
                data = repr(im.size).encode() + im.convert("RGB").tobytes()
        exact.append(hashlib.sha256(data).hexdigest())
        return "(data)"
    text = re.sub(r"data:image/png;base64,([A-Za-z0-9+/=]+)", take, text)
    text = re.sub(r'(?<="weights":")([A-Za-z0-9+/=]+)', take, text)
    text = re.sub(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", lambda m: numbers.append(float(m.group(0))) or "#", text)
    return exact + [text], np.array(numbers)


def agree(a: str, b: str) -> bool:
    (ea, na), (eb, nb) = content(a), content(b)
    return ea == eb and na.shape == nb.shape and np.allclose(na, nb, rtol=0.0, atol=1e-9)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="write nothing, compare the page with its sources")
    args = ap.parse_args()
    text = page()
    if args.check:
        same = OUT.is_file() and agree(OUT.read_text(encoding="utf-8"), text)
        print("the page agrees with its sources" if same else "docs/demo/index.html differs from its sources: run python web/build.py")
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(text.encode("utf-8"))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(text) / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
