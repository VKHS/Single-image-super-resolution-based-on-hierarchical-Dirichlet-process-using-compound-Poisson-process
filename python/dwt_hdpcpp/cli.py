"""Single-image super-resolution with the HDP-CPP method: up-scale, compare, train.

    dwt-hdpcpp upscale photo.jpg                      up-scale an image x2 (writes photo_x2.png)
    dwt-hdpcpp evaluate image.png                     shrink an image, up-scale it, compare with the original
    dwt-hdpcpp benchmark --method mine.py:upscale     score your own up-scaler on whole image banks
    dwt-hdpcpp train --images my_photos/ --fast       learn a model from your own images
    dwt-hdpcpp fetch Set5 Set14                       fetch image banks (checked with SHA-256)
    dwt-hdpcpp info                                   what a model contains

``python -m dwt_hdpcpp`` is the same command.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import __version__
from .baselines import upscale as baseline_upscale
from .datasets import folder_gallery, gallery
from .degradation import quantize
from .imageio_utils import is_gray, load_rgb, load_y, save_gray, save_rgb, upscale_color
from .metrics import psnr, ssim
from .model import Model, ModelConfig
from .paths import EXTERNAL, MODELS


def default_model_path(scale: int, degradation: str) -> Path:
    return MODELS / f"hdpcpp_{degradation}_x{scale}.npz"


def _load_model(args) -> Model:
    path = Path(args.model) if args.model else default_model_path(args.scale, args.degradation)
    return Model.load(path)


def cmd_upscale(args) -> int:
    model = _load_model(args)
    noise = {"a": args.noise_gain, "sigma_r": args.read_noise} if args.noise_gain else None
    if args.blind_noise:
        noise = "auto"
    kw = {"post_sigma": args.post_sigma, "noise": noise, "details": not args.no_details, "gains": args.gains}
    src = Path(args.input)
    out = Path(args.output) if args.output else src.with_name(f"{src.stem}_x{model.scale}.png")
    t0 = time.perf_counter()
    if args.gray or is_gray(src):
        save_gray(out, model.upscale(load_y(src), **kw))
    else:
        save_rgb(out, upscale_color(model, load_rgb(src), **kw))
    if noise:
        found = model.last_noise["a"] > 0 or model.last_noise["sigma_r"] > 0
        print("removed noise of variance a x + s^2 with a = {a:.4g}, s = {sigma_r:.4g}".format(**model.last_noise) if found else "found no noise")
    print(f"wrote {out} (x{model.scale}, {time.perf_counter() - t0:.1f} s)")
    return 0


def cmd_evaluate(args) -> int:
    """Degrade an HR image, up-scale it and report PSNR / SSIM against the HR image."""
    from .datasets import lr_hr
    model = _load_model(args)
    s = model.scale
    X, Y = lr_hr(load_y(args.input), s, model.meta.get("degradation", args.degradation))
    rows = []
    for name in ["bicubic", "lanczos3", "ideal", "start"]:
        out = quantize(baseline_upscale(X, s, name))
        rows.append((name, psnr(Y, out, s), ssim(Y, out, s)))
    t0 = time.perf_counter()
    out = quantize(model.upscale(X))
    dt = time.perf_counter() - t0
    rows.append(("HDP-CPP", psnr(Y, out, s), ssim(Y, out, s)))
    print(f"{Path(args.input).name}: x{s}, degradation {model.meta.get('degradation')}")
    for name, p, q in rows:
        print(f"  {name:10s} PSNR {p:7.3f} dB  SSIM {q:.4f}")
    print(f"  HDP-CPP time {dt:.3f} s")
    return 0


def cmd_benchmark(args) -> int:
    """Score methods given as file.py:function next to the reference methods."""
    from .evaluation import compare, load_method
    result = compare(dict(load_method(m) for m in args.method), args.banks, args.scale, args.degradation, verbose=args.verbose)
    print(result)
    if args.output:
        result.save(args.output)
        print(f"wrote {args.output} (one row per image and method)")
    return 0


def cmd_train(args) -> int:
    cfg = ModelConfig.fast(args.scale, args.degradation) if args.fast else ModelConfig(scale=args.scale,
                                                                                         degradation=args.degradation)
    if args.sweeps:
        cfg.filter.sweeps_per_pair = args.sweeps
    cfg.filter.engine = args.engine
    if args.images:
        pairs = folder_gallery(args.images, args.scale, args.degradation, args.gallery, args.crop)
    elif args.data == "synthetic":
        from .synthetic import gallery as synthetic_gallery
        pairs = synthetic_gallery(args.scale, args.degradation)[:args.gallery]
    else:
        pairs = gallery(args.scale, args.degradation, args.gallery)
    print(f"{len(pairs)} LR-HR pairs, {sum(x.size for x, _ in pairs)} LR pixels", flush=True)
    model = Model.train(pairs, cfg, verbose=True)
    out = Path(args.output) if args.output else Path(f"hdpcpp_{args.degradation}_x{args.scale}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"saved {out}")
    print(json.dumps(model.summary(), indent=1))
    return 0


def cmd_fetch(args) -> int:
    from . import fetch
    return fetch.main(args.banks or None, Path(args.dir), args.check)


def cmd_info(args) -> int:
    model = _load_model(args)
    print(json.dumps(model.summary(), indent=1))
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dwt-hdpcpp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"dwt-hdpcpp {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="command")

    def common(q, model=True):
        q.add_argument("--scale", type=int, default=2, choices=[2, 3])
        q.add_argument("--degradation", default="bicubic", choices=["bicubic", "ideal"],
                       help="how the LR images were made: bicubic down-sampling (default) or the ideal low-pass of the article")
        if model:
            q.add_argument("--model", default=None, help="model file (.npz) instead of a trained model of the repository")

    q = sub.add_parser("upscale", help="up-scale an image")
    q.add_argument("input")
    q.add_argument("output", nargs="?", default=None, help="default: <input>_x<scale>.png")
    common(q)
    q.add_argument("--gray", action="store_true", help="grey output (luma only)")
    q.add_argument("--color", action="store_true", help=argparse.SUPPRESS)       # colour images stay in colour anyway
    q.add_argument("--post-sigma", type=float, default=None, help="Gaussian post-filter")
    q.add_argument("--no-details", action="store_true", help="LL path only")
    q.add_argument("--noise-gain", type=float, default=0.0, help="remove compound-Poisson noise of this gain")
    q.add_argument("--read-noise", type=float, default=0.0)
    q.add_argument("--blind-noise", action="store_true", help="estimate the noise from the image and remove it")
    q.add_argument("--gains", default="two-scales", choices=["two-scales", "three-scales", "calibrated"],
                   help="gains of the detail bands: the method; corrected for a blur with a third scale (ideal degradation); "
                        "times the factor learned from the training pairs (bicubic degradation)")
    q.set_defaults(func=cmd_upscale)

    q = sub.add_parser("evaluate", help="shrink an HR image, up-scale it, report PSNR and SSIM")
    q.add_argument("input")
    common(q)
    q.set_defaults(func=cmd_evaluate)

    q = sub.add_parser("benchmark", help="score up-scalers on image banks")
    common(q, model=False)
    q.add_argument("--method", action="append", default=[], metavar="FILE.py:FUNCTION",
                   help="your up-scaler, function(lr, scale) -> hr; may be repeated")
    q.add_argument("--banks", nargs="+", default=["test_images", "synthetic"],
                   help="Set5, Set14, B100, U100, test_images, synthetic or folders of images")
    q.add_argument("--output", default=None, help="CSV file with one row per image and method")
    q.add_argument("--verbose", action="store_true", help="print every image")
    q.set_defaults(func=cmd_benchmark)

    q = sub.add_parser("train", help="learn a model from T91, from synthetic images or from your own")
    common(q, model=False)
    q.add_argument("--images", default=None, metavar="FOLDER", help="your own high-resolution images")
    q.add_argument("--crop", type=int, default=320, help="use at most this many pixels per side of your images")
    q.add_argument("--data", default="T91", choices=["T91", "synthetic"],
                   help="training pairs: T91 (fetch T91) or the synthetic images (no download)")
    q.add_argument("--engine", default="python", choices=["python", "native"],
                   help="filter learning in Python or with the C kernel")
    q.add_argument("--gallery", type=int, default=28, help="number of training images")
    q.add_argument("--sweeps", type=int, default=0, help="Gibbs sweeps per pair (default 8000)")
    q.add_argument("--fast", action="store_true", help="small budgets, for a first try")
    q.add_argument("--output", default=None, help="model file (default: hdpcpp_<degradation>_x<scale>.npz)")
    q.set_defaults(func=cmd_train)

    q = sub.add_parser("fetch", help="fetch the image banks and check them")
    q.add_argument("banks", nargs="*", help="some of T91, Set5, Set14, B100, U100 (default: all, 185 MB)")
    q.add_argument("--check", action="store_true", help="download nothing, check the files on disk")
    q.add_argument("--dir", default=str(EXTERNAL), help="folder (default: %(default)s)")
    q.set_defaults(func=cmd_fetch)

    q = sub.add_parser("info", help="print a model summary")
    common(q)
    q.set_defaults(func=cmd_info)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}")
        return 2
