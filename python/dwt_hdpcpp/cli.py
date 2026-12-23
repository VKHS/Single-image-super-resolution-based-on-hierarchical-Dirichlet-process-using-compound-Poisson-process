"""Command line: ``python -m dwt_hdpcpp {upscale,evaluate,train,info} ...``."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .baselines import upscale as baseline_upscale
from .datasets import REPO_ROOT, gallery
from .degradation import quantize
from .imageio_utils import load_rgb, load_y, save_gray, save_rgb, upscale_color
from .metrics import psnr, ssim
from .model import Model, ModelConfig


def default_model_path(scale: int, degradation: str) -> Path:
    return REPO_ROOT / "models" / f"hdpcpp_{degradation}_x{scale}.npz"


def _load_model(args) -> Model:
    path = Path(args.model) if args.model else default_model_path(args.scale, args.degradation)
    return Model.load(path)


def cmd_upscale(args) -> int:
    model = _load_model(args)
    noise = {"a": args.noise_gain, "sigma_r": args.read_noise} if args.noise_gain else None
    if args.blind_noise:
        noise = "auto"
    kw = {"post_sigma": args.post_sigma, "noise": noise, "details": not args.no_details, "gains": args.gains}
    if args.color:
        out = upscale_color(model, load_rgb(args.input), **kw)
        save_rgb(args.output, out)
    else:
        save_gray(args.output, model.upscale(load_y(args.input), **kw))
    if noise:
        print("removed noise of variance a x + s^2 with a = {a:.4g}, s = {sigma_r:.4g}".format(**model.last_noise))
    print(f"wrote {args.output} (x{model.scale})")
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


def cmd_train(args) -> int:
    cfg = ModelConfig.fast(args.scale, args.degradation) if args.fast else ModelConfig(scale=args.scale,
                                                                                         degradation=args.degradation)
    if args.sweeps:
        cfg.filter.sweeps_per_pair = args.sweeps
    cfg.filter.engine = args.engine
    if args.data == "synthetic":
        from .synthetic import gallery as synthetic_gallery
        pairs = synthetic_gallery(args.scale, args.degradation)[:args.gallery]
    else:
        pairs = gallery(args.scale, args.degradation, args.gallery)
    model = Model.train(pairs, cfg, verbose=True)
    out = Path(args.output) if args.output else default_model_path(args.scale, args.degradation)
    model.save(out)
    print(f"saved {out}")
    print(json.dumps(model.summary(), indent=1))
    return 0


def cmd_info(args) -> int:
    model = _load_model(args)
    print(json.dumps(model.summary(), indent=1))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dwt_hdpcpp", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--scale", type=int, default=2, choices=[2, 3])
        q.add_argument("--degradation", default="ideal", choices=["ideal", "bicubic"])
        q.add_argument("--model", default=None, help="model file (.npz); default models/hdpcpp_<deg>_x<s>.npz")

    q = sub.add_parser("upscale", help="up-scale an image")
    q.add_argument("input")
    q.add_argument("output")
    common(q)
    q.add_argument("--color", action="store_true", help="colour output (chroma by bicubic)")
    q.add_argument("--post-sigma", type=float, default=None)
    q.add_argument("--no-details", action="store_true", help="LL path only")
    q.add_argument("--noise-gain", type=float, default=0.0, help="remove compound-Poisson noise of this gain")
    q.add_argument("--read-noise", type=float, default=0.0)
    q.add_argument("--blind-noise", action="store_true", help="estimate the noise from the image and remove it")
    q.add_argument("--gains", default="two-scales", choices=["two-scales", "three-scales", "calibrated"],
                   help="gains of the detail bands: the method; corrected for a blur with a third scale (ideal degradation); "
                        "times the factor learned from the training pairs (bicubic degradation)")
    q.set_defaults(func=cmd_upscale)

    q = sub.add_parser("evaluate", help="degrade an HR image, up-scale, report PSNR/SSIM")
    q.add_argument("input")
    common(q)
    q.set_defaults(func=cmd_evaluate)

    q = sub.add_parser("train", help="train a model on the T91 image bank or on the synthetic gallery")
    common(q)
    q.add_argument("--data", default="T91", choices=["T91", "synthetic"],
                   help="training pairs: T91 (fetch_data.py) or data/synthetic/train (in the repository)")
    q.add_argument("--engine", default="python", choices=["python", "native"],
                   help="filter learning in Python or with the C kernel")
    q.add_argument("--gallery", type=int, default=28)
    q.add_argument("--sweeps", type=int, default=0, help="Gibbs sweeps per pair (default 8000)")
    q.add_argument("--fast", action="store_true")
    q.add_argument("--output", default=None)
    q.set_defaults(func=cmd_train)

    q = sub.add_parser("info", help="print a model summary")
    common(q)
    q.set_defaults(func=cmd_info)

    args = p.parse_args(argv)
    return args.func(args)
