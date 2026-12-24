"""The pictures at the top of the README: the animation, the overview of uses, the preview picture of the repository.

    python python/scripts/make_animation.py        docs/figures/learning.gif, uses.png and social_preview.png

The animation shows a real run of the sampler, not a sketch: the coefficients of the 28 training pairs of the bundled
x2 model (bicubic LR images), the chain started from the two states of Eq. (2), and a test photograph enlarged with the
mean of the draws so far.  The last frames add the inter-scale details of the bundled model.  Every panel of the overview
is computed here as well, except the 220 comparisons of theory and measurement (results/synthetic/e06_exact_risk.csv).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "scripts"))

import _style  # noqa: E402
from dwt_hdpcpp import Model, load_rgb, psnr, quantize, segment  # noqa: E402
from dwt_hdpcpp.datasets import example_image, lr_hr  # noqa: E402
from dwt_hdpcpp.degradation import bicubic_degrade, rgb_to_ycbcr, ycbcr_to_rgb  # noqa: E402
from dwt_hdpcpp.dwt import wzp  # noqa: E402
from dwt_hdpcpp.filter_learning import FilterLearningConfig  # noqa: E402
from dwt_hdpcpp.filters import two_state_seed  # noqa: E402
from dwt_hdpcpp.hdpcpp import HDPCPP, NodeStats, path_from_segments  # noqa: E402
from dwt_hdpcpp.resize import imresize  # noqa: E402
from dwt_hdpcpp.synthetic.tags import figure_metadata, stamp  # noqa: E402
from dwt_hdpcpp.theory.stabilise import CompoundNoise  # noqa: E402

FIG = ROOT / "docs" / "figures"
BLUE, RED, INK, MUTED, GRID = "#257de0", "#ec4647", "#191919", "#666666", "#e6e6e6"
SWEEPS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26, 30, 35, 40, 47, 55, 65, 80, 100, 130, 170, 230, 300, 400]
CROP = (196, 316, 132)                                           # top, left and side of the part of the photograph that is shown

_style.use({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "xtick.color": MUTED,
            "ytick.color": MUTED, "axes.labelcolor": INK, "figure.dpi": 100})


class Photo:
    """A colour test photograph, made small by bicubic down-sampling."""

    def __init__(self, name: str, scale: int = 2):
        rgb = load_rgb(ROOT / "data" / "test_images" / "color" / f"{name}.png")
        self.scale = scale
        self.full = rgb[: rgb.shape[0] // scale * scale, : rgb.shape[1] // scale * scale]
        ycc = rgb_to_ycbcr(self.full)
        self.y = quantize(ycc[..., 0])
        self.small = quantize(bicubic_degrade(self.y, scale))
        self.chroma = [imresize(bicubic_degrade(ycc[..., i], scale), scale) for i in (1, 2)]

    def view(self, luma: np.ndarray, crop: tuple = CROP) -> tuple[np.ndarray, float]:
        """(the shown part in colour, PSNR of the luma of the whole picture)."""
        r, c, n = crop
        rgb = quantize(ycbcr_to_rgb(np.dstack([luma, *self.chroma])))
        return rgb[r:r + n, c:c + n].astype(np.uint8), psnr(self.y, quantize(luma), self.scale)


def chain(model: Model, sweeps: int, seed: int = 2):
    """(coefficients of the pairs, draws, segments per draw): the sampler on the 28 training pairs."""
    d = np.load(ROOT / "models" / "filter_learning_bicubic_x2.npz")
    spec, cfg = model.spec, FilterLearningConfig()
    A, V = d["pair_amplitudes"][:, spec.free], d["pair_variances"]
    st = NodeStats.from_data(A, np.median(V) / V)
    sampler = HDPCPP(cfg.hdp, np.random.default_rng(seed))
    sampler.init_from_path(st, two_state_seed(spec, cfg.seed_blue, cfg.seed_red)[spec.free])
    draws, count = [], []
    for _ in range(sweeps):
        segments = sampler.sweep(st)
        draws.append(sampler.state.mu[path_from_segments(segments, st.T)])
        count.append(len(segments))
    return A, np.array(draws), count, spec.normalised(d["c_start"])


def draw_plot(ax, model, A, start, draw, curve, count):
    """Frequency response: Daubechies start, coefficients of the pairs, one draw (steps) and the filter in use."""
    spec, w = model.spec, np.linspace(0, np.pi, 300)
    x = np.arange(spec.M)
    to_x = 2 * spec.length / (2 * np.pi) / 2                      # bin of the 16-point transform
    ax.plot(w * to_x, spec.amplitude(spec.from_normalised(start), w) / np.sqrt(2), "--", color=MUTED, lw=1.4, label="Daubechies start")
    ax.plot(np.tile(x[spec.free], (len(A), 1)).ravel(), A.ravel(), ".", color="#9aa0a6", ms=4, zorder=1, label="28 training pictures")
    edges = np.concatenate([[0.5], x[spec.free] + 0.5])
    ax.stairs(draw, edges, baseline=None, color=RED, lw=2.4, label=f"one draw: {count} segments")
    ax.plot(w * to_x, spec.amplitude(curve, w) / np.sqrt(2), color=BLUE, lw=2.6, label="filter: mean of the draws")
    ax.set_xlim(0, 8)
    ax.set_ylim(-0.12, 1.95)
    ax.set_yticks([0, 0.5, 1, 1.5])
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xticklabels(["0", "π/4", "π/2", "3π/4", "π"])
    ax.set_xlabel("frequency")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, borderaxespad=0.0, labelspacing=0.35)


def show(ax, img, title, value, color=INK):
    ax.imshow(img, interpolation="nearest")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12, color=color, pad=6)
    ax.set_title(value, loc="right", fontsize=12, color=color, fontweight="bold", pad=6)


def pixels(fig) -> Image.Image:
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return Image.fromarray(a)


def uses() -> None:
    """docs/figures/uses.png: four things that the package does, each with a real result."""
    W, H = 10.8, 6.8
    fig = plt.figure(figsize=(W, H), dpi=150, facecolor="white")
    side, high = 0.1535, 0.1535 * W / H                            # one picture

    def head(x, y, letter, text):
        fig.text(x, y, f"({letter})", fontsize=11.5, fontweight="bold", color=INK)
        fig.text(x + 0.027, y, text, fontsize=11.5, color=INK)

    def tile(x, k, img, title, value, color=INK):
        x += k * (side + 0.008)
        ax = fig.add_axes([x, 0.878 - high, side, high])
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.axis("off")
        fig.text(x, 0.888, title, fontsize=9.5, color=color)
        fig.text(x, 0.878 - high - 0.027, value, fontsize=9.5, color=color)

    # (a) a photograph, three times larger
    head(0.008, 0.935, "a", "enlarge a photo, here ×3")
    photo, model, (r, c, n) = Photo("chelsea", 3), Model.bundled(3, "bicubic"), (75, 141, 120)
    small = quantize(ycbcr_to_rgb(np.dstack([photo.small, *(bicubic_degrade(v, 3) for v in photo.chroma)]))).astype(np.uint8)
    tile(0.008, 0, small[r // 3:(r + n) // 3, c // 3:(c + n) // 3], "small picture", f"{n // 3} × {n // 3} pixels")
    img, v = photo.view(imresize(photo.small, 3), (r, c, n))
    tile(0.008, 1, img, "bicubic", f"{v:.2f} dB")
    img, v = photo.view(model.upscale(photo.small), (r, c, n))
    tile(0.008, 2, img, "HDP-CPP", f"{v:.2f} dB", BLUE)

    # (b) a noisy picture; the noise is measured on it
    head(0.52, 0.935, "b", "enlarge a noisy picture; its noise is measured on it")
    model, (r, c, n) = Model.bundled(2, "bicubic"), (70, 190, 150)
    x, y = lr_hr(example_image("camera"), 2, "bicubic")
    noisy = CompoundNoise("exponential", {"g": 2.0}, sigma=3.0).sample(x, np.random.default_rng(1))     # electron multiplication, read noise
    tile(0.52, 0, quantize(noisy)[r // 2:(r + n) // 2, c // 2:(c + n) // 2], "small picture", "EMCCD noise")
    for k, (title, luma, color) in enumerate((("bicubic", imresize(noisy, 2), INK), ("HDP-CPP", model.upscale(noisy, noise="auto"), BLUE)), 1):
        tile(0.52, k, quantize(luma)[r:r + n, c:c + n], title, f"{psnr(y, quantize(luma), 2):.2f} dB", color)

    # (c) change points of a signal
    head(0.008, 0.525, "c", "find change points, each with its probability")
    with open(ROOT / "examples" / "data" / "nile.csv", newline="") as f:
        table = [r for r in csv.reader(f) if r][1:]
    year, flow = np.array([int(r[0]) for r in table]), np.array([float(r[-1]) for r in table])
    s = segment(flow)
    ax = fig.add_axes([0.066, 0.2, 0.41, 0.3])
    ax.fill_between(year, s.mean - 2 * s.sd, s.mean + 2 * s.sd, step="mid", color=BLUE, alpha=0.2, lw=0)
    ax.plot(year, flow, ".", color="#8a8f94", ms=6, label="yearly flow of the Nile")
    ax.step(year, s.mean, where="mid", color=BLUE, lw=2.4, label="level, ± 2 s.d.")
    ax.set_ylabel("flow (10⁸ m³)")
    ax.legend(loc="upper right", frameon=False, fontsize=9, borderaxespad=0.1)
    ax.tick_params(labelbottom=False)
    low = fig.add_axes([0.066, 0.08, 0.41, 0.09], sharex=ax)
    low.bar(year, s.probability, width=1.0, color=RED)
    window = 2
    (t, p), = s.changes(window=window)
    low.annotate(f"{year[t]} ± {window}: probability {p:.2f}", (year[t], 0.5), (9, 0), textcoords="offset points", fontsize=9, va="center", color=INK)
    low.set_ylim(0, 1.05)
    low.set_yticks([0, 1])
    low.set_ylabel("P(change)")
    low.set_xlim(year[0] - 1, year[-1] + 1)
    fig.align_ylabels([ax, low])

    # (d) the error of an up-scaler, computed from the covariance of the images
    head(0.52, 0.525, "d", "compute the error of an up-scaler without an image")
    with open(ROOT / "results" / "synthetic" / "e06_exact_risk.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {"bicubic": ("bicubic", "#9aa0a6", "o"), "lanczos3": ("Lanczos-3", "#ec7a08", "s"), "ideal": ("DCT", "#0a9e6b", "^"),
             "start": ("Daubechies start", RED, "D"), "hdpcpp_ll": ("learned filter", BLUE, "v")}
    measured = {m: np.array([(float(r["psnr_exact"]), 10 * np.log10(255.0 ** 2 / float(r["measured"]))) for r in rows if r["method"] == m]) for m in names}
    both = fig.add_axes([0.58, 0.08, 0.405, 0.42])
    every = np.concatenate(list(measured.values()))
    lim = np.array([np.floor(every.min()) - 1, np.ceil(every.max()) + 1])
    both.plot(lim, lim, color=INK, lw=0.9, zorder=1)
    for m, (label, color, marker) in names.items():
        both.plot(*measured[m].T, marker, color=color, ms=5, mew=0, alpha=0.8, label=label, zorder=2)
    both.set(xlabel="PSNR computed from the covariance (dB)", ylabel="measured on images (dB)", xlim=lim, ylim=lim)
    both.legend(loc="lower right", frameon=False, fontsize=9, borderaxespad=0.2, handletextpad=0.2)
    both.text(0.03, 0.97, f"{len(rows)} cases: {len({r['field'] for r in rows})} random fields, {len(names)} up-scalers,\n×2 and ×3, 2 ways of down-sampling",
              transform=both.transAxes, fontsize=9, va="top", color=INK)
    for a in (ax, low, both):
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
    stamp(fig, "mixed", 0.992, 0.972, 7.5)
    fig.savefig(FIG / "uses.png", metadata=figure_metadata("mixed"))
    plt.close(fig)
    print(f"wrote docs/figures/uses.png (Nile: {year[t]}, probability {p:.3f}; largest difference in (d): {np.abs(np.diff(every, axis=1)).max():.2f} dB, "
          f"mean {np.abs(np.diff(every, axis=1)).mean():.3f} dB)")


def main() -> int:
    uses()
    model, photo = Model.bundled(2, "bicubic"), Photo("coffee")
    A, draws, count, start = chain(model, SWEEPS[-1])
    bicubic = photo.view(imresize(photo.small, 2))
    frames = []

    def frame(title, luma, i, curve):
        fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.12]})
        show(axs[0], bicubic[0], "bicubic interpolation", f"{bicubic[1]:.2f} dB")
        view, value = photo.view(luma)
        show(axs[1], view, title, f"{value:.2f} dB", BLUE)
        draw_plot(axs[2], model, A, start, draws[i], curve, count[i])
        fig.subplots_adjust(0.005, 0.14, 0.992, 0.92, 0.1)
        frames.append(pixels(fig))
    spec = model.spec
    for n in SWEEPS:
        a = start.copy()
        a[spec.free] = draws[:n].mean(axis=0)
        c = spec.from_normalised(a)
        frame(f"HDP-CPP, sweep {n}", wzp(photo.small, spec.half_to_full(c), 2), n - 1, c)
    frame("HDP-CPP with details", model.upscale(photo.small), SWEEPS[-1] - 1, model.c)
    both = Image.new("RGB", (frames[0].width, 2 * frames[0].height))         # one palette for all frames
    both.paste(frames[0], (0, 0))
    both.paste(frames[-1], (0, frames[0].height))
    palette = both.quantize(255, method=Image.Quantize.MEDIANCUT)
    table = np.array(palette.getpalette()[:3 * 255]).reshape(-1, 3)
    table[np.argmin(np.sum((table - 255) ** 2, axis=1))] = 255               # the paper stays white
    palette.putpalette(table.ravel().tolist())
    out = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    times = [700] + [170] * (len(out) - 2) + [3500]
    out[0].save(FIG / "learning.gif", save_all=True, append_images=out[1:], duration=times, loop=0, optimize=False)
    print("wrote docs/figures/learning.gif", (FIG / "learning.gif").stat().st_size // 1000, "kB,", len(out), "frames")

    # ---- preview picture of the repository, 1280 x 640
    fig = plt.figure(figsize=(12.8, 6.4), facecolor="white")
    fig.text(0.04, 0.9, "Image super-resolution with a learned wavelet", fontsize=31, fontweight="bold", va="center", color=INK)
    fig.text(0.04, 0.815, "One filter, learned from 28 photographs by a hierarchical Dirichlet process with compound Poisson steps",
             fontsize=15.5, va="center", color=MUTED)
    view, value = photo.view(model.upscale(photo.small))
    for x0, img, title, v, color in ((0.04, bicubic[0], "bicubic interpolation", bicubic[1], INK), (0.355, view, "HDP-CPP", value, BLUE)):
        show(fig.add_axes([x0, 0.105, 0.29, 0.58]), img, title, f"{v:.2f} dB", color)
    ax = fig.add_axes([0.7, 0.155, 0.27, 0.53])
    draw_plot(ax, model, A, start, draws[-1], model.c, count[-1])
    fig.text(0.04, 0.05, "Python and MATLAB, 20 theorems with proofs, every number recomputed by one command, demo in the browser", fontsize=14, color=INK, va="center")
    pixels(fig).save(FIG / "social_preview.png")
    print("wrote docs/figures/social_preview.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
