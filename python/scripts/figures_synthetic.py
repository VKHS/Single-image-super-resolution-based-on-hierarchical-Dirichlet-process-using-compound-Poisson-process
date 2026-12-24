"""Figures of the experiments on synthetic data (docs/11, docs/12): docs/figures/synthetic/*.png.

    python python/scripts/figures_synthetic.py            # all figures
    python python/scripts/figures_synthetic.py s04 s07    # some of them

Inputs: results/synthetic/*.csv (python/scripts/run_synthetic.py), data/synthetic and the bundled models.
Every figure shows its data tag as a coloured chip and carries it in the PNG text entry ``data_tag``;
panels drawn from real images have a chip of their own.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "scripts"))

import _style  # noqa: E402
from dwt_hdpcpp.baselines import upscale as baseline  # noqa: E402
from dwt_hdpcpp.degradation import degrade  # noqa: E402
from dwt_hdpcpp.filters import FilterSpec, daub8_start  # noqa: E402
from dwt_hdpcpp.synthetic import dataset, studies  # noqa: E402
from dwt_hdpcpp.synthetic.fields import power_spectrum  # noqa: E402
from dwt_hdpcpp.synthetic.tags import MIXED, REAL, SYNTHETIC, figure_metadata, stamp  # noqa: E402
from dwt_hdpcpp.theory import detect, prior as prior_theory  # noqa: E402

FIG = ROOT / "docs" / "figures" / "synthetic"
RES = ROOT / "results" / "synthetic"

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, TEAL, AMBER, PINK, GREEN, PURPLE, RED = C
INK, MUTED, GRID = "#191919", "#5f5f5f", "#e6e6e6"
WIDTH = 10.0

STYLE = {
    "figure.dpi": 100, "savefig.dpi": 160, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False,
    "axes.edgecolor": "#8a8a8a", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "lines.linewidth": 1.6,
    "mathtext.fontset": "dejavusans",
}
_style.use(STYLE)

FAMILY = {"lines": "line mosaic", "grid": "grid mosaic", "leaves": "dead leaves", "boolean": "Boolean discs",
          "shot": "shot noise", "cluster": "cluster noise", "gauss-lines": "Gaussian twin of lines",
          "gauss-leaves": "Gaussian twin of leaves", "gauss-grid": "Gaussian twin of grid",
          "gauss-boolean": "Gaussian twin of Boolean", "power": "power law $1/|\\omega|^3$"}


# ------------------------------------------------------------------------------ helpers
def read(name: str) -> list[dict]:
    path = RES / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python python/scripts/run_synthetic.py")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def sel(rows: list[dict], **cond) -> list[dict]:
    return [r for r in rows if all(r[k] == v for k, v in cond.items())]


def col(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=float)


def panel(ax, letter: str, title: str) -> None:
    ax.set_title(rf"$\bf{{({letter})}}$ {title}")


def show(ax, img, title=None, vmin=0.0, vmax=255.0, cmap="gray") -> None:
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, loc="center", fontsize=9)


def log_ticks(ax, axis: str, ticks) -> None:
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_ticks(ticks)
    a.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def save(fig, name: str, tag: str = SYNTHETIC) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    stamp(fig, tag, 0.995, 1.004)
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white", metadata=figure_metadata(tag))
    plt.close(fig)
    print("wrote", (FIG / name).relative_to(ROOT))


# ============================================================================== s00
def fig_s00():
    """The 68 images of data/synthetic and what each file carries."""
    W, H, cell, gap, lab = WIDTH, 4.75, 0.548, 0.02, 0.27
    fig = plt.figure(figsize=(W, H))

    def place(x, y, size, img):
        ax = fig.add_axes((x / W, 1 - (y + size) / H, size / W, size / H))
        show(ax, img)
        return ax

    x0, y0 = lab, 0.32
    for i, f in enumerate(dataset.TRAIN_FAMILIES):
        for j, (_n, img) in enumerate(m for m in dataset.load("train") if m[0].startswith(f"syn_{f}_")):
            place(x0 + j * (cell + gap), y0 + i * (cell + gap), cell, img)
        fig.text((x0 - 0.05) / W, 1 - (y0 + i * (cell + gap) + cell / 2) / H, FAMILY[f].replace(" ", "\n"), rotation=90, ha="right",
                 va="center", fontsize=7.5, linespacing=0.95)
    x1 = x0 + 7 * (cell + gap) + 0.22
    short = {"lines": "lines", "grid": "grid", "leaves": "leaves", "boolean": "Boolean", "shot": "shot", "cluster": "cluster",
             "gauss-lines": "twin of\nlines", "gauss-leaves": "twin of\nleaves", "power": "power\nlaw"}
    for j, f in enumerate(dataset.families()):
        for i, (_n, img) in enumerate(dataset.load("test", f)):
            place(x1 + j * (cell + gap), y0 + i * (cell + gap), cell, img)
        fig.text((x1 + j * (cell + gap) + cell / 2) / W, 1 - (y0 + 4 * (cell + gap) + 0.03) / H, short[f], ha="center", va="top", fontsize=7.5,
                 linespacing=0.95)
    title = lambda x, y, k, t: fig.text(x / W, 1 - y / H, rf"$\bf{{({k})}}$ {t}", fontsize=10, va="bottom")
    title(x0, y0 - 0.06, "a", "training gallery: 4 families × 7, 180 × 180")
    title(x1, y0 - 0.06, "b", "test set: 9 families × 4, 288 × 288")
    y2, big = y0 + 4 * (cell + gap) + 0.55, 1.2
    title(x0, y2 - 0.06, "c", "charts, 288 × 288")
    for j, (n, img) in enumerate(dataset.load("charts")):
        ax = place(x0 + j * (big + 0.05), y2, big, img)
        ax.set_xlabel(n[4:].replace("_", " "), fontsize=8)
    from dwt_hdpcpp.synthetic.tags import read_png_tags
    r = next(q for q in dataset.manifest("test") if q["family"] == "lines")
    t = read_png_tags(dataset.ROOT / r["file"])
    x3 = x0 + 4 * (big + 0.05) + 0.25
    title(x3, y2 - 0.06, "d", "what every file carries (PNG text entries)")
    lines = [f"file       data/synthetic/{r['file']}"] + [f"{k:<10s} {t[k]}" for k in ("data_tag", "family", "law", "params", "seed", "generator")]
    lines[3] = lines[3].replace(", one uniform", ",\n" + " " * 11 + "one uniform")
    fig.text(x3 / W, 1 - y2 / H, "\n".join(lines), family="monospace", fontsize=7.5, va="top", linespacing=1.35)
    save(fig, "s00_image_set.png")


# ============================================================================== s01
def fig_s01():
    """The families with their covariances."""
    rows = read("e00_covariance.csv")
    fig, axs = plt.subplots(3, 6, figsize=(WIDTH, 6.0), gridspec_kw={"width_ratios": [1, 1.18] * 3},
                            layout="constrained")
    form = {"lines": r"$e^{-2\tau r/\pi}$", "grid": r"$e^{-\lambda(|d_x|+|d_y|)}$", "leaves": r"$g/(2g_0-g)$",
            "boolean": r"$(e^{\theta g}-1)/(e^{\theta g_0}-1)$", "shot": r"$e^{-r^2/4s^2}$", "cluster": "two Gaussians",
            "gauss-lines": "same as lines", "gauss-leaves": "same as leaves", "power": r"$(\omega_0^2+|\omega|^2)^{-3/2}$"}
    fields = studies.study_fields()
    for i, f in enumerate(dataset.families()):
        a, b = axs[i // 3, 2 * (i % 3)], axs[i // 3, 2 * (i % 3) + 1]
        show(a, dataset.load("test", f)[0][1][:160, :160])
        a.set_title(rf"$\bf{{({'abcdefghi'[i]})}}$ {FAMILY[f].replace('Gaussian twin of', 'twin of')}")
        if f == "power":
            n = 288
            P = np.mean([np.abs(_dct2(img - img.mean())) ** 2 for _n, img in dataset.load("test", f)], axis=0)
            w = np.pi * np.arange(n) / n
            r = np.hypot(w[:, None], w[None, :]).ravel()
            S = 20.0 ** 2 * power_spectrum((n, n), 3.0, 0.15).ravel()
            e = np.geomspace(0.03, 3.1, 16)
            k = np.digitize(r, e)
            mid = [r[k == q].mean() for q in range(1, 16)]
            b.loglog(mid, [S[k == q].mean() for q in range(1, 16)], color=PURPLE)
            b.loglog(mid, [P.ravel()[k == q].mean() for q in range(1, 16)], "o", color=INK, ms=3.5, mfc="white")
            b.set_xlabel("frequency |ω|")
            b.set_title(form[f], fontsize=9, loc="center")
            log_ticks(b, "x", [0.1, 1])
            continue
        q = sel(rows, field=f)
        sd2 = q[0]["closed_form"]
        d = np.array([abs(v["dx"]) + abs(v["dy"]) if f == "grid" else np.hypot(v["dx"], v["dy"]) for v in q])
        t = np.linspace(0, 26, 200)
        b.plot(t, fields[f].correlation(t, 0.0), color=PURPLE)
        b.errorbar(d, col(q, "measured") / sd2, yerr=3 * col(q, "se") / sd2, fmt="o", color=INK, ms=3.5, mfc="white", lw=1)
        b.set_ylim(-0.08, 1.12)
        b.set_xlabel("$|d_x|+|d_y|$ (pixels)" if f == "grid" else "distance r (pixels)")
        b.set_title(form[f], fontsize=9, loc="center")
    h = [Line2D([], [], color=PURPLE, label="closed form"),
         Line2D([], [], color=INK, marker="o", mfc="white", ms=4, lw=1, label="measured on 400 images, ±3 standard errors")]
    fig.legend(handles=h, loc="outside lower center", ncols=2)
    save(fig, "s01_families.png")


def _dct2(x):
    from scipy.fft import dctn
    return dctn(x, norm="ortho")


# ============================================================================== s02
def fig_s02():
    """Theorems 1, 3, 4, 5 and 7."""
    fig, axs = plt.subplots(2, 3, figsize=(WIDTH, 6.1), layout="constrained")
    ax = axs[0, 0]
    r = read("e01_poisson_limit.csv")
    x = col(r, "le_cam")
    o = np.argsort(x)
    ax.loglog(x[o], x[o], ":", color=MUTED)
    ax.loglog(x[o], col(r, "stein_chen")[o], "-", color=BLUE)
    ax.loglog(x[o], col(r, "tv")[o], "o", color=INK, ms=4.5)
    ax.loglog(x[o], col(r, "lower")[o], "--", color=TEAL)
    for key, t in (("le_cam", "Le Cam"), ("stein_chen", "Stein–Chen"), ("tv", "exact"), ("lower", "lower bound")):
        ax.text(3.3, col(r, key).max(), t, va="center", fontsize=8.5)
    ax.set_xlim(0.018, 60)
    ax.set_xlabel(r"$\sum p_i^2$  (λ = 5)")
    ax.set_ylabel("total variation distance")
    panel(ax, "a", "Poisson limit (Theorem 1)")

    ax = axs[0, 1]
    r = [q for q in read("e01_decompounding.csv") if q["n"] == 100000]
    for m, c, mk in (("geometric(0.5)", BLUE, "o"), ("logarithmic(0.5)", ORANGE, "s"), ("Borel(0.3)", TEAL, "^")):
        q = [v for v in r if v["marks"] == m and v["lam"] <= 2]
        ax.loglog(col(q, "sd_theory"), col(q, "sd_measured"), mk, color=c, ms=4.5, mfc="none", label=f"{m} marks")
    q = [v for v in r if v["lam"] == 4]
    ax.loglog(col(q, "sd_theory"), col(q, "sd_measured"), "x", color=MUTED, ms=4.5, label="all marks, λ = 4")
    lim = [1.5e-3, 0.4]
    ax.plot(lim, lim, color=INK, lw=0.8)
    ax.set_xlabel("standard error, Theorem 3")
    ax.set_ylabel("measured (400 flat fields)")
    ax.legend(loc="upper left")
    panel(ax, "b", "marks recovered from the sum")

    ax = axs[0, 2]
    r = sel(read("e01_tails.csv"), marks="geometric(0.5)", lam=10.0)
    k = col(r, "standard_deviations")
    ax.semilogy(k, col(r, "chernoff"), "--", color=MUTED, label="Chernoff bound")
    ax.semilogy(k, col(r, "exact"), "-", color=INK, label="exact")
    ax.semilogy(k, col(r, "saddlepoint"), "s", color=ORANGE, ms=7, mfc="none", label="saddlepoint formula")
    ax.semilogy(k, col(r, "importance"), "o", color=BLUE, ms=4, label="tilted process, 40k draws")
    ax.set_xticks(k)
    ax.set_xlabel("standard deviations above the mean")
    ax.set_ylabel("tail probability")
    ax.legend(loc="lower left")
    panel(ax, "c", "rare sums (Theorem 4)")

    ax = axs[1, 0]
    r = read("e01_normal_limit.csv")
    for m, c, mk in (("Exp(1)", ORANGE, "s"), ("N(1, 0.5²)", BLUE, "o"), ("N(0, 1)", TEAL, "^")):
        q = sel(r, marks=m)
        ax.loglog(col(q, "lam"), col(q, "sup_distance"), mk, color=c, ms=4.5, label=f"marks {m}")
        if m != "N(0, 1)":
            ax.loglog(col(q, "lam"), col(q, "first_order"), "-", color=c, lw=1.1)
        else:
            y = col(q, "sup_distance")
            ax.loglog(col(q, "lam"), y[-1] * col(q, "lam")[-1] / col(q, "lam"), ":", color=c, lw=1.1)
    ax.set_xlabel("events per sum, λ")
    ax.set_ylabel("distance to the normal law")
    ax.legend(loc="lower left")
    panel(ax, "d", "normal limit (Theorem 5)")

    r = read("e01_haar_coefficients.csv")
    ax = axs[1, 1]
    for kind, c, mk, lab in (("CPP path", BLUE, "o", "CPP path, λ = 1/16"), ("line mosaic", ORANGE, "s", "line mosaic, τ = 0.1")):
        q = sel(r, kind=kind)
        L = col(q, "block")
        ax.errorbar(L, col(q, "atom_measured"), yerr=3 * col(q, "atom_se"), fmt=mk, color=c, ms=5, label=lab)
        t = np.geomspace(2, 64 if kind == "CPP path" else 32, 60)
        ax.plot(t, np.exp(-(t - 1) / 16.0) if kind == "CPP path" else np.exp(-4 * 0.1 * (t - 1) / np.pi), color=c, lw=1.1)
    ax.set_xscale("log")
    log_ticks(ax, "x", [2, 4, 8, 16, 32, 64])
    ax.set_xlabel("block size of the wavelet, L")
    ax.set_ylabel("share of blocks with zero coefficients")
    ax.set_ylim(-0.04, 1.12)
    ax.legend(loc="upper right")
    panel(ax, "e", "the red state (Theorem 7)")

    ax = axs[1, 2]
    q = sel(r, kind="CPP path")
    L = col(q, "block")
    ax.loglog(L, col(q, "excess_kurtosis"), "-", color=BLUE, label="Theorem 7")
    ax.loglog(L, col(q, "excess_kurtosis_measured"), "o", color=INK, ms=5, mfc="white", label="400,000 blocks")
    log_ticks(ax, "x", [2, 4, 8, 16, 32, 64])
    log_ticks(ax, "y", [1, 3, 10, 30])
    ax.set_xlabel("block size of the wavelet, L")
    ax.set_ylabel("excess kurtosis")
    ax.legend(loc="lower left")
    panel(ax, "f", "the heavy tail of the blue state")
    save(fig, "s02_compound_poisson_laws.png")


# ============================================================================== s03
def fig_s03():
    """Theorem 6: the transform matched to the marks."""
    fig, axs = plt.subplots(2, 3, figsize=(WIDTH, 6.0), layout="constrained")
    var = read("e02_stabilised_variance.csv")
    for ax, key, let, name in zip(axs[0], ("emccd", "gaussian", "borel0.3"), "abc",
                                  ("Exp(1) marks (EMCCD)", "N(1, 0.5²) marks (the article)", "Borel(0.3) marks (afterpulses)")):
        for off, c, mk, lab in (("gat", ORANGE, "s", "offset 3a/8 (Anscombe)"), ("matched", BLUE, "o", "matched offset $c^*$")):
            q = sel(var, law=key, offset=off)
            ax.semilogx(col(q, "x"), col(q, "variance"), "-" if off == "matched" else "--", color=c, label=lab)
            m = [v for v in q if v["variance_simulated"] != ""]
            ax.errorbar(col(m, "x"), col(m, "variance_simulated"), yerr=3 * col(m, "se"), fmt=mk, color=c, ms=5, mfc="white")
        ax.axhline(1.0, color=INK, lw=0.7)
        ax.set_ylim(0.0, 1.45)
        log_ticks(ax, "x", [0.3, 1, 3, 10, 30, 100])
        ax.set_xlabel("mean of the pixel, x")
        ax.set_ylabel("variance after the transform")
        panel(ax, let, name)
    axs[0, 0].legend(loc="lower right")

    ax = axs[1, 0]
    q = read("e02_offset_from_flat_field.csv")
    laws = ["poisson", "emccd", "gaussian", "borel0.3", "geometric"]
    short = ["Poisson", "Exp(1)", "N(1, 0.5²)", "Borel(0.3)", "Geom(0.4)"]
    for i, k in enumerate(laws):
        for x, dx, c, mk in ((5.0, -0.13, BLUE, "o"), (20.0, 0.13, TEAL, "^")):
            v = sel(q, law=k, x=x)[0]
            ax.errorbar(i + dx, v["c_mean"], yerr=v["c_sd"], fmt=mk, color=c, ms=5, label=f"one flat field, x = {x:g}" if i == 0 else None)
        ax.plot([i - 0.33, i + 0.33], [v["c_matched"]] * 2, color=INK, lw=1.4, label="$c^*$ of Theorem 6" if i == 0 else None)
        ax.plot([i - 0.33, i + 0.33], [v["c_gat"]] * 2, "--", color=ORANGE, lw=1.4, label="3a/8" if i == 0 else None)
    ax.set_xticks(range(5), short, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_ylabel("offset of the square root")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(-0.45, 1.9)
    panel(ax, "d", "offset read off a flat field")

    den = [r for r in read("e02_low_count_denoising.csv") if r["method"] != "noisy"]
    P = sorted(set(r["peak"] for r in den))
    idx = {(r["image"], r["law"], r["peak"], r["method"]): r["psnr"] for r in den}
    names = sorted(set(r["image"] for r in den))
    for ax, ref, let, title in ((axs[1, 1], "3a/8, exact inverse", "e", "gain of the matched offset"),
                                (axs[1, 2], "3a/8, closed-form inverse", "f", "gain of offset and exact inverse")):
        for k, c, mk, lab in (("poisson", TEAL, "^", "Poisson"), ("emccd", ORANGE, "s", "Exp(1)"),
                              ("borel0.3", BLUE, "o", "Borel(0.3)"), ("borel0.5", PURPLE, "D", "Borel(0.5)")):
            D = np.array([[idx[(n, k, p, "matched offset, exact inverse")] - idx[(n, k, p, ref)] for p in P] for n in names])
            ax.errorbar(P, D.mean(0), yerr=D.std(0, ddof=1) / np.sqrt(len(names)), fmt=mk + "-", color=c, ms=4.5, lw=1.2, label=lab)
        ax.axhline(0.0, color=INK, lw=0.7)
        ax.set_xscale("log")
        log_ticks(ax, "x", P)
        ax.set_xlabel("events per pixel at full brightness")
        ax.set_ylabel("PSNR difference (dB)")
        panel(ax, let, title)
    axs[1, 2].legend(loc="upper right", title="marks")
    save(fig, "s03_matched_transform.png")


# ============================================================================== s04
def fig_s04():
    """Theorems 10 and 11: the sampler against the exact answers."""
    fig, axs = plt.subplots(2, 3, figsize=(WIDTH, 6.3), layout="constrained")
    ax = axs[0, 0]
    g = read("e03_geweke.csv")
    stats_ = [r["statistic"] for r in sel(g, duration="poisson", update="exact")]
    lab = {"alpha": "α", "alpha^2": "α²", "gamma": "γ", "gamma^2": "γ²", "segments": "segments", "states": "states",
           "log(1 + lambda(1))": "log(1+λ)", "tanh mu(1)": "tanh μ", "log sigma2(1)": "log σ²"}
    for upd, c, mk, dx in (("exact", BLUE, "o", 0.0), ("release 1.0", ORANGE, "s", 0.0)):
        for i, s in enumerate(stats_):
            z = np.abs(col(sel(g, update=upd, statistic=s), "z"))
            ax.semilogx(np.maximum(z, 0.03), np.full(z.size, i), mk, color=c, ms=5, mfc="none" if upd != "exact" else c, alpha=0.85)
    ax.axvline(3.0, color=INK, lw=0.8)
    ax.text(3.0, 9.05, "3", fontsize=8.5, va="top", ha="center")
    ax.set_yticks(range(len(stats_)), [lab[s] for s in stats_])
    ax.set_ylim(len(stats_) - 0.4, -1.0)
    log_ticks(ax, "x", [0.1, 1, 10, 100])
    ax.set_xlabel("|z| of the prior mean, 2 million iterations")
    panel(ax, "a", "Geweke's test, three step laws")
    ax.text(0.2, -0.62, "● Theorem 11", color="#1a5fae", fontsize=8.5, va="center")
    ax.text(5.5, -0.62, "□ release 1.0", color="#b8480f", fontsize=8.5, va="center")

    e = read("e03_exact_posterior.csv")
    names = (("exact, C kernel", BLUE, "o", "Theorem 11, C"), ("exact, Python", TEAL, "^", "Theorem 11, Python"),
             ("release 1.0, C kernel", ORANGE, "s", "release 1.0, C"))
    ax = axs[0, 1]
    for k, c, mk, la in names:
        q = sel(e, sampler=k)
        ax.loglog(np.maximum(col(q, "se_boundary"), 1e-5), np.maximum(col(q, "error_boundary"), 1e-5), mk, color=c, ms=5, mfc="none", label=la)
    t = np.array([1e-5, 0.05])
    ax.plot(t, 3 * t, color=INK, lw=0.8)
    ax.text(0.052, 0.15, "3 s.e.", fontsize=8.5, ha="right", va="bottom")
    ax.set_xlabel("standard error of the sampler")
    ax.set_ylabel("largest error of P(boundary)")
    ax.set_ylim(6e-6, 4)
    ax.legend(loc="upper left")
    panel(ax, "b", "45 exactly solved problems")

    ax = axs[0, 2]
    for i, (k, c, mk, la) in enumerate((names[0], names[2])):
        q = sel(e, sampler=k)
        for j, key in enumerate(("error_alpha", "error_gamma")):
            v, x0 = np.sort(col(q, key)), j + (i - 0.5) * 0.36
            ax.plot(x0 + np.linspace(-0.13, 0.13, v.size), v, mk, color=c, ms=3.5, mfc="none", mew=0.9, label=la if j == 0 else None)
            ax.plot([x0 - 0.15, x0 + 0.15], [v.mean()] * 2, color=INK, lw=1.8, label="mean" if i == 1 and j == 1 else None)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks([0, 1], ["concentration α", "concentration γ"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.2, 0.32)
    ax.set_ylabel("posterior mean, sampler − exact")
    ax.legend(loc="upper right")
    panel(ax, "c", "bias of the concentrations")

    r = read("e03_restart_test.csv")
    for ax, key, let, sym in ((axs[1, 0], "alpha", "d", "α"), (axs[1, 1], "gamma", "e", "γ")):
        nb = 20
        for upd, c, ls, la in (("exact", BLUE, "-", "Theorem 11"), ("release 1.0", ORANGE, "--", "release 1.0")):
            q = sel(r, update=upd, statistic=key, duration="poisson")
            h = np.sum([[float(t) for t in v["counts"].split()] for v in q], axis=0)
            n = h.sum()
            ax.stairs(h / n * nb, np.linspace(0, 1, nb + 1), color=c, lw=1.8, ls=ls, label=la, baseline=None)
        s = np.sqrt(nb / n * (1 - 1 / nb))
        ax.axhspan(1 - 3 * s, 1 + 3 * s, color="#d5d5d5", lw=0, zorder=0, label="uniform, ±3 s.d.")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.4)
        ax.set_xlabel(f"prior distribution function at {sym}")
        ax.set_ylabel("density after 50 sweeps")
        ax.legend(loc="lower center")
        panel(ax, let, f"{sym} in {n / 1000:.0f}k independent runs")

    ax = axs[1, 2]
    v = read("e03_speed.csv")
    for eng, c, mk in (("Python", ORANGE, "s"), ("C kernel", BLUE, "o")):
        q = sel(v, engine=eng)
        ax.semilogy(range(len(q)), col(q, "microseconds_per_sweep"), mk, color=c, ms=7, label=eng)
        for i, w in enumerate(q):
            ax.annotate(f"{w['microseconds_per_sweep']:.0f}" if w["microseconds_per_sweep"] >= 10 else f"{w['microseconds_per_sweep']:.1f}",
                        (i, w["microseconds_per_sweep"]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5)
    q = sel(v, engine="Python")
    ax.set_xticks(range(len(q)), [f"{int(w['bins'])} bins\n{int(w['states'])} states" for w in q])
    ax.set_xlim(-0.4, len(q) - 0.25)
    ax.set_ylim(1, 2e4)
    log_ticks(ax, "y", [1, 10, 100, 1000, 10000])
    ax.set_ylabel("microseconds per sweep")
    ax.legend(loc="lower right")
    panel(ax, "f", "speed of one sweep")
    save(fig, "s04_exact_sampler.png")


# ============================================================================== s05
def fig_s05():
    """Theorems 8 and 12: the price of a boundary and the worth of the prior."""
    fig, axs = plt.subplots(2, 3, figsize=(WIDTH, 6.1), layout="constrained")
    ax = axs[0, 0]
    d = read("e04_detection.csv")
    for k0, ls, mk in ((1e-3, "-", "o"), (0.1, "--", "s")):
        for N, c in ((1, TEAL), (8, ORANGE), (64, BLUE)):
            q = sel(d, k0=k0, observations_per_side=float(N))
            x = np.linspace(0, 2.0, 100) * q[0]["threshold"]
            ax.plot(x * np.sqrt(N / 2), detect.detection_probability(x, N, N, k0), ls, color=c, lw=1.2)
            ax.plot(col(q, "delta_over_sigma") * np.sqrt(N / 2), col(q, "detected"), mk, color=c, ms=4.5, mfc="none")
    ax.set_xlabel(r"true step in standard errors, $\delta$")
    ax.set_ylabel("P(boundary preferred)")
    ax.legend(handles=[Line2D([], [], color=c, marker="", label=f"{N} per side") for N, c in ((1, TEAL), (8, ORANGE), (64, BLUE))]
              + [Line2D([], [], color=MUTED, marker="o", mfc="none", label="κ₀ = 0.001"),
                 Line2D([], [], color=MUTED, marker="s", mfc="none", ls="--", label="κ₀ = 0.1")], loc="lower right", fontsize=8)
    ax.set_xlim(0, 7.5)
    panel(ax, "a", "detection of a step (Theorem 12)")

    ax = axs[0, 1]
    p = read("e04_posterior_boundary.csv")
    for J, c, mk in ((1.0, TEAL, "^"), (4.0, ORANGE, "s"), (28.0, BLUE, "o")):
        q = sel(p, pairs=J)
        x = np.linspace(0, 2, 80)
        half, extra, odds = q[0]["threshold"], q[0]["price_variance"], q[0]["prior_log_odds"]
        ax.plot(x * half, detect.detection_probability(x * half, 4 * J, 4 * J, 1e-3, odds - extra), color=c, lw=1.2)
        ax.errorbar(col(q, "delta_over_sigma"), col(q, "detected"), yerr=col(q, "se"), fmt=mk, color=c, ms=5, mfc="white",
                    label=f"{J:g} pair{'s' if J > 1 else ''}")
    ax.set_xlabel("true step / σ between two groups of 4 bins")
    ax.set_ylabel("P(posterior boundary > 1/2)")
    ax.legend(loc="lower right")
    panel(ax, "b", "the full model, exact posterior")

    ax = axs[0, 2]
    f = read("e04_filter_boundaries_real.csv")
    i, tick, name = 0, [], []
    for s in (2.0, 3.0):
        for deg, c, mk in (("ideal", BLUE, "o"), ("bicubic", ORANGE, "s")):
            q = sel(f, scale=s, degradation=deg)
            for w in q:
                b = w["log_bayes_factor"]
                ax.plot([i, i], [0, b], color=c, lw=1)
                ax.plot(i, b, mk, color=c, ms=5, mfc=c if w["posterior_boundary"] > 0.9 else "white")
                i += 1
            tick.append(i - (len(q) + 1) / 2)
            name.append(f"×{s:g} {deg}")
            i += 1.2
    ax.set_yscale("symlog", linthresh=10)
    ax.set_yticks([-10, 0, 10, 100, 1000], ["−10", "0", "10", "100", "1000"])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(tick, name, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_ylabel("log Bayes factor for the boundary")
    ax.legend(handles=[Line2D([], [], color=MUTED, marker="o", ls="", label="posterior > 0.9"),
                       Line2D([], [], color=MUTED, marker="o", mfc="white", ls="", label="posterior < 0.9")], loc="upper right", fontsize=8)
    panel(ax, "c", "boundaries of the learned filters")
    stamp(ax, REAL, 0.02, 0.03, 7.5, ha="left")

    ax = axs[1, 0]
    h = np.arange(0, 17)
    from dwt_hdpcpp.poisson import renewal
    for fam, c, ls, la in (("poisson", BLUE, "-", "Poisson steps, λ = 4"), ("geometric", ORANGE, "--", "geometric steps, same mean")):
        ax.plot(h, prior_theory.mosaic_correlation(renewal.step_pmf(fam, 4.0, 400), 16), ls, color=c, marker="o" if fam == "poisson" else "s", ms=4, label=la)
    ax.set_xlabel("distance h along the coefficients (bins)")
    ax.set_ylabel(r"prior correlation, $\mathbb{E}(d-h)_+/\mathbb{E}d$")
    ax.legend(loc="upper right")
    panel(ax, "d", "what the prior assumes (Theorem 8)")

    ax = axs[1, 1]
    y, x, lin, cpp = _twin_example()
    n = np.arange(x.size)
    ax.plot(n, y, "o", color=MUTED, ms=4, mfc="white", label="data, σ = 0.4")
    ax.step(n, x, where="mid", color=INK, lw=1.2, label="truth")
    ax.plot(n, lin, "--", color=ORANGE, lw=1.4, label="best linear estimate")
    ax.plot(n, cpp, "-", color=BLUE, lw=1.6, label="HDP-CPP")
    ax.set_xlabel("bin")
    ax.set_ylabel("coefficient")
    ax.set_ylim(min(y.min(), x.min()) - 1.9, max(y.max(), x.max()) + 0.3)
    ax.legend(loc="lower center", ncols=2, fontsize=8)
    panel(ax, "e", "one path of the prior, denoised")

    ax = axs[1, 2]
    t = read("e04_prior_against_gaussian_twin.csv")
    sig = sorted(set(r["noise_sd"] for r in t))
    for key, c, mk, la in (("mse_data", MUTED, "x", "data"), ("mse_linear", ORANGE, "s", "best linear estimate"), ("mse_cpp", BLUE, "o", "HDP-CPP")):
        m = [np.mean(col(sel(t, noise_sd=s), key)) for s in sig]
        e = [np.std(col(sel(t, noise_sd=s), key), ddof=1) / np.sqrt(len(sel(t, noise_sd=s))) for s in sig]
        ax.errorbar(sig, m, yerr=e, fmt=mk + "-", color=c, ms=5, lw=1.2, label=la)
    ax.plot(sig, [np.mean(col(sel(t, noise_sd=s), "mse_linear_theory")) for s in sig], ":", color=INK, lw=1.4, label="linear, exact (Theorem 8)", zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax, "x", sig)
    log_ticks(ax, "y", [0.001, 0.01, 0.1, 1])
    ax.set_xlabel("noise standard deviation σ")
    ax.set_ylabel("mean squared error")
    h, la = ax.get_legend_handles_labels()
    o = [la.index(k) for k in ("data", "best linear estimate", "linear, exact (Theorem 8)", "HDP-CPP")]
    ax.legend([h[i] for i in o], [la[i] for i in o], loc="lower right", fontsize=8)
    panel(ax, "f", "the prior against its Gaussian twin")
    save(fig, "s05_price_of_a_boundary.png", MIXED)


def _twin_example():
    """One data set of e04-twin (noise 0.4) with both estimates."""
    from dwt_hdpcpp import native
    from dwt_hdpcpp.hdpcpp import HDPCPP, HDPCPPConfig, NodeStats
    from dwt_hdpcpp.poisson import renewal
    T, K, lam, sig = 24, 6, 4.0, 0.4
    p = renewal.step_pmf("poisson", lam, 6 * T)
    G = prior_theory.same_state_probability(p, T, K)
    rng = np.random.default_rng(23)
    lv, st = rng.standard_normal(K), renewal.sample_segments(p, T, rng)
    z, k = np.empty(T, dtype=np.int64), 0
    for a, b in zip(st, list(st[1:]) + [T]):
        z[a:b] = k
        k = (k + 1 + rng.integers(K - 1)) % K
    x = lv[z]
    y = x + sig * rng.standard_normal(T)
    cfg = HDPCPPConfig(K=10, m0=0.0, k0=sig ** 2, a0=3.0, b0=2 * sig ** 2, a_lam=1.0, b_lam=0.25)
    s = NodeStats.from_data(y[None, :])
    m = HDPCPP(cfg, np.random.default_rng(1))
    m.init_from_path(s, np.zeros(T, dtype=np.int64))
    return y, x, G @ np.linalg.solve(G + sig ** 2 * np.eye(T), y), native.run(m, s, 20000, 2000, seed=1)["mean"]


# ============================================================================== s06
def fig_s06():
    """Theorem 9: what the steps can tell."""
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 3.2), layout="constrained")
    ax = axs[0]
    m = read("e05_marginal_step.csv")
    for (a, b), c, mk in (((1.0, 0.5), BLUE, "o"), ((1.0, 0.25), TEAL, "^"), ((4.0, 1.0), ORANGE, "s")):
        q = sel(m, a_lam=a, b_lam=b)
        ax.semilogy(col(q, "d"), col(q, "closed_form"), "-", color=c, lw=1.1)
        ax.semilogy(col(q, "d"), col(q, "measured"), mk, color=c, ms=4.5, mfc="none", label=f"λ ~ Ga({a:g}, {b:g})")
    log_ticks(ax, "y", [0.003, 0.01, 0.03, 0.1, 0.3])
    ax.set_xlabel("length of a segment visited once")
    ax.set_ylabel("probability")
    ax.legend(loc="lower left")
    panel(ax, "a", "one visit: 1 + NB(a, b/(1+b))")

    ax = axs[1]
    k = read("e05_step_information.csv")
    nm = {"poisson": "Poisson", "geometric": "geometric", "negbin": "NB(4)"}
    for tr, mo, c, mk in (("geometric", "poisson", RED, "D"), ("poisson", "geometric", BLUE, "o"), ("negbin", "poisson", ORANGE, "s"),
                          ("negbin", "geometric", TEAL, "^")):
        q = sel(k, truth=tr, model=mo)
        ax.loglog(col(q, "lam"), col(q, "steps_for_3_nats"), mk + "-", color=c, ms=4.5, lw=1.2,
                  label=f"{nm[tr]} against {nm[mo]}")
    log_ticks(ax, "x", [1, 2, 4, 8, 16])
    log_ticks(ax, "y", [1, 3, 10, 30, 100])
    ax.set_xlabel("mean step − 1, λ")
    ax.set_ylabel("steps for 3 nats of evidence")
    ax.set_ylim(0.4, 6000)
    ax.legend(loc="upper right", title="true law against the closest")
    panel(ax, "b", "steps needed to tell two laws apart")

    ax = axs[2]
    s = read("e05_step_laws.csv")
    fits = (("poisson", BLUE, "Poisson"), ("negbin4", TEAL, "NB, r = 4"), ("negbin_learned", PURPLE, "NB, r learned"), ("geometric", ORANGE, "geometric"))
    for i, tr in enumerate(("poisson", "negbin", "geometric")):
        for j, (f, c, la) in enumerate(fits):
            v = col(sel(s, truth=tr, fit=f), "brier")
            ax.errorbar(i + (j - 1.5) * 0.17, v.mean(), yerr=1.96 * v.std(ddof=1) / np.sqrt(v.size), fmt="os^D"[j], color=c, ms=5.5,
                        label=la if i == 0 else None)
    ax.set_xticks(range(3), ["Poisson", "NB(4)", "geometric"])
    ax.set_xlabel("true step law")
    ax.set_ylabel("Brier score of the boundaries")
    ax.set_ylim(0, None)
    ax.legend(loc="lower right", title="fitted step law", ncols=2, fontsize=8)
    panel(ax, "c", "60 segmentations per law")
    save(fig, "s06_steps.png")


# ============================================================================== s07
def fig_s07():
    """Theorems 13 and 14: exact risk, best filters."""
    rows, fil = read("e06_exact_risk.csv"), read("e06_optimal_filters.csv")
    fig = plt.figure(figsize=(WIDTH, 7.4), layout="constrained")
    top, bot = (g.subgridspec(1, n, width_ratios=w) for g, n, w in zip(fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0]), (2, 3), ([1, 1.12], [1.05, 1.15, 1.0])))
    ax = fig.add_subplot(top[0])
    for s, c, mk in ((2.0, BLUE, "o"), (3.0, ORANGE, "s")):
        q = sel(rows, scale=s)
        x = col(q, "exact_risk")
        ax.errorbar(x, 100 * (col(q, "measured") / x - 1), yerr=100 * col(q, "se") / x, fmt=mk, color=c, ms=4, mfc="none", lw=0.7,
                    label=f"×{s:g}: {len(q)} comparisons")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(-9, 9)
    ax.set_xlabel("exact mean squared error (computed, no image)")
    ax.set_ylabel("measured on 200 images − exact (%)")
    ax.legend(loc="lower left")
    panel(ax, "a", "the exact risk is the measured error")

    ax = fig.add_subplot(top[1])
    order = ["lines", "grid", "leaves", "boolean", "power"]
    M = (("bicubic", MUTED, "x", "bicubic"), ("start", AMBER, "v", "Daub-8 start"), ("lanczos3", TEAL, "^", "Lanczos-3"),
         ("hdpcpp_ll", BLUE, "o", "HDP-CPP LL (trained on T91)"), ("ideal", ORANGE, "s", "DCT interpolation"))
    q = sel(rows, scale=2.0, degradation="bicubic")
    for i, f in enumerate(order):
        v = {r["method"]: r for r in sel(q, field=f)}
        lm = v["bicubic"]["lmmse_risk"]
        for m, c, mk, la in M:
            ax.plot(10 * np.log10(v[m]["exact_risk"] / lm), i, mk, color=c, ms=6, mfc="none" if mk in "ov" else c, label=la if i == 0 else None)
        ax.plot(10 * np.log10(v["bicubic"]["best_filter_risk"] / lm), i, "|", color=INK, ms=13, mew=1.6, label="best 16-tap filter for the law" if i == 0 else None)
    ax.set_yticks(range(len(order)), [FAMILY[f] for f in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(-0.06, 2.35)
    ax.set_xlabel("loss against the best linear estimator (dB), ×2 bicubic")
    ax.legend(loc="center right")
    panel(ax, "b", "exact risk of five up-scalers")

    ax = fig.add_subplot(bot[0])
    q = read("e06_t91_spectrum_real.csv")
    f, P = col(q, "frequency"), col(q, "power")
    ax.loglog(f / np.pi, P, "o", color=ORANGE, ms=5, label="28 T91 images (real)")
    i0 = int(np.argmin(np.abs(f - np.pi / 2)))
    for sl, ls, r in ((-3, "-", f > 0.35), (-2, ":", f < 0.9)):
        ref = P[i0] if sl == -3 else P[2] * (f[i0] / f[2]) ** sl
        ax.loglog(f[r] / np.pi, ref * (f[r] / f[i0]) ** sl, ls, color=INK, lw=1.2, label=rf"slope $1/|\omega|^{{{-sl}}}$")
    ax.axvline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.text(0.54, 1.6e3, "band edge ×2", fontsize=8.5, rotation=90, ha="left", va="bottom")
    log_ticks(ax, "x", [0.03, 0.1, 0.3, 1])
    ax.set_xlabel("frequency / π")
    ax.set_ylabel("power spectrum")
    ax.legend(loc="lower left", fontsize=8)
    panel(ax, "c", "spectrum of photographs")
    stamp(ax, REAL, 0.97, 0.94, 7.5)

    ax = fig.add_subplot(bot[1])
    spec = FilterSpec.for_scale(2)
    w = np.linspace(0, np.pi, 400)
    amp = lambda a: ((np.cos(np.outer(w, spec.tap_offsets)) * spec.weights) @ spec.Dinv) @ a
    get = lambda k: np.array([float(t) for t in sel(fil, scale=2.0, degradation="ideal", filter=k)[0]["amplitude"].split()])
    ax.plot(w / np.pi, (w <= np.pi / 2).astype(float), color=MUTED, lw=1, label="ideal pass band")
    ax.plot(w / np.pi, amp(spec.normalised(daub8_start(spec))), "--", color=AMBER, label="Daub-8 start")
    ax.plot(w / np.pi, amp(get("T91 least squares")), color=ORANGE, lw=3.2, alpha=0.55, label="learned from T91 (real)")
    ax.plot(w / np.pi, amp(get("lines")), color=BLUE, lw=1.4, label="from a line mosaic's covariance")
    ax.plot([0.5], [0.5], "o", color=INK, ms=5)
    ax.annotate("1/2 at the band edge", (0.5, 0.5), xytext=(0.56, 0.62), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    ax.set_xlabel("frequency / π")
    ax.set_ylabel("amplitude of the scaling filter (×2)")
    ax.set_ylim(-0.12, 1.5)
    ax.legend(loc="upper right", fontsize=8)
    panel(ax, "d", "the same filter without an image")

    ax = fig.add_subplot(bot[2])
    kinds = ["start", "learned", "lines", "boolean", "leaves", "grid", "power 1/w^2", "power 1/w^3", "power 1/w^4"]
    names = ["Daub-8 start", "HDP-CPP", "line mosaic", "Boolean discs", "dead leaves", "grid mosaic", "1/|ω|²", "1/|ω|³", "1/|ω|⁴"]
    for (s, deg), c, mk in (((2.0, "ideal"), BLUE, "o"), ((2.0, "bicubic"), ORANGE, "s"), ((3.0, "ideal"), TEAL, "^"), ((3.0, "bicubic"), PURPLE, "D")):
        v = [sel(fil, scale=s, degradation=deg, filter=k)[0]["loss_db_t91"] for k in kinds]
        ax.plot(v, range(len(kinds)), mk, color=c, ms=5.5, mfc="none", label=f"×{s:g} {deg}")
    ax.set_xscale("log")
    log_ticks(ax, "x", [0.001, 0.01, 0.1, 1])
    ax.set_yticks(range(len(kinds)), names)
    ax.invert_yaxis()
    ax.set_xlabel("loss on T91 against least squares (dB)")
    ax.legend(loc="lower right", fontsize=8)
    panel(ax, "e", "loss on real images")
    stamp(ax, REAL, 0.03, 0.94, 7.5, ha="left")
    save(fig, "s07_exact_risk.png", MIXED)


# ============================================================================== s08
def fig_s08():
    """Theorem 15: learning curves."""
    L, T, G, W = (read(n) for n in ("e07_learning_curves.csv", "e07_learning_rates.csv", "e07_gallery_rate_real.csv", "e07_pair_weights_real.csv"))
    fig, axs = plt.subplots(2, 3, figsize=(WIDTH, 6.6), layout="constrained")
    J = np.array(sorted(set(r["J"] for r in L)))
    est = (("least squares", ORANGE, "s", "white"), ("HDP-CPP, own", BLUE, "o", "white"), ("HDP-CPP, common", BLUE, "D", BLUE))
    for ax, (f, v), let in zip(axs.ravel()[:4], (("gauss-lines", 0.0), ("lines", 0.0), ("leaves", 0.0), ("lines", 100.0)), "abcd"):
        th = sel(T, field=f, noise_variance=v)[0]
        R = th["best_risk"]
        ax.plot(J, 100 * th["rate_field"] / J / R, "-", color=INK, lw=1.1, label="Theorem 15")
        if not f.startswith("gauss"):
            ax.plot(J, 100 * th["rate_gaussian"] / J / R, ":", color=INK, lw=1.3, label="the same for its Gaussian twin")
        for e, c, mk, mfc in est:
            x = [col(sel(L, field=f, noise_variance=v, J=j, estimator=e), "excess") / R for j in J]
            ax.errorbar(J, [100 * q.mean() for q in x], yerr=[100 * q.std(ddof=1) / np.sqrt(q.size) for q in x], fmt=mk, color=c, ms=5, mfc=mfc,
                        label=e.replace("own", "own variances").replace("common", "common variance"))
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_ticks(ax, "x", J)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _p: f"{t:g}"))
        ax.set_xlabel("training pairs J (48 × 48 pixels)")
        ax.set_ylabel("excess error (% of the best)")
        panel(ax, let, FAMILY[f].replace("Gaussian twin", "Gaussian twin") + (", noise σ = 10" if v else ""))
    ax = axs[1, 1]                                                # which criterion does an estimator serve?
    look = {"least squares": (ORANGE, "s", "white"), "mean-PSNR filter": (TEAL, "^", TEAL), "HDP-CPP, own": (BLUE, "o", "white"), "HDP-CPP, common": (BLUE, "D", BLUE)}
    for deg, ls in (("ideal", "-"), ("bicubic", "--")):
        q = [sel(W, scale=2.0, degradation=deg, J=28.0, estimator=e)[0] for e in look]
        xy = 1000 * np.array([[abs(v["loss_pooled_db"]), abs(v["loss_mean_psnr_db"])] for v in q])
        for (x, y), (c, mk, mfc) in zip(xy, look.values()):
            ax.plot(x, y, mk, color=c, ms=7, mfc=mfc, mew=1.3, zorder=4)
        o = [3, 0, 1, 2] if deg == "ideal" else [3, 0, 1, 2]
        ax.plot(xy[o, 0], xy[o, 1], ls, color=MUTED, lw=0.9, zorder=1, label=f"×2 {deg}")
    ax.set_xlabel("loss in the pooled error (0.001 dB)")
    ax.set_ylabel("loss in the mean PSNR (0.001 dB)")
    ax.set_xlim(-0.12, 2.6)
    ax.set_ylim(-0.12, 3.4)
    ax.legend(loc="upper right", fontsize=8)
    panel(ax, "e", "T91, 28 pairs: two criteria")
    stamp(ax, REAL, 0.03, 0.03, 7.5, ha="left")
    ax = axs[1, 2]
    for (s, deg), ls in (((2.0, "ideal"), "-"), ((3.0, "bicubic"), "--")):
        for e, c, mk, mfc in (("least squares", ORANGE, "s", "white"), ("mean-PSNR filter", TEAL, "^", TEAL)):
            q = sel(G, scale=s, degradation=deg, estimator=e)
            ax.errorbar(col(q, "J"), col(q, "loss_db_measured"), yerr=col(q, "se_db"), fmt=mk, color=c, ms=5, mfc=mfc)
            ax.plot(col(q, "J"), col(q, "loss_db_theory"), ls, color=c, lw=1.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax, "x", [1, 2, 4, 8, 16, 28, 64])
    log_ticks(ax, "y", [0.0001, 0.001, 0.01, 0.1])
    ax.set_xlabel("training pairs J (T91 images)")
    ax.set_ylabel("loss in the pooled error (dB)")
    ax.legend(handles=[Line2D([], [], color=MUTED, ls="-", lw=1.1, label="×2 ideal"), Line2D([], [], color=MUTED, ls="--", lw=1.1, label="×3 bicubic")], loc="upper right", fontsize=8)
    panel(ax, "f", "T91: learning curves, Theorem 15 (lines)")
    stamp(ax, REAL, 0.03, 0.03, 7.5, ha="left")
    h, la = axs[0, 1].get_legend_handles_labels()
    k = {t: v for t, v in zip(la, h)}
    k["filter with the highest mean PSNR"] = Line2D([], [], color=TEAL, marker="^", ls="")
    fig.legend(list(k.values()), list(k), loc="outside lower center", ncols=3)
    save(fig, "s08_learning_curves.png", MIXED)


# ============================================================================== s09
def fig_s09():
    """Theorem 16: edges against the Gaussian twin with the same covariance."""
    rows = read("e08_gaussian_twins.csv")
    fig = plt.figure(figsize=(WIDTH, 6.6), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1.0])
    top = gs[0].subgridspec(2, 5)
    m = studies.bundled("ideal", 2)
    for i, (name, lab) in enumerate((("lines", "line mosaic"), ("gauss-lines", "Gaussian twin"))):
        rng = np.random.default_rng(11 + i)
        Y = np.clip(studies.study_fields()[name].sample((144, 144), rng), 0, 255)
        X = degrade(Y, 2, "ideal", rounding=False)
        ll, full = m.upscale(X, details=False), m.upscale(X)
        c = slice(24, 88)
        for j, (img, t) in enumerate(((Y[c, c], "HR image"), (X[12:44, 12:44], "LR image"), (ll[c, c], "LL path"), (full[c, c], "HDP-CPP"))):
            ax = fig.add_subplot(top[i, j])
            show(ax, img, t if i == 0 and j > 0 else None)
            if j == 0:
                ax.set_ylabel(lab, fontsize=9)
            if j == 0 and i == 0:
                ax.set_title(r"$\bf{(a)}$ HR image", loc="left", fontsize=9)
        ax = fig.add_subplot(top[i, 4])
        d = (np.abs(ll - Y) - np.abs(full - Y))[c, c]
        im = ax.imshow(d, cmap="RdBu", vmin=-20, vmax=20, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.spines[:].set_visible(False)
        if i == 0:
            ax.set_title("error removed (blue)\nor added (red) by the details", loc="center", fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[-20, 0, 20])
        cb.outline.set_visible(False)
    from tables_synthetic import detail_gain
    bot = gs[1].subgridspec(1, 2)
    for k, deg in enumerate(("ideal", "bicubic")):
        ax = fig.add_subplot(bot[k])
        for i, cov in enumerate(("lines", "grid", "leaves", "boolean")):
            for fld, dx, c, mk in (("edges", -0.13, BLUE, "o"), ("Gaussian twin", 0.13, ORANGE, "s")):
                q = sel(rows, covariance=cov, field=fld, degradation=deg)
                a = 10 * np.log10(q[0]["exact_ll"] / q[0]["lmmse"])
                g, se = detail_gain(q)
                ax.plot([i + dx] * 2, [a, a - g], color=c, lw=1.2)
                ax.plot(i + dx, a, mk, color=c, ms=8.5, mfc="white", mew=1.3)
                ax.errorbar(i + dx, a - g, yerr=2 * se, fmt=mk, color=c, ms=4.5)
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_xticks(range(4), [FAMILY[c_] for c_ in ("lines", "grid", "leaves", "boolean")])
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(-1.75, 0.42)
        ax.set_ylabel("error against the best linear\nestimator (dB)")
        panel(ax, "bc"[k], f"×2 {deg}")
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", mfc="white", mew=1.3, ms=8.5, ls="", label="edges, LL path"),
                        Line2D([], [], color=BLUE, marker="o", ms=4.5, ls="", label="edges, HDP-CPP"),
                        Line2D([], [], color=ORANGE, marker="s", mfc="white", mew=1.3, ms=8.5, ls="", label="Gaussian twin, LL path"),
                        Line2D([], [], color=ORANGE, marker="s", ms=4.5, ls="", label="Gaussian twin, HDP-CPP")], loc="outside lower center", ncols=4)
    save(fig, "s09_gaussian_twins.png")


# ============================================================================== s10
def fig_s10():
    """Proposition 17: the noise of one image."""
    est, bl = read("e09_noise_estimation.csv"), read("e09_blind_upscaling.csv")
    fig = plt.figure(figsize=(WIDTH, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05])
    top, bot = gs[0].subgridspec(1, 3), gs[1].subgridspec(1, 5)
    laws = [("poisson", "Poisson"), ("poisson-read", "Poisson,\nread 4"), ("scaled4", "α = 4"), ("emccd-read", "Exp(1),\nread 3"),
            ("afterpulse", "Borel(0.3)")]
    ax = fig.add_subplot(top[0])
    for f, c, mk, dx in (("ramp", INK, "o", -0.27), ("lines", BLUE, "s", -0.09), ("leaves", TEAL, "^", 0.09), ("power", ORANGE, "D", 0.27)):
        for i, (k, _l) in enumerate(laws):
            q = sel(est, field=f, law=k)
            e = col(q, "a_hat") / q[0]["a"]
            ax.errorbar(i + dx, e.mean(), yerr=e.std(ddof=1), fmt=mk, color=c, ms=4.5, label={"ramp": "ramp", "lines": "line mosaic", "leaves": "dead leaves", "power": "power law"}[f] if i == 0 else None)
            if f == "ramp":
                cr = q[0]["crb_a"] / q[0]["a"]
                ax.fill_between([i + dx - 0.09, i + dx + 0.09], 1 - cr, 1 + cr, color="#c9c9c9", lw=0, label="Cramér–Rao, ramp" if i == 0 else None)
    ax.axhline(1, color=INK, lw=0.7)
    ax.set_xticks(range(5), [l_ for _k, l_ in laws])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel("estimated / true dispersion a")
    ax.legend(loc="upper left", ncols=2, fontsize=7.8)
    ax.set_ylim(0.6, 1.75)
    panel(ax, "a", "one 256 × 256 image each")

    ax = fig.add_subplot(top[1])
    real = [r for r in bl if r["dataset"] != "synthetic" and r["law"] != "clean" and r["method"] == "estimated noise"]
    syn = [r for r in bl if r["dataset"] == "synthetic" and r["law"] != "clean" and r["method"] == "estimated noise"]
    bins = np.geomspace(0.5, 8, 33)
    ax.hist([np.clip(col(syn, "variance_ratio"), 0.5, 7.9)], bins=bins, histtype="step", color=PURPLE, lw=1.8, density=False, label=f"synthetic test set ({len(syn)})")
    ax.hist([np.clip(col(real, "variance_ratio"), 0.5, 7.9)], bins=bins, histtype="step", color="#a34a00", lw=1.8, ls="--", label=f"Set5 + Set14 ({len(real)})")
    ax.axvline(1, color=INK, lw=0.7)
    ax.set_xscale("log")
    log_ticks(ax, "x", [0.5, 1, 2, 4, 8])
    ax.set_xlabel("estimated / true noise variance at the mean")
    ax.set_ylabel("images × noise laws")
    ax.legend(loc="upper right", fontsize=8)
    panel(ax, "b", "on the LR images")

    ax = fig.add_subplot(top[2])
    idx = {(r["dataset"], r["image"], r["law"], r["method"]): r["psnr"] for r in bl}
    for i, (k, l_) in enumerate((("poisson", "Poisson"), ("poisson-read", "Poisson,\nread 4"), ("emccd-read", "Exp(1),\nread 3"), ("clean", "no noise"))):
        for ds, dx, c, mk in (("synthetic", -0.15, PURPLE, "o"), ("real", 0.15, "#a34a00", "s")):
            ims = sorted(set((r["dataset"], r["image"]) for r in bl if (r["dataset"] == "synthetic") == (ds == "synthetic")))
            ref = "no denoising"
            g = np.array([idx[(*im, k, "estimated noise")] - idx[(*im, k, ref)] for im in ims])
            ax.errorbar(i + dx, g.mean(), yerr=1.96 * g.std(ddof=1) / np.sqrt(g.size), fmt=mk, color=c, ms=5.5,
                        label=("synthetic test set" if ds == "synthetic" else "Set5 + Set14") if i == 0 else None)
            if k != "clean":
                g = np.array([idx[(*im, k, "known noise")] - idx[(*im, k, ref)] for im in ims])
                ax.plot(i + dx, g.mean(), "_", color=INK, ms=13, mew=1.6, label="noise known" if i == 0 and ds == "real" else None)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(range(4), ["Poisson", "Poisson,\nread 4", "Exp(1),\nread 3", "no noise"])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel("gain over no denoising (dB)")
    ax.legend(loc="lower left", fontsize=8, bbox_to_anchor=(0.0, 0.25))
    panel(ax, "c", "blind noise removal, ×2")

    rng = np.random.default_rng(3)
    m, law = studies.bundled("ideal", 2), studies.noise_laws()["emccd-read"]
    Y = dataset.load("test", "leaves")[1][1]
    X = degrade(Y, 2, "ideal")
    Xn = law.sample(X, rng)
    c = slice(60, 188)
    for j, (img, t) in enumerate(((Y[c, c], "HR image"), (Xn[30:94, 30:94], "LR image, Exp(1) marks, read 3"), (baseline(Xn, 2, "bicubic")[c, c], "bicubic"),
                                  (m.upscale(Xn)[c, c], "HDP-CPP, no denoising"), (m.upscale(Xn, noise="auto")[c, c], "HDP-CPP, noise estimated"))):
        ax = fig.add_subplot(bot[j])
        show(ax, img, t if j else None)
        if j == 0:
            ax.set_title(r"$\bf{(d)}$ HR image", loc="left", fontsize=9)
    save(fig, "s10_blind_noise.png", MIXED)


# ============================================================================== s11
def fig_s11():
    """The synthetic benchmark and models trained on synthetic images only."""
    b, t = read("e10_benchmark.csv"), read("e10_transfer_to_real_images.csv")
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    ax = axs[0]
    order = ["lines", "grid", "leaves", "boolean", "shot", "cluster", "gauss-lines", "gauss-leaves", "power"]
    idx = {(r["image"], r["scale"], r["degradation"], r["method"]): r["psnr"] for r in b}
    im = {f: sorted(set(r["image"] for r in b if r["split"] == "test" and r["family"] == f)) for f in order}
    for m, c, mk, la in (("lanczos3", TEAL, "^", "Lanczos-3"), ("hdpcpp_ll", ORANGE, "s", "HDP-CPP, LL path"), ("hdpcpp", BLUE, "o", "HDP-CPP")):
        for i, f in enumerate(order):
            g = np.array([idx[(n, 2.0, "bicubic", m)] - idx[(n, 2.0, "bicubic", "bicubic")] for n in im[f]])
            ax.plot(g.mean(), i, mk, color=c, ms=6, mfc="none" if m != "hdpcpp" else c, label=la if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(order)), [FAMILY[f].replace("Gaussian twin of", "twin of") for f in order])
    ax.invert_yaxis()
    ax.set_xlabel("gain over bicubic interpolation (dB), ×2 bicubic")
    ax.legend(loc="lower right")
    panel(ax, "a", "synthetic test set")
    pt = {(r["dataset"], r["image"], r["scale"], r["degradation"], r["train"], r["method"]): r["psnr"] for r in t}
    ims = {ds: sorted(set(r["image"] for r in t if r["dataset"] == ds)) for ds in ("Set5", "Set14", "B100")}
    for ax, meth, let, title in ((axs[1], "LL path", "b", "learned filter alone"), (axs[2], "full", "c", "full method")):
        for (s, deg), c, mk, dx in (((2.0, "ideal"), BLUE, "o", -0.24), ((2.0, "bicubic"), ORANGE, "s", -0.08), ((3.0, "ideal"), TEAL, "^", 0.08),
                                    ((3.0, "bicubic"), PURPLE, "D", 0.24)):
            for i, ds in enumerate(ims):
                g = np.array([pt[(ds, n, s, deg, "synthetic", meth)] - pt[(ds, n, s, deg, "T91, exact updates", meth)] for n in ims[ds]])
                ax.errorbar(i + dx, g.mean(), yerr=1.96 * g.std(ddof=1) / np.sqrt(g.size), fmt=mk, color=c, ms=5.5, label=f"×{s:g} {deg}" if i == 0 else None)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(3), list(ims))
        ax.set_ylabel("PSNR, trained on synthetic\nminus trained on T91 (dB)")
        panel(ax, let, title)
        stamp(ax, REAL, 0.98, 0.96, 7.5)
    axs[1].set_ylim(-0.078, 0.018)
    axs[2].set_ylim(-0.36, 0.22)
    h, la = axs[1].get_legend_handles_labels()
    fig.legend(h, la, loc="outside lower right", ncols=4)
    save(fig, "s11_benchmark_and_transfer.png", MIXED)


# ============================================================================== s12
def fig_s12():
    """Theorem 19: self-validation across scales."""
    syn, real = read("e11_self_validation.csv"), read("e11_self_validation_real.csv")
    fig, axs = plt.subplots(2, 3, figsize=(WIDTH, 6.8), layout="constrained")
    pool = lambda q, k: np.sum(col(q, "energy") * col(q, k)) / np.sum(col(q, "energy"))
    ax = axs[0, 0]
    for fd, c, mk in (("lines", BLUE, "o"), ("leaves", TEAL, "^"), ("gauss-lines", ORANGE, "s")):
        q = sel(syn, field=fd, blur=0.0)
        ax.plot(col(q, "rho_21"), col(q, "rho_10"), mk, color=c, ms=4.2, mfc="none", mew=0.8, label=FAMILY[fd])
    t = np.array([-0.55, 2.55])
    ax.plot(t, t, color=INK, lw=0.8)
    ax.set_xlim(-0.7, 2.7)
    ax.set_ylim(-0.7, 3.1)
    ax.set_xlabel("gain read off the LR image, relation 2 → 1")
    ax.set_ylabel("best gain, relation 1 → 0")
    ax.legend(loc="upper left", fontsize=8)
    panel(ax, "a", "images without a blur")

    ax = axs[0, 1]
    B = sorted(set(r["blur"] for r in syn))
    for fd, c, mk in (("lines", BLUE, "o"), ("leaves", TEAL, "^")):
        best = np.array([pool(sel(syn, field=fd, blur=b), "rho_10") for b in B])
        read_ = np.array([pool(sel(syn, field=fd, blur=b), "rho_21") for b in B])
        ax.plot(B, best, mk + "-", color=c, ms=6, lw=1.3, label=f"{FAMILY[fd]}: best gain")
        ax.plot(B, read_, mk + ":", color=c, ms=6, mfc="white", lw=1.0, label="read off the LR image")
        ax.plot(np.array(B) / 2, read_, "x", color=INK, ms=6.5, mew=1.4, label="the same, at half the blur" if fd == "leaves" else None, zorder=5)
    ax.set_xlabel("blur of the image (s.d., HR pixels)")
    ax.set_ylabel("gain of the details")
    ax.set_ylim(-0.1, 2.35)
    ax.legend(loc="upper right", fontsize=7.8)
    panel(ax, "b", "a blur w is judged as w/2")

    ax = axs[0, 2]
    for fd, c, mk in (("lines", BLUE, "o"), ("leaves", TEAL, "^")):
        for k, ls, mfc, la in (("gain_best", "-", c, "best gains"), ("gain_sv", ":", "white", "self-validation"), ("gain_three", "--", "white", "three scales")):
            v = np.array([np.mean([r[k] for r in sel(syn, field=fd, blur=b, band="HL")]) for b in B])
            ax.plot(B, v, mk + ls, color=c, ms=5, mfc=mfc, lw=1.3, mec=AMBER if k == "gain_three" else c, label=la if fd == "lines" else None)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("blur of the image (s.d., HR pixels)")
    ax.set_ylabel("PSNR change by the details (dB)")
    ax.legend(loc="lower left", fontsize=8)
    panel(ax, "c", "the third scale repairs it")

    ax = axs[1, 0]
    for deg, c, mk in (("ideal", BLUE, "o"), ("bicubic", ORANGE, "s")):
        q = [r for r in sel(real, degradation=deg, scale=2.0) if r["dataset"] in ("Set14", "B100")]
        ax.plot(np.clip(col(q, "rho_21"), 0, 1), np.clip(col(q, "rho_10"), -0.6, 1.7), mk, color=c, ms=3, mfc="none", mew=0.7, label=f"×2 {deg}")
    t = np.array([0.0, 1.0])
    ax.plot(t, t, color=INK, lw=0.8)
    ax.fill_between(t, -0.7, t / 2, color="#f3c9c9", lw=0, zorder=0)
    ax.text(0.97, -0.52, "here the details lose", ha="right", fontsize=8.5)
    ax.set_xlim(-0.03, 1.04)
    ax.set_ylim(-0.65, 2.15)
    ax.set_xlabel("gain used by the method (clipped to 0…1)")
    ax.set_ylabel("best gain")
    ax.legend(loc="upper left", fontsize=8)
    panel(ax, "d", "Set14 and B100")
    stamp(ax, REAL, 0.98, 0.94, 7.5)

    banks = ("Set5", "Set14", "B100", "U100")
    for ax, deg, let in ((axs[1, 1], "ideal", "e"), (axs[1, 2], "bicubic", "f")):
        for k, dx, c, mk, mfc, la in (("gain_sv", -0.24, BLUE, "o", "white", "self-validation (the method)"), ("gain_three", -0.08, TEAL, "^", TEAL, "three scales"),
                                      ("gain_calibrated", 0.08, ORANGE, "s", ORANGE, "calibrated"), ("gain_best", 0.24, INK, "D", "white", "best gains (needs the HR image)")):
            for i, ds in enumerate(banks):
                q = sel(real, dataset=ds, degradation=deg, scale=2.0, band="HL")
                ax.plot([i + dx] * 2, [0, col(q, k).mean()], color=c, lw=1.0, alpha=0.6)
                ax.plot(i + dx, col(q, k).mean(), mk, color=c, ms=6, mfc=mfc, mew=1.2, label=la if i == 0 else None)
        ax.set_xticks(range(4), banks)
        ax.set_ylim(0, 0.56)
        ax.set_ylabel("PSNR gain of the details (dB)")
        panel(ax, let, f"×2 {deg}: four image banks")
        stamp(ax, REAL, 0.98, 0.94, 7.5)
    h, la = axs[1, 1].get_legend_handles_labels()
    fig.legend(h, la, loc="outside lower center", ncols=4)
    save(fig, "s12_self_validation.png", MIXED)


FIGS = {"s00": fig_s00, "s01": fig_s01, "s02": fig_s02, "s03": fig_s03, "s04": fig_s04, "s05": fig_s05, "s06": fig_s06, "s07": fig_s07,
        "s08": fig_s08, "s09": fig_s09, "s10": fig_s10, "s11": fig_s11,
        "s12": fig_s12}


def main() -> int:
    for n in sys.argv[1:] or list(FIGS):
        FIGS[n]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
