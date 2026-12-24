"""Figures of the documentation: docs/figures/*.png (and the drawn graphical model in docs/diagrams).

    python python/scripts/make_figures.py            # every figure whose inputs exist
    python python/scripts/make_figures.py concept    # figures that need only the bundled models
    python python/scripts/make_figures.py results    # figures drawn from results/*.csv

Inputs: models/*.npz (python/scripts/train_models.py), results/*.csv
(python/scripts/run_experiments.py) and the redistributable images of data/test_images.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "scripts"))

import _style  # noqa: E402
from dwt_hdpcpp import Model, dwt, psnr, quantize  # noqa: E402
from dwt_hdpcpp.baselines import upscale as baseline  # noqa: E402
from dwt_hdpcpp.datasets import example_image, lr_hr  # noqa: E402
from dwt_hdpcpp.filters import FilterSpec, daub8_start, paper_grid_amplitude, two_state_seed  # noqa: E402
from dwt_hdpcpp.interscale import fit_detail_targets  # noqa: E402
from dwt_hdpcpp.synthetic.tags import REAL, figure_metadata, stamp, tag_of  # noqa: E402

FIG = ROOT / "docs" / "figures"
DIA = ROOT / "docs" / "diagrams"
RES = ROOT / "results"
MOD = ROOT / "models"

# reference categorical palette (fixed order) and the two states of the article
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, RED, INK, MUTED, GRID = "#257de0", "#ec4647", "#191919", "#666666", "#e6e6e6"
METHOD_COLOR = {"bicubic": C[0], "lanczos3": C[1], "ideal": C[2], "start": C[3], "hdpcpp_ll": C[4], "hdpcpp": C[5]}
METHOD_LABEL = {"bicubic": "bicubic", "lanczos3": "Lanczos-3", "ideal": "ideal (DCT)", "start": "Daub-8 start",
                "hdpcpp_ll": "HDP-CPP, LL path", "hdpcpp": "HDP-CPP (full)"}
METHODS = ["bicubic", "lanczos3", "ideal", "start", "hdpcpp_ll", "hdpcpp"]

_style.use({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
})


def save(fig, name: str, where: Path = FIG) -> None:
    where.mkdir(parents=True, exist_ok=True)
    tag = tag_of(where / name) or "none"                         # data/TAGS.csv
    if tag != REAL:
        stamp(fig, tag, 0.995, 1.01, 9)
    fig.savefig(where / name, bbox_inches="tight", facecolor="white", metadata=figure_metadata(tag))
    plt.close(fig)
    print("wrote", (where / name).relative_to(ROOT))


def load_model(deg: str, s: int) -> Model:
    return Model.load(MOD / f"hdpcpp_{deg}_x{s}.npz")


def read_csv(name: str) -> list[dict]:
    path = RES / name
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def panel(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}")


def imshow(ax, img, title=None, vmin=0, vmax=255, cmap="gray"):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, fontweight="normal", loc="center")


# ================================================================================ concept
def fig_problem():
    m = load_model("ideal", 2)
    Y = example_image("camera")[96:352, 112:368]
    X, Y = lr_hr(Y, 2, "ideal")
    b = dwt.dwt2(Y, m.bank, 2)
    fig, axs = plt.subplots(1, 4, figsize=(11.5, 3.2), gridspec_kw={"width_ratios": [1, 1, 0.5, 1]})
    imshow(axs[0], Y, "HR image Y (256 x 256)")
    mos = np.vstack([np.hstack([b[(0, 0)] / 2, np.abs(b[(1, 0)]) * 4]),
                     np.hstack([np.abs(b[(0, 1)]) * 4, np.abs(b[(1, 1)]) * 4])])
    imshow(axs[1], np.clip(mos, 0, 255), "level-0 DWT of Y:  LL | LH / HL | HH")
    imshow(axs[2], X, "LR image X = LL / 2\n(ideal LPF at pi/2, decimation)")
    W = m.upscale(X, details=False)
    imshow(axs[3], np.clip(np.abs(Y - W) * 4, 0, 255), "what is missing: |Y - WZP(X)| x 4\n(carried by LH-0, HL-0, HH-0)")
    fig.suptitle("Super-resolution as estimation of the level-0 detail sub-bands (Fig. 1 of the article)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    save(fig, "fig01_problem_definition.png")


def fig_start_and_seed():
    spec = FilterSpec.for_scale(2)
    c0 = daub8_start(spec)
    q, A = paper_grid_amplitude(spec, c0)
    z = two_state_seed(spec)
    zf = np.zeros(16, dtype=int)
    zf[8:] = z
    zf[1:8] = z[1:][::-1]
    zf[0] = 1
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    ax = axs[0]
    x = np.linspace(1, 17, 400)
    gb = np.exp(-(x - 9) ** 2 / (2 * 8)) * 1.5
    gr = np.exp(-(x - 9) ** 2 / (2 * 21)) * 0.3
    ax.plot(x, gb, color=BLUE, label="N_BLUE(9, 8) (scaled)")
    ax.plot(x, gr, color=RED, label="N_RED(9, 21) (scaled)")
    for qi, a, s in zip(q, A, zf):
        col = BLUE if s == 0 else RED
        ax.vlines(qi, 0, a, color=col, lw=1.5)
        ax.plot(qi, a, "o", ms=6, mfc="white", mec=col, mew=1.5)
    ax.set_xlabel("position q on the 16-point grid (DC at 9)")
    ax.set_ylabel("|H| of the symmetrised Daub-8")
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 1.9)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    panel(ax, "a", "Daub-8 start and the two-state seed")
    ax = axs[1]
    qq = np.linspace(1, 17, 400)
    for (vb, vr), ls, lab in (((8, 21), "-", "N(9, 8) vs N(9, 21) (text)"), ((10, 17), "--", "N(9, 10) vs N(9, 17) (Fig. 2)")):
        lb = -0.5 * np.log(vb) - (qq - 9) ** 2 / (2 * vb)
        lr = -0.5 * np.log(vr) - (qq - 9) ** 2 / (2 * vr)
        ax.plot(qq, 1 / (1 + np.exp(lr - lb)), ls, color=INK, lw=1.4, label=lab)
        cross = np.sqrt(np.log(vr / vb) / (1 / vb - 1 / vr))
        ax.axvline(9 + cross, color=MUTED, lw=0.8, ls=ls)
    ax.axhline(0.5, color=MUTED, lw=0.8)
    ax.set_xlabel("position q")
    ax.set_ylabel("P(blue | q), Eq. (2)")
    ax.legend(loc="lower center")
    panel(ax, "b", "Bayes split: blue for |q - 9| < 3.53 / 3.59")
    ax = axs[2]
    for s, col, mk in ((2, C[0], "o"), (3, C[1], "s")):
        sp = FilterSpec.for_scale(s)
        a = sp.normalised(daub8_start(sp))
        w = sp.grid / np.pi
        ax.plot(w, a, mk, color=col, ms=5, label=f"x{s}: {sp.length} taps, M = {sp.M}")
        ww = np.linspace(0, 1, 400)
        ax.plot(ww, sp.amplitude(daub8_start(sp), ww * np.pi) / np.sqrt(s), color=col, lw=1)
        for k in sp.fixed:
            ax.plot(w[k], a[k], mk, color=col, mfc="white", ms=7)
    ax.set_xlabel("frequency w / pi")
    ax.set_ylabel("normalised amplitude A(w) / sqrt(s)")
    ax.legend()
    panel(ax, "c", "start filters (hollow: fixed DC and alias zero)")
    fig.tight_layout()
    save(fig, "fig02_start_and_two_state_seed.png")


def fig_cpp():
    rng = np.random.default_rng(4)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    ax = axs[0]
    n = np.linspace(0, 20, 2001)
    for i, col in enumerate(C[:3]):
        times = np.cumsum(rng.exponential(1 / 0.6, 40))
        D = rng.normal(0.3, 1.0, 40)
        N = np.searchsorted(times, n, side="right")
        Yp = np.concatenate([[0], np.cumsum(D)])[N]
        ax.step(n, Yp, where="post", color=col, lw=1.3)
        ax.plot(times[times < 20], np.concatenate([[0], np.cumsum(D)])[1:][times < 20], "o", ms=3, color=col)
    ax.set_xlabel("n (the 'time' axis: distance along the coefficients)")
    ax.set_ylabel("Y(n) = sum_{i <= N(n)} D_i")
    panel(ax, "a", "compound Poisson paths, rate 0.6, D ~ N(0.3, 1)")
    ax = axs[1]
    T = 7
    for i, col in enumerate(C[:4]):
        lam = rng.gamma(1.0, 2.0)
        mu = 1.0
        prof = []
        while len(prof) < T:
            d = 1 + rng.poisson(lam)
            prof += [mu] * d
            mu = float(np.clip(mu + rng.normal(-0.35, 0.3), -0.1, 1.4))
        ax.step(np.arange(0, T + 1), [1.0] + prof[:T], where="post", color=col, lw=1.5)
    ax.set_xticks(range(0, T + 1))
    ax.set_xlabel("frequency bin t (bin 0 = DC, fixed)")
    ax.set_ylabel("cluster value mu_z(t)")
    panel(ax, "b", "HDP-CPP prior: tied coefficients, Poisson steps")
    ax = axs[2]
    d = np.arange(1, 11)
    from scipy.stats import geom, poisson
    for lam, col in ((1.0, C[0]), (3.0, C[1])):
        ax.plot(d, poisson.pmf(d - 1, lam), "o-", color=col, ms=4, label=f"1 + Poisson({lam:g})  (CPP step)")
        ax.plot(d, geom.pmf(d, 1 / (1 + lam)), "s--", color=col, ms=3, lw=1, label=f"geometric, same mean {1 + lam:g}")
    ax.set_xlabel("segment length d (bins)")
    ax.set_ylabel("probability")
    ax.legend()
    panel(ax, "c", "durations: HDP-CPP vs HDP-HMM")
    fig.tight_layout()
    save(fig, "fig03_compound_poisson_process.png")


def fig_filter_learning():
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 6.6), gridspec_kw={"width_ratios": [1.25, 1]})
    for row, deg in enumerate(("ideal", "bicubic")):
        f = np.load(MOD / f"filter_learning_{deg}_x2.npz")
        spec = FilterSpec.for_scale(2)
        free = spec.free
        amps = f["pair_amplitudes"]
        var = f["pair_variances"]
        W = np.median(var) / var
        post = f["posterior_amplitude"]
        ax = axs[row, 0]
        for j in range(amps.shape[0]):
            off = 0.3 * (j / amps.shape[0] - 0.5)
            ax.scatter(free + off, amps[j, free], s=8 + 22 * np.clip(W[j], 0, 3) / 3, color=MUTED, alpha=0.45, lw=0)
        bp = f["boundary_prob"]
        for t, p in zip(free, bp):
            if p > 0.01:
                ax.axvline(t - 0.5, ymin=0, ymax=0.08 + 0.9 * p, color=INK, lw=1.6 * p + 0.3, alpha=0.8)
        a0 = spec.normalised(f["c_start"])
        ax.plot(np.arange(spec.M), a0, "--", color=C[3], lw=1.4, label="Daub-8 start")
        ax.plot(np.arange(spec.M), post[-1], "-o", color=C[5], ms=4, label="HDP-CPP posterior mean")
        ax.plot([], [], "o", color=MUTED, alpha=0.6, label="highest-PSNR coefficients of the 28 pairs")
        ax.plot([], [], "-", color=INK, lw=2, label="segment boundary (height = posterior prob.)")
        ax.set_xticks(range(spec.M))
        ax.set_xticklabels([f"{k}pi/8" if k else "DC" for k in range(spec.M)])
        ax.set_ylabel("normalised coefficient A_k / sqrt(2)")
        ax.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="white", framealpha=0.85)
        panel(ax, "ab"[row], f"x2, {deg} degradation: observations, clusters, CPP steps")
        ax = axs[row, 1]
        J = post.shape[0]
        for i, k in enumerate(free):
            ax.plot(np.arange(1, J + 1), post[:, k], color=C[i % 8], lw=1.3, label=f"bin {k}")
        ax.set_xlabel("pairs seen (sequential learning)")
        ax.set_ylabel("posterior mean coefficient")
        ax.legend(ncol=7, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), handlelength=1.2,
                  columnspacing=0.8)
        panel(ax, "cd"[row], "posterior after every pair")
    fig.tight_layout()
    save(fig, "fig04_filter_learning.png")


def fig_learned_filters():
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
    w = np.linspace(0, np.pi, 600)
    for ax, s in zip(axs[:2], (2, 3)):
        spec = FilterSpec.for_scale(s)
        ax.plot(w / np.pi, spec.amplitude(daub8_start(spec), w) / np.sqrt(s), "--", color=C[3], lw=1.3, label="Daub-8 start")
        for deg, col in (("ideal", C[5]), ("bicubic", C[0])):
            m = load_model(deg, s)
            ax.plot(w / np.pi, m.spec.amplitude(m.c, w) / np.sqrt(s), color=col, label=f"learned, {deg} degradation")
        ax.plot([0, 1 / s, 1 / s, 1], [1, 1, 0, 0], ":", color=MUTED, lw=1, label="ideal low-pass at pi/s")
        ax.set_xlabel("w / pi")
        ax.set_ylabel("A(w) / sqrt(s)")
        ax.legend(fontsize=7.5)
        panel(ax, "ab"[s - 2], f"x{s}: amplitude responses ({spec.length} taps)")
    ax = axs[2]
    spec = FilterSpec.for_scale(2)
    n = np.arange(spec.length) - (spec.length - 1) / 2
    ax.plot(n, spec.half_to_full(daub8_start(spec)), "--o", color=C[3], ms=3, lw=1, label="Daub-8 start")
    for deg, col in (("ideal", C[5]), ("bicubic", C[0])):
        m = load_model(deg, 2)
        ax.plot(n, m.h, "-o", color=col, ms=3, lw=1.2, label=f"learned, {deg}")
    ax.set_xlabel("tap offset from the centre")
    ax.set_ylabel("h[n]")
    ax.legend(fontsize=7.5)
    panel(ax, "c", "x2 scaling filters (symmetric, 16 taps)")
    fig.tight_layout()
    save(fig, "fig05_learned_filters.png")


def fig_sampler():
    f = np.load(MOD / "filter_learning_ideal_x2.npz")
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
    ns, nseg = f["n_states"], f["n_segments"]
    ts = int(f["trace_step"]) if "trace_step" in f.files else 1
    it = np.arange(ns.size) * ts
    ax = axs[0]
    ax.plot(it, nseg, color=C[0], lw=0.8, label="segments")
    ax.plot(it, ns, ":", color=C[1], lw=1.0, label="occupied states")
    ax.set_xlabel("sweep (28 pairs x 8000)")
    ax.legend(loc="lower right")
    panel(ax, "a", "segments and states")
    ax = axs[1]
    k = 200
    sm = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")
    ax.plot(it, f["alpha"], color=C[2], lw=0.4, alpha=0.35)
    ax.plot(it, f["gamma"], color=C[6], lw=0.4, alpha=0.35)
    ax.plot(it[k - 1:], sm(f["alpha"]), color=C[2], lw=1.4, label="alpha (running mean)")
    ax.plot(it[k - 1:], sm(f["gamma"]), color=C[6], lw=1.4, label="gamma (running mean)")
    ax.set_yscale("log")
    ax.set_xlabel("sweep")
    ax.legend()
    panel(ax, "b", "concentrations")
    ax = axs[2]
    co = f["coassign"]
    im = ax.imshow(co, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    labels = [f"{k}" for k in FilterSpec.for_scale(2).free]
    ax.set_xticks(range(co.shape[0]))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(co.shape[0]))
    ax.set_yticklabels(labels)
    ax.set_xlabel("bin")
    ax.set_ylabel("bin")
    fig.colorbar(im, ax=ax, fraction=0.046)
    panel(ax, "c", "P(two bins share a cluster)")
    ax = axs[3]
    path = f["final_path"]
    lam = f["lam"]
    mu = f["mu"]
    occ = np.unique(path)
    ax.bar(range(occ.size), lam[occ], color=C[0], width=0.6)
    ax.set_xticks(range(occ.size))
    ax.set_xticklabels([f"mu={mu[k]:.2f}" for k in occ], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("lambda_k (mean length 1 + lambda)")
    panel(ax, "d", "CPP rates of the clusters")
    fig.tight_layout()
    save(fig, "fig06_sampler_diagnostics.png")


def fig_decomposition():
    m = load_model("ideal", 2)
    Yfull = example_image("astronaut")
    X, Y = lr_hr(Yfull, 2, "ideal")
    c = dwt.wavedec2(X, m.bank, 2, levels=2)
    mos = dwt.subband_mosaic(c)
    T = fit_detail_targets(Y - dwt.wzp(X, m.h, 2), m.bank, 2, 20)
    det, rho = m.predict_details(X)
    fig = plt.figure(figsize=(12, 6.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.6, 1, 1, 1], hspace=0.28)
    ax = fig.add_subplot(gs[:, 0])
    imshow(ax, mos, "two-level decomposition of the LR image\n(learned bank; |details| normalised)", 0, 1)
    r0, c0, n = 40, 70, 96
    for i, (k, name) in enumerate((((1, 0), "LH-0"), ((0, 1), "HL-0"), ((1, 1), "HH-0"))):
        v = np.percentile(np.abs(T[k][r0:r0 + n, c0:c0 + n]), 99)
        ax1 = fig.add_subplot(gs[0, i + 1])
        imshow(ax1, T[k][r0:r0 + n, c0:c0 + n], f"true {name}", -v, v, "RdBu_r")
        ax2 = fig.add_subplot(gs[1, i + 1])
        imshow(ax2, det[k][r0:r0 + n, c0:c0 + n], f"predicted {name} (rho = {rho[[(0, 1), (1, 0), (1, 1)].index(k)]:.2f})",
               -v, v, "RdBu_r")
    fig.suptitle("astronaut, x2: decomposition and level-0 sub-bands (crop)", x=0.01, ha="left",
                 fontweight="bold", fontsize=10)
    save(fig, "fig07_decomposition_and_level0.png")


def fig_interscale():
    m = load_model("ideal", 2)
    ism = m.interscale
    smp = ism.samples[-1]
    f = np.load(MOD / "filter_learning_ideal_x2.npz")
    occ = f["interscale_group_occupancy"]
    order = np.argsort(-(occ.sum(axis=0)))
    used = [k for k in order if occ[:, k].sum() > 0]
    P = ism.patch
    fig = plt.figure(figsize=(12.5, 4.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])
    sub = gs[:, 0].subgridspec(4, 8, wspace=0.08, hspace=0.25)
    for i, k in enumerate(used[:32]):
        ax = fig.add_subplot(sub[i // 8, i % 8])
        pat = (smp.m[k, :P * P] * ism.f_std[:P * P] + ism.f_mean[:P * P]).reshape(P, P)
        v = np.max(np.abs(pat)) + 1e-9
        imshow(ax, pat, None, -v, v, "RdBu_r")
        ax.set_title(f"{100 * occ[:, k].sum() / occ.sum():.1f}%", fontsize=6.5, fontweight="normal", loc="center")
    fig.text(0.01, 0.97, "(a) gating patterns of the atoms (mean 5 x 5 coarse pattern; share of the training pixels)",
             fontweight="bold", fontsize=9.5)
    ax = fig.add_subplot(gs[0, 1])
    w10 = occ[0, used] / occ[0].sum()
    w21 = occ[1, used] / occ[1].sum()
    x = np.arange(len(used))
    ax.bar(x - 0.2, w10, 0.4, color=C[0], label="relation 1 -> 0 (LR -> HR)")
    ax.bar(x + 0.2, w21, 0.4, color=C[1], label="relation 2 -> 1 (inside LR)")
    ax.set_xticks([])
    ax.set_ylabel("share of the relation")
    ax.legend(fontsize=7.5)
    panel(ax, "b", "the two data sets share the atoms")
    ax = fig.add_subplot(gs[1, 1])
    gain = np.array([np.linalg.norm(smp.B[k, :-1, :], axis=0) for k in used])
    for b, col in enumerate((C[2], C[3], C[4])):
        ax.plot(x, gain[:, b], "o-", ms=3, lw=1, color=col, label=dwt.band_name(dwt.detail_keys(2)[b], 2))
    ax.set_xticks([])
    ax.set_xlabel("atoms, by occupancy")
    ax.set_ylabel("|b_kb| (normalised)")
    ax.legend(ncol=3, fontsize=7.5)
    panel(ax, "c", "strength of the Gaussian operators")
    fig.subplots_adjust(top=0.9, wspace=0.18, hspace=0.45)
    save(fig, "fig08_interscale_atoms.png")


def zoom_figure(name: str, box, deg="ideal", s=2, tag=None):
    m = load_model(deg, s)
    X, Y = lr_hr(example_image(name), s, deg)
    outs = {"bicubic": baseline(X, s, "bicubic"), "ideal": baseline(X, s, "ideal"), "start": baseline(X, s, "start"),
            "hdpcpp_ll": m.upscale(X, details=False), "hdpcpp": m.upscale(X)}
    r0, c0, n = box
    fig, axs = plt.subplots(1, 6, figsize=(13, 2.9))
    imshow(axs[0], Y[r0:r0 + n, c0:c0 + n], "HR\n ")
    for ax, key in zip(axs[1:], ("bicubic", "ideal", "start", "hdpcpp_ll", "hdpcpp")):
        o = quantize(outs[key])
        imshow(ax, o[r0:r0 + n, c0:c0 + n], f"{METHOD_LABEL[key]}\n{psnr(Y, o, s):.2f} dB")
    fig.suptitle(f"{name}, x{s}, {deg} degradation (crop {n} x {n}; PSNR of the whole image)", x=0.01, ha="left",
                 fontweight="bold", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, f"fig10_zoom_{tag or name}.png")


def fig_zooms():
    zoom_figure("horse", (8, 296, 96))
    zoom_figure("coins", (10, 270, 96))
    zoom_figure("text", (40, 110, 96))
    zoom_figure("astronaut", (80, 170, 96))
    zoom_figure("siemens", (64, 64, 128))
    zoom_figure("chelsea", (80, 140, 96), "bicubic", 2, "chelsea_bicubic")
    zoom_figure("rocket", (150, 276, 108), "ideal", 3, "rocket_x3")


def fig_spectra():
    m = load_model("ideal", 2)
    X, Y = lr_hr(example_image("camera"), 2, "ideal")
    outs = {"HR (original)": Y, "bicubic": quantize(baseline(X, 2, "bicubic")),
            "HDP-CPP (full)": quantize(m.upscale(X))}
    fig, axs = plt.subplots(2, 4, figsize=(12.5, 6.2))
    for i, (k, img) in enumerate(outs.items()):
        F = np.fft.fftshift(np.fft.fft2(img - img.mean()))
        imshow(axs[0, i], np.log1p(np.abs(F)), f"log |FFT|: {k}", None, None, "magma")
        imshow(axs[1, i], np.angle(F), f"phase: {k}", -np.pi, np.pi, "twilight")
    ax = axs[0, 3]
    ax.set_axis_on()
    H, W = Y.shape
    yy, xx = np.indices(Y.shape)
    r = np.hypot((yy - H / 2) / H, (xx - W / 2) / W)
    bins = np.linspace(0, 0.5, 26)
    for (k, img), col in zip(outs.items(), (INK, C[0], C[5])):
        P = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
        prof = [P[(r >= a) & (r < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
        ax.semilogy(0.5 * (bins[1:] + bins[:-1]), prof, color=col, label=k, lw=1.3)
    ax.axvline(0.25, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("radial frequency (cycles / pixel)")
    ax.set_ylabel("power")
    ax.legend(fontsize=7)
    ax.set_title("radial power spectrum", fontsize=9)
    ax = axs[1, 3]
    ax.set_axis_on()
    for (k, img), col in list(zip(outs.items(), (INK, C[0], C[5])))[1:]:
        E = np.abs(np.fft.fftshift(np.fft.fft2(img - Y))) ** 2
        prof = [E[(r >= a) & (r < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
        ax.semilogy(0.5 * (bins[1:] + bins[:-1]), prof, color=col, label=k, lw=1.3)
    ax.axvline(0.25, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("radial frequency (cycles / pixel)")
    ax.set_ylabel("error power")
    ax.legend(fontsize=7)
    ax.set_title("radial error spectrum", fontsize=9)
    fig.suptitle("camera, x2, ideal degradation: frequency domain (Figs. 11-20 of the article)", x=0.01, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, "fig11_spectra.png")


def graphical_model():
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def node(x, y, label, obs=False, r=0.28, fs=9):
        ax.add_patch(Circle((x, y), r, facecolor="#dbe9fb" if obs else "white", edgecolor=INK, lw=1.2, zorder=3))
        ax.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=4)

    def text(x, y, s, fs=9):
        ax.text(x, y, s, ha="center", va="center", fontsize=fs)

    def arrow(a, b, ls="-", col=INK):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=1, color=col, linestyle=ls,
                                     shrinkA=12, shrinkB=12, zorder=2))

    def plate(x, y, w, h, label, col=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fill=False,
                                    edgecolor=col, lw=1))
        ax.text(x + 0.06, y + h + 0.06, label, ha="left", va="bottom", fontsize=8, color=col)

    text(0.5, 3.6, "gamma")
    node(1.4, 3.6, "beta")
    text(0.5, 2.6, "alpha")
    node(2.6, 2.6, "pi_k")
    text(0.5, 1.6, "a_l, b_l")
    node(2.6, 1.6, "lam_k", fs=8)
    text(0.5, 0.6, "H")
    node(2.6, 0.6, "th_k", fs=8)
    plate(2.1, 0.15, 1.0, 2.85, "atoms k = 1..K")
    arrow((0.75, 3.6), (1.4, 3.6))
    arrow((1.4, 3.6), (2.6, 2.6))
    arrow((0.75, 2.6), (2.6, 2.6))
    arrow((0.95, 1.6), (2.6, 1.6))
    arrow((0.7, 0.6), (2.6, 0.6))
    xs = [4.2, 5.6, 7.0]
    for i, x in enumerate(xs):
        node(x, 2.9, f"z({i + 1})")
        ax.add_patch(Rectangle((x - 0.28, 1.85), 0.56, 0.42, facecolor="white", edgecolor=INK, lw=1.1))
        text(x, 2.06, f"d_{i + 1}")
        arrow((x, 2.9), (x, 2.1))
        if i:
            arrow((xs[i - 1], 2.9), (x, 2.9))
    text(8.0, 2.9, "...")
    plate(3.7, 1.7, 4.6, 1.6, "segments i = 1..N(T)", RED)
    arrow((2.6, 2.6), (4.2, 2.9), ls="--")
    arrow((2.6, 1.6), (4.2, 2.06), ls=":")
    node(5.6, 0.75, "y_jt", obs=True)
    plate(4.9, 0.2, 2.0, 1.15, "bins t in segment i, pairs j", BLUE)
    arrow((5.6, 1.85), (5.6, 0.75))
    arrow((2.6, 0.6), (5.6, 0.75))
    ax.text(8.6, 1.4, "Y(t) = sum_{i <= N(t)} D_i\nD_i = mu_z(i+1) - mu_z(i)\nd_i = 1 + Poisson(lambda_z(i))",
            fontsize=8.5, va="center", ha="left", color=INK,
            bbox=dict(boxstyle="round", facecolor="#fafafa", edgecolor=GRID))
    ax.set_title("HDP-CPP as implemented: HDP over segment states, compound-Poisson segment lengths",
                 fontsize=10, loc="left")
    save(fig, "hdpcpp_graphical_model.png", DIA)


# ================================================================================ results
def fig_benchmarks():
    rows = read_csv("main_summary.csv")
    if not rows:
        return
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=False)
    for ax, (s, deg) in zip(axs, ((2, "ideal"), (3, "ideal"), (2, "bicubic"), (3, "bicubic"))):
        sets = ["Set5", "Set14", "B100", "U100"]
        x = np.arange(len(sets))
        meths = [mm for mm in METHODS if mm != "bicubic"]
        width = 0.8 / len(meths)
        for i, mm in enumerate(meths):
            vals = []
            for ds in sets:
                r = [q for q in rows if q["dataset"] == ds and q["scale"] == s and q["degradation"] == deg]
                b = [q["psnr"] for q in r if q["method"] == "bicubic"]
                v = [q["psnr"] for q in r if q["method"] == mm]
                vals.append(v[0] - b[0] if v and b else np.nan)
            ax.bar(x + (i - (len(meths) - 1) / 2) * width, vals, width * 0.92, color=METHOD_COLOR[mm],
                   label=METHOD_LABEL[mm])
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(sets)
        ax.set_ylabel("PSNR gain over bicubic (dB)")
        panel(ax, "abcd"[[(2, "ideal"), (3, "ideal"), (2, "bicubic"), (3, "bicubic")].index((s, deg))],
              f"x{s}, {deg} degradation")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig12_benchmarks.png")


def fig_ablation():
    rows = read_csv("ablation.csv")
    if not rows:
        return
    names = []
    for r in rows:
        if r["method"] not in names:
            names.append(r["method"])
    ref = "A2 Daub-8 start (symmetrised)"
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, deg in zip(axs, ("ideal", "bicubic")):
        base = [r["psnr"] for r in rows if r["degradation"] == deg and r["method"] == ref][0]
        vals = [[r["psnr"] for r in rows if r["degradation"] == deg and r["method"] == n][0] - base for n in names]
        y = np.arange(len(names))[::-1]
        cols = [C[5] if n.startswith("A11") else (C[2] if n.startswith("R") else (C[6] if n.startswith("A12") else C[0]))
                for n in names]
        lim = 4.0
        ax.barh(y, np.clip(vals, -lim, None), color=cols, height=0.65)
        for yi, v in zip(y, vals):
            if v < -lim:                                   # clipped bar: label inside it
                ax.text(-lim + 0.15, yi, f"{v:+.2f}", va="center", ha="left", fontsize=7.5, color="white")
            else:
                ax.text(v + (0.05 if v >= 0 else -0.05), yi, f"{v:+.2f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=7.5, color=INK)
        ax.set_xlim(-lim - 0.3, max(vals) * 1.12 + 0.5)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel(f"PSNR - PSNR(A2) (dB), Set14 + B100, x2 (bars clipped at -{lim:g})")
        panel(ax, "ab"[deg == "bicubic"], f"{deg} degradation")
    fig.tight_layout()
    save(fig, "fig13_ablation.png")


def fig_gallery():
    rows = read_csv("gallery_size.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for deg, ls in (("ideal", "-"), ("bicubic", "--")):
        for meth, col in (("LL path", C[4]), ("full", C[5])):
            r = sorted([q for q in rows if q["degradation"] == deg and q["method"] == meth], key=lambda q: q["J"])
            ax.plot([q["J"] for q in r], [q["psnr"] for q in r], ls, marker="o", ms=4, color=col,
                    label=f"{meth}, {deg}")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 7, 14, 28, 56, 91])
    ax.set_xticklabels(["1", "2", "4", "7", "14", "28", "56", "91"])
    ax.set_xlabel("image bank size J (T91 images)")
    ax.set_ylabel("mean PSNR, Set5 + Set14, x2 (dB)")
    ax.legend(fontsize=7.5)
    ax.set_title("size of the training image bank")
    fig.tight_layout()
    save(fig, "fig14_gallery_size.png")


def fig_budget():
    rows = read_csv("gibbs_budget.csv")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
    for deg, col in (("ideal", C[5]), ("bicubic", C[0])):
        r = [q for q in rows if q["degradation"] == deg]
        S = sorted(set(q["sweeps_per_pair"] for q in r))
        for s_ in S:
            v = [q["psnr"] for q in r if q["sweeps_per_pair"] == s_]
            axs[0].plot([s_] * len(v), v, "o", color=col, ms=4, alpha=0.7)
        axs[0].plot(S, [np.mean([q["psnr"] for q in r if q["sweeps_per_pair"] == s_]) for s_ in S], "-", color=col,
                    label=deg)
        spread = []
        for s_ in S:
            A = np.array([[float(t) for t in q["amplitude"].split()] for q in r if q["sweeps_per_pair"] == s_])
            spread.append(np.max(A.std(axis=0)))
        axs[1].plot(S, spread, "-o", color=col, ms=4, label=deg)
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel("blocked Gibbs sweeps per pair")
        ax.legend()
    axs[0].set_ylabel("mean PSNR of the LL path, Set5 + Set14 (dB)")
    axs[1].set_ylabel("largest s.d. of a coefficient over 3 seeds")
    axs[1].set_yscale("log")
    panel(axs[0], "a", "PSNR vs sampling budget (3 seeds)")
    panel(axs[1], "b", "seed-to-seed spread of the learned filter")
    fig.tight_layout()
    save(fig, "fig15_gibbs_budget.png")


def fig_noise():
    rows = read_csv("noise.csv")
    post = read_csv("post_filter.csv")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    settings = []
    meths = []
    for r in rows:
        if r["setting"] not in settings:
            settings.append(r["setting"])
        if r["method"] not in meths:
            meths.append(r["method"])
    x = np.arange(len(settings))
    w = 0.8 / len(meths)
    for i, mm in enumerate(meths):
        v = [[q["psnr"] for q in rows if q["setting"] == st and q["method"] == mm][0] for st in settings]
        ax.bar(x + (i - (len(meths) - 1) / 2) * w, v, w * 0.92, color=C[i], label=mm)
    ax.set_xticks(x)
    ax.set_xticklabels(settings, fontsize=8)
    ax.set_ylabel("PSNR against the clean HR image (dB)")
    lo = min(q["psnr"] for q in rows) - 1
    ax.set_ylim(lo, max(q["psnr"] for q in rows) + 0.6)
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    panel(ax, "a", "compound-Poisson noise on the LR image (Set5 + Set14, x2)")
    ax = axs[1]
    for st, col in (("clean", C[0]), ("poisson a=1", C[1])):
        r = sorted([q for q in post if q["setting"] == st], key=lambda q: q["sigma"])
        ax.plot([q["sigma"] for q in r], [q["psnr"] for q in r], "-o", ms=4, color=col, label=st)
    ax.set_xlabel("post-filter sigma (HR pixels)")
    ax.set_ylabel("PSNR (dB)")
    ax.legend()
    panel(ax, "b", "Gaussian post-filter, no denoising")
    fig.tight_layout()
    save(fig, "fig16_noise_and_post_filter.png")


def fig_runtime():
    rows = read_csv("main_results.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for mm in ("bicubic", "ideal", "hdpcpp_ll", "hdpcpp"):
        for s, mk in ((2, "o"), (3, "s")):
            r = [q for q in rows if q["method"] == mm and q["scale"] == s and q["degradation"] == "ideal"]
            sizes = np.array([_hr_size(q) for q in r]) / 1e6
            ax.plot(sizes, [q["seconds"] for q in r], mk, ms=3, alpha=0.5, color=METHOD_COLOR[mm],
                    label=f"{METHOD_LABEL[mm]}, x{s}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("HR image size (megapixels)")
    ax.set_ylabel("seconds per image (one thread)")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("run time of up-scaling")
    fig.tight_layout()
    save(fig, "fig17_runtime.png")


_SIZES = {}


def _hr_size(q):
    from dwt_hdpcpp.datasets import BENCH_DIRS, EXTERNAL
    key = (q["dataset"], q["image"])
    if key not in _SIZES:
        from PIL import Image
        p = EXTERNAL / "benchmarks" / BENCH_DIRS[q["dataset"]] / f"{q['image']}.png"
        w, h = Image.open(p).size
        _SIZES[key] = w * h
    return _SIZES[key]


def fig_self_validation():
    rows = read_csv("self_validation.csv")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axs[0]
    for b, col in zip(sorted(set(q["band"] for q in rows)), C):
        r = [q for q in rows if q["band"] == b]
        ax.scatter([q["rho_21"] for q in r], [q["rho_10"] for q in r], s=10, color=col, alpha=0.6, lw=0, label=b)
    ax.plot([0, 1.2], [0, 1.2], color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("rho measured on relation 2 -> 1 (LR image only)")
    ax.set_ylabel("best rho on relation 1 -> 0 (needs the HR image)")
    ax.legend(fontsize=7.5)
    panel(ax, "a", "self-validation across scales, per band")
    ax = axs[1]
    imgs = {}
    for q in rows:
        imgs.setdefault((q["dataset"], q["image"]), q)
    gr = [q["gain_sv"] for q in imgs.values()]
    gn = [q["gain_nosv"] for q in imgs.values()]
    ax.scatter(gn, gr, s=10, color=C[5], alpha=0.6, lw=0)
    lo, hi = min(gn + gr), max(gn + gr)
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls="--")
    ax.axhline(0, color=INK, lw=0.6)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel("gain of the detail path without self-validation (dB)")
    ax.set_ylabel("gain with self-validation (dB)")
    panel(ax, "b", "per image (Set14 + B100, x2, ideal)")
    fig.tight_layout()
    save(fig, "fig09_self_validation.png")


def fig_prior():
    rows = read_csv("prior_vs_bank_size.csv")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    styles = (("pooled least squares", C[2], "s", "--"), ("HDP-CPP (Poisson steps)", C[5], "o", "-"),
              ("HDP-HMM (geometric steps)", C[6], "^", ":"))
    for ax, deg in zip(axs, ("ideal", "bicubic")):
        r = [q for q in rows if q["degradation"] == deg]
        Js = sorted(set(q["J"] for q in r))
        for name, col, mk, ls in styles:
            pts = [(q["J"], q["psnr"]) for q in r if q["prior"] == name]
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], mk, color=col, ms=4, alpha=0.5, lw=0)
            ax.plot(Js, [np.mean([p[1] for p in pts if p[0] == J]) for J in Js], ls, color=col, lw=1.5, label=name)
        ax.set_xscale("log")
        ax.set_xticks(Js)
        ax.set_xticklabels([f"{J:g}" for J in Js])
        ax.set_xlabel("image bank size J (T91 images)")
        ax.set_ylabel("mean PSNR of the LL path, Set5 + Set14, x2 (dB)")
        ax.legend(fontsize=7.5, loc="lower right")
        panel(ax, "ab"[deg == "bicubic"], f"prior of the filter, {deg} degradation (points: seeds)")
    fig.tight_layout()
    save(fig, "fig18_prior_vs_bank_size.png")


CONCEPT = [fig_problem, fig_start_and_seed, fig_cpp, fig_filter_learning, fig_learned_filters, fig_sampler,
           fig_decomposition, fig_interscale, fig_zooms, fig_spectra, graphical_model]
RESULTS = [fig_self_validation, fig_benchmarks, fig_ablation, fig_gallery, fig_budget, fig_noise, fig_runtime,
           fig_prior]


def main() -> int:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    todo = (CONCEPT if what in ("all", "concept") else []) + (RESULTS if what in ("all", "results") else [])
    for fn in todo:
        fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
