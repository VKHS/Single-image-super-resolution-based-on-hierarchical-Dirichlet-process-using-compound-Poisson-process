"""Figures of the Poisson family (docs/10_poisson_family.md): docs/figures/poisson/*.png.

    python python/scripts/figures_poisson.py              # every figure
    python python/scripts/figures_poisson.py p01 p05      # some of them

The scenario figures (p01-p08) re-run the scenarios of ``dwt_hdpcpp.poisson.scenarios``
at full size (fixed seeds: the same draws as results/poisson/scenarios.csv); the study
figures (p09, p10) read results/poisson/*.csv (python/scripts/run_poisson.py).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "scripts"))

import _style  # noqa: E402
from dwt_hdpcpp import Model  # noqa: E402
from dwt_hdpcpp.baselines import upscale as baseline_upscale  # noqa: E402
from dwt_hdpcpp.datasets import example_image, lr_hr  # noqa: E402
from dwt_hdpcpp.degradation import quantize  # noqa: E402
from dwt_hdpcpp.denoise import denoise_vst  # noqa: E402
from dwt_hdpcpp.metrics import psnr  # noqa: E402
from dwt_hdpcpp.poisson import compound as cp  # noqa: E402
from dwt_hdpcpp.poisson import hawkes as hk  # noqa: E402
from dwt_hdpcpp.poisson import imaging, scenarios, studies  # noqa: E402
from dwt_hdpcpp.synthetic.tags import REAL, REAL_NOISE, figure_metadata, stamp, tag_of  # noqa: E402

FIG = ROOT / "docs" / "figures" / "poisson"
RES = ROOT / "results" / "poisson"

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, RED, INK, MUTED, GRID = "#257de0", "#ec4647", "#191919", "#666666", "#e6e6e6"
FAM = {"poisson": C[0], "negbin": C[2], "geometric": C[1]}
FAM_LABEL = {"poisson": "1 + Poisson(λ)  (HDP-CPP)", "negbin": "1 + NB(r = 4)", "geometric": "geometric  (HDP-HMM)"}

_style.use({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
})


def save(fig, name: str) -> None:
    """Save with the data tag of data/TAGS.csv: a chip above the figure and a PNG text entry."""
    FIG.mkdir(parents=True, exist_ok=True)
    tag = tag_of(FIG / name)
    stamp(fig, tag, 0.995, 1.01, 9)
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white", metadata=figure_metadata(tag))
    plt.close(fig)
    print("wrote", (FIG / name).relative_to(ROOT), flush=True)


def panel(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}")


def note(ax, text: str, x=0.98, y=0.96, ha="right", va="top") -> None:
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, alpha=0.92))


def image(ax, img, title=None, vmin=None, vmax=None, cmap="gray"):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, fontweight="normal", loc="center")


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def checks_of(res) -> dict:
    return {c.quantity: c for c in res.checks}


# ================================================================== p01: S1 and S2
def fig_p01():
    r1, r2 = scenarios.s1_homogeneous(1.0), scenarios.s2_inhomogeneous(1.0)
    d1, d2 = r1.data, r2.data
    c1, c2 = checks_of(r1), checks_of(r2)
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.2))
    ax = axs[0, 0]
    grid = np.linspace(0, 20, 2001)
    for i, p in enumerate(d1["paths"]):
        ax.step(grid, np.searchsorted(p, grid, side="right"), where="post", color=C[i], lw=1.3)
        ax.plot(p, np.arange(1, p.size + 1), "|", color=C[i], ms=5)
    ax.plot(grid, d1["lam"] * grid, "--", color=INK, lw=1, label="E N(t) = λt")
    ax.set_xlabel("t")
    ax.set_ylabel("N(t)")
    ax.legend(loc="upper left")
    panel(ax, "a", f"counting paths, λ = {d1['lam']:g}")
    ax = axs[0, 1]
    k, pk = d1["k"], d1["pk"]
    emp = np.bincount(d1["N"], minlength=k.size)[:k.size] / d1["N"].size
    ax.bar(k, emp, color=C[0], alpha=0.55, width=0.8, label=f"{d1['N'].size} paths (gaps)")
    ax.plot(k, pk, "o-", color=INK, ms=3.5, lw=1, label="Poisson(λT)")
    ax.set_xlabel(f"N(T), T = {d1['T']:g}")
    ax.set_ylabel("probability")
    ax.legend()
    tvc = c1["TV(empirical law of N(T), Poisson(λT))"]
    note(ax, f"mean {c1['E N(T), exponential gaps'].measured:.3f} (λT = {d1['lam'] * d1['T']:g})\n"
             f"var {c1['Var N(T), exponential gaps'].measured:.3f}\nTV {tvc.measured:.4f}")
    panel(ax, "b", "count law: Poisson(λT)")
    ax = axs[0, 2]
    g = d1["gaps"]
    ax.hist(g, bins=np.linspace(0, 4, 60), density=True, color=C[2], alpha=0.55, label=f"{g.size} gaps")
    x = np.linspace(0, 4, 200)
    ax.plot(x, d1["lam"] * np.exp(-d1["lam"] * x), color=INK, lw=1.2, label="λ e^(−λx)")
    ax.set_xlabel("gap between arrivals")
    ax.set_ylabel("density")
    ax.legend()
    note(ax, f"KS {c1['KS(gaps, Exp(λ))'].measured:.4f}\n"
             f"arrival times / T vs U(0,1): KS {c1['KS(arrival times / T, U(0, 1)) - conditional uniformity'].measured:.4f}\n"
             f"corr of increments {c1['corr(N(0, T/2), N(T/2, T)) - independent increments'].measured:+.4f}",
         y=0.62)
    panel(ax, "c", "exponential gaps, conditional uniformity")
    ax = axs[1, 0]
    ax.plot(d2["grid"], d2["lam"], color=INK, lw=1.4, label="λ(t)")
    ax.axhline(d2["lmax"], color=MUTED, ls=":", lw=1, label="λmax")
    from dwt_hdpcpp.poisson import processes as pp
    rng = np.random.default_rng(0)           # the thinning of processes.ipp_thinning, with its uniforms shown
    cand = pp.hpp_uniform(d2["lmax"], d2["T"], rng)
    u = rng.random(cand.size) * d2["lmax"]
    acc = u < 2.0 + 1.5 * np.sin(2 * np.pi * cand / 10.0)
    ax.plot(cand[~acc], u[~acc], "x", color=MUTED, ms=4, alpha=0.7, label="rejected candidate")
    ax.plot(cand[acc], u[acc], "o", color=C[0], ms=4, label="kept (u λmax < λ(t))")
    ax.set_xlabel("t")
    ax.set_ylabel("intensity")
    ax.legend(loc="upper right", ncol=2, fontsize=7.5)
    ax.set_ylim(0, 4.6)
    panel(ax, "d", "thinning (Lewis–Shedler)")
    ax = axs[1, 1]
    t = d2["pooled_times"]
    ax.hist(t, bins=80, density=True, color=C[0], alpha=0.55, label=f"{t.size} arrivals, thinning")
    ax.plot(d2["grid"], d2["lam"] / d2["L"][-1], color=INK, lw=1.3, label="λ(t) / Λ(T)")
    ax.set_xlabel("t")
    ax.set_ylabel("density of the arrival times")
    ax.set_ylim(0, 0.135)
    ax.legend(loc="upper left", ncol=2)
    note(ax, f"E N(T): thinning {c2['E N(T), thinning'].measured:.2f}, time change "
             f"{c2['E N(T), time change'].measured:.2f} (Λ(T) = 40)\n"
             f"acceptance {c2['acceptance rate Λ(T) / (λmax T)'].measured:.4f} (Λ/λmaxT = 0.5714)", y=0.86)
    panel(ax, "e", "arrival times follow λ(t)")
    ax = axs[1, 2]
    q = np.linspace(0.001, 0.999, 300)
    rng = np.random.default_rng(1)
    # time rescaling of one long path (an independent draw of the scenario's construction)
    longp = pp.ipp_thinning(lambda s: 2.0 + 1.5 * np.sin(2 * np.pi * np.asarray(s) / 10.0), 3.5, 20000.0, rng)
    Lc = 2.0 * longp + 1.5 * 10.0 / (2.0 * np.pi) * (1.0 - np.cos(2.0 * np.pi * longp / 10.0))
    gg = np.diff(np.concatenate([[0.0], Lc]))
    ax.plot(stats.expon.ppf(q), np.quantile(gg, q), ".", color=C[0], ms=3, label="rescaled gaps Λ(τi) − Λ(τi−1)")
    ax.plot(stats.expon.ppf(q), np.quantile(np.diff(np.concatenate([[0.0], longp])), q), ".", color=C[1], ms=3,
            label="raw gaps τi − τi−1")
    ax.plot([0, 7], [0, 7], "--", color=INK, lw=1, label="Exp(1)")
    ax.set_xlabel("Exp(1) quantile")
    ax.set_ylabel("sample quantile")
    ax.legend(loc="upper left")
    note(ax, f"{gg.size} gaps: KS of the rescaled gaps {stats.kstest(gg, 'expon').statistic:.4f}\n"
             f"(0.01 % point {2.23 / np.sqrt(gg.size):.4f})", y=0.05, va="bottom")
    panel(ax, "f", "time-rescaling theorem")
    fig.tight_layout()
    save(fig, "p01_poisson_processes.png")


# ================================================================== p02: S3 and S4
def fig_p02():
    r3, r4 = scenarios.s3_spatial(1.0), scenarios.s4_operations(1.0)
    d3, d4 = r3.data, r4.data
    c3, c4 = checks_of(r3), checks_of(r4)
    fig = plt.figure(figsize=(13.5, 7.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0])
    x = d3["x"]
    for j, b in enumerate((0.1, 1.0, 10.0, 100.0)):
        ax = fig.add_subplot(gs[0, j])
        img = d3["images"][b]
        image(ax, img, vmin=0, vmax=max(np.quantile(img, 0.995), 1))
        p = 10 * np.log10(1.0 / np.mean((img / b - x) ** 2))              # y / b against x in [0, 1]
        ax.set_title(f"({'abcd'[j]}) b = {b:g} photons per pixel at x = 1\n{img.sum():.0f} photons, "
                     f"{img.mean():.3g} per pixel\nPSNR of y/b against x: {p:.1f} dB", fontsize=9, loc="left")
        stamp(ax, REAL_NOISE, 0.99, 0.015, 6.5)
    ax = fig.add_subplot(gs[1, 0])
    pts = d3["points"]
    pts = pts[pts[:, 1] < 30]
    ax.plot(pts[:, 0], pts[:, 1], ".", ms=3, color=C[0])
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 30)
    ax.set_aspect("equal")
    ax.set_xlabel("u")
    ax.set_ylabel("v")
    panel(ax, "e", f"planar process, ρ = {d3['rho']:g}")
    ax = fig.add_subplot(gs[1, 1])
    d = d3["nn"]
    rr = np.linspace(0, 3, 200)
    ax.hist(d, bins=np.linspace(0, 3, 50), density=True, color=C[0], alpha=0.55, label=f"{d.size} points (torus)")
    ax.plot(rr, 2 * np.pi * d3["rho"] * rr * np.exp(-np.pi * d3["rho"] * rr ** 2), color=INK, lw=1.2,
            label="2πρr e^(−πρr²)")
    ax.set_xlabel("distance to the nearest neighbour")
    ax.set_ylabel("density")
    ax.legend()
    ck = c3["E nearest-neighbour distance 1/(2√ρ)"]
    note(ax, f"mean {ck.measured:.4f} (1/(2√ρ) = {ck.theory:.4f})\n"
             f"quadrat Var/mean {c3['quadrat dispersion index Var/mean'].measured:.3f}", y=0.62)
    panel(ax, "f", "nearest-neighbour distances")
    ax = fig.add_subplot(gs[1, 2])
    T = d4["T"]
    a, b = d4["demo1"], d4["demo2"]
    ax.plot(a, np.full(a.size, 3), "o", color=C[0], ms=5, label="process 1, λ1 = 1")
    ax.plot(b, np.full(b.size, 2), "s", color=C[1], ms=4.5, label="process 2, λ2 = 2.5")
    allp = np.sort(np.concatenate([a, b]))
    ax.plot(allp, np.full(allp.size, 1), "D", color=INK, ms=3.5, label="superposition, λ1 + λ2")
    kept, rem = d4["thin_demo"]
    ax.plot(kept, np.full(kept.size, 0), "o", color=C[2], ms=5, label="p-thinning of λ = 3: kept (p = 0.3)")
    ax.plot(rem, np.full(rem.size, 0), "x", color=MUTED, ms=4.5, label="removed")
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["thinned", "union", "λ2", "λ1"])
    ax.set_xlim(0, T)
    ax.set_ylim(-0.6, 7.6)
    ax.set_xlabel("t")
    ax.legend(loc="upper left", fontsize=7, borderaxespad=0.1)
    ax.grid(False)
    panel(ax, "g", "superposition and thinning")
    ax = fig.add_subplot(gs[1, 3])
    jit = np.random.default_rng(2).uniform(-0.25, 0.25, (2, d4["K"].size))
    ax.plot(d4["K"] + jit[0], d4["Rm"] + jit[1], ".", ms=2, color=C[2], alpha=0.35, label="Poisson N, thinned")
    kb = d4["kb"]
    ax.plot(kb + jit[0], d4["n_fix"] - kb + jit[1], ".", ms=2, color=C[7], alpha=0.35,
            label=f"fixed N = {d4['n_fix']}, binomial split")
    ax.set_xlabel("kept")
    ax.set_ylabel("removed")
    ax.legend(loc="upper right", markerscale=4)
    note(ax, f"corr(kept, removed) = {c4['thinning: corr(kept, removed) = 0 (independent processes)'].measured:+.3f}"
             f"\nbinomial split: corr = {np.corrcoef(kb, d4['n_fix'] - kb)[0, 1]:+.3f}", x=0.98, y=0.05, va="bottom")
    panel(ax, "h", "thinned parts are independent")
    fig.tight_layout()
    save(fig, "p02_spatial_and_operations.png")


# ================================================================== p03: S5
def fig_p03():
    res = scenarios.s5_compound(1.0)
    d, ck = res.data, checks_of(res)
    lam = d["lam"]
    order = ["degenerate", "gaussian", "gamma", "geometric", "logarithmic", "rademacher"]
    titles = {"degenerate": "D = 2  →  2 Poisson(λ)", "gaussian": "D ~ N(0.3, 1)  →  the article's CPP",
              "gamma": "D ~ Exp(1)  →  Tweedie (p = 1.5)", "geometric": "D ~ Geom(0.4)  →  Pólya–Aeppli",
              "logarithmic": "D ~ Log(0.6)  →  negative binomial", "rademacher": "D = ±1  →  Skellam"}
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.2))
    axs = axs.ravel()
    for i, name in enumerate(order):
        ax = axs[i]
        y = d["samples"][name]
        mk = scenarios.MARKS[name]
        if name in ("degenerate", "geometric", "logarithmic", "rademacher"):
            lo, hi = int(np.floor(np.quantile(y, 0.0005))), int(np.ceil(np.quantile(y, 0.9995)))
            kk = np.arange(lo, hi + 1)
            emp = np.array([np.mean(y == v) for v in kk])
            ax.bar(kk, emp, color=C[i], alpha=0.5, width=0.85, label=f"{y.size // 1000}k draws")
            if name == "degenerate":
                ex = np.where(kk % 2 == 0, stats.poisson.pmf(kk // 2, lam), 0.0)
                lab = "exact: Poisson(λ) on 2ℕ"
            elif name == "geometric":
                ex = cp.panjer(lam, mk.pmf(200), 200)[np.clip(kk, 0, 200)]
                lab = "Panjer recursion"
            elif name == "logarithmic":
                ex = cp.negbin_from_logarithmic(lam, 0.6).pmf(kk)
                lab = "NB(r = −λ/ln(1 − q), 1 − q)"
            else:
                g = cp.fft_law(lam, np.array([0.3, 0.0, 0.7]), 256, offset=-1)
                ex = g[kk % 256]
                lab = "FFT law (circle)"
            ax.plot(kk, ex, "o", color=INK, ms=3, label=lab)
            ax.set_xlabel("y")
        else:
            lo, hi = np.quantile(y, [0.0005, 0.9995])
            bins = np.linspace(lo, hi, 70)
            pos = y[y != 0]
            ax.hist(pos, bins=bins, weights=np.full(pos.size, 1.0 / y.size / np.diff(bins)[0]), color=C[i], alpha=0.5,
                    label=f"{y.size // 1000}k draws (y ≠ 0)")
            xx = np.linspace(lo, hi, 400)
            if name == "gaussian":
                dens, atom = cp.gaussian_cpp_density(xx, lam, 0.3, 1.0)
                lab = "Σ Poisson(n) N(nμ, nσ²)"
            else:
                dens, atom = cp.tweedie_density(np.maximum(xx, 1e-9), lam, 1.0, 1.0)
                lab = "Tweedie series"
            ax.plot(xx, dens, color=INK, lw=1.2, label=lab)
            ax.set_xlabel("y")
            atom_line = f"\nP(Y = 0) {np.mean(y == 0):.4f}\n(e^−λ = {atom:.4f})"
        ax.set_ylabel("probability" if name in ("degenerate", "geometric", "logarithmic", "rademacher") else "density")
        ax.legend(loc="upper right", fontsize=7)
        k = cp.cumulants(lam, mk)
        sk = k[2] / k[1] ** 1.5
        mline = f"mean {ck[f'{name}: mean λ E[D]'].measured:.3f} ({k[0]:.3f})"
        vline = f"var {ck[f'{name}: variance λ E[D²]'].measured:.3f} ({k[1]:.3f})"
        sline = f"skew {ck[f'{name}: skewness κ3/κ2^1.5'].measured:.3f} ({sk:.3f})"
        extra = atom_line if name in ("gaussian", "gamma") else ""
        ax.text(0.98, 0.52, f"{mline}\n{vline}\n{sline}{extra}", transform=ax.transAxes, ha="right", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID))
        panel(ax, "abcdef"[i], titles[name])
    ax = axs[6]
    grid = np.linspace(0, 30, 3001)
    for i, name in enumerate(order):
        times, vals = d["paths"][name]
        yv = cp.path_on_grid(times, vals, grid)
        ax.step(grid, yv, where="post", color=C[i], lw=1.2, label=name)
    ax.set_xlabel("t (rate 1)")
    ax.set_ylabel("Y(t)")
    ax.legend(ncol=2, fontsize=7)
    panel(ax, "g", "one path of every family")
    ax = axs[7]
    rows = []
    for name in order:
        mk = scenarios.MARKS[name]
        u = np.linspace(0, 4, 200)
        cf = np.exp(lam * (mk.cf(u) - 1.0))
        y = d["samples"][name]
        ecf = np.array([np.mean(np.exp(1j * uu * y[:20000])) for uu in u])
        rows.append((name, u, cf, ecf))
    for i, (name, u, cf, ecf) in enumerate(rows):
        ax.plot(u, np.abs(cf), color=C[i], lw=1.3)
        ax.plot(u[::12], np.abs(ecf[::12]), "o", color=C[i], ms=2.8)
    ax.set_xlabel("u")
    ax.set_ylabel("|φ_Y(u)|")
    ax.plot([], [], color=INK, label="exp(λ(φ_D(u) − 1))")
    ax.plot([], [], "o", color=INK, ms=3, label="empirical, 20k draws")
    ax.legend(loc="upper left", bbox_to_anchor=(0.13, 1.0))
    panel(ax, "h", "characteristic functions")
    fig.tight_layout()
    save(fig, "p03_compound_families.png")


# ================================================================== p04: S6 and S7
def fig_p04():
    r6, r7 = scenarios.s6_mixed_cox(1.0), scenarios.s7_shot_noise(1.0)
    d6, d7 = r6.data, r7.data
    c6, c7 = checks_of(r6), checks_of(r7)
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.0))
    ax = axs[0, 0]
    n, m, L = d6["nb"], d6["m"], d6["L"]
    kk = np.arange(0, 70)
    ax.bar(kk, np.bincount(n.astype(int), minlength=70)[:70] / n.size, color=C[2], alpha=0.5, width=0.85,
           label="gamma-mixed Poisson")
    ax.plot(kk, stats.nbinom(L, L / (L + m)).pmf(kk), "o", color=INK, ms=2.8, label=f"NB(L = {L:g})")
    ax.plot(kk, stats.poisson.pmf(kk, m), color=C[0], lw=1.3, label=f"Poisson({m:g}), same mean")
    ax.set_xlabel("N")
    ax.set_ylabel("probability")
    ax.legend()
    note(ax, f"Var N = {c6['gamma-mixed Poisson: Var N = m + m²/L'].measured:.2f}\n(m + m²/L = {m + m * m / L:g})",
         y=0.62)
    panel(ax, "a", "mixed Poisson = negative binomial")
    ax = axs[0, 1]
    image(ax, np.log(d6["lgcp_lam"]), cmap="magma")
    panel(ax, "b", f"LGCP: log λ(u), σ = {d6['sig']:g}, ℓ = {d6['ell']:g} px")
    ax = axs[0, 2]
    cnt = d6["lgcp_cnt"][:64, :64]
    image(ax, cnt, cmap="gray_r", vmin=0, vmax=np.quantile(cnt, 0.99))
    panel(ax, "c", "LGCP counts (64 × 64 crop)")
    ax = axs[0, 3]
    f = d6["fanos"]
    ax.plot(f[:, 0], f[:, 1], "-", color=INK, lw=1.2, label="theory: 1 + Σ(g − 1) Eλ / w²")
    ax.plot(f[:, 0], f[:, 2], "o", color=C[6], ms=5, label="measured")
    ax.axhline(1.0, color=C[0], ls="--", lw=1, label="Poisson process")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("window side w (pixels)")
    ax.set_ylabel("Fano factor Var N / E N")
    ax.legend(loc="upper left")
    panel(ax, "d", "clustering grows with the window")
    ax = axs[1, 0]
    t, X, th = d7["t"], d7["X"], d7["theory"]
    ax.plot(t, X, color=C[1], lw=0.8)
    ax.axhline(th["mean"], color=INK, lw=1.1, label="λ E[D] ∫h")
    ax.axhspan(th["mean"] - np.sqrt(th["variance"]), th["mean"] + np.sqrt(th["variance"]), color=C[1], alpha=0.12,
               label="± √(λ E[D²] ∫h²)")
    ax.set_xlabel("t")
    ax.set_ylabel("X(t)")
    ax.legend(loc="upper right")
    panel(ax, "e", f"shot noise, λ = {d7['rate']:g}, h = e^(−t/τ), τ = {d7['tau']:g}")
    ax = axs[1, 1]
    Xa = d7["Xall"] - d7["Xall"].mean()
    lags = np.arange(0, 4 * d7["lag"], 5)
    ac = np.array([np.mean(Xa[:Xa.size - s] * Xa[s:]) for s in lags]) / np.var(Xa)
    full = scenarios.sn.campbell_1d(d7["rate"], cp.gamma(2.0, 0.5), scenarios.sn.exponential_kernel(d7["tau"], d7["dt"]),
                                    d7["dt"], lags=int(lags.max()))["acov"]
    ax.plot(lags * d7["dt"], full[lags] / full[0], color=INK, lw=1.2, label="Campbell: ∫h(u)h(u+s)du / ∫h²")
    ax.plot(lags * d7["dt"], ac, "o", color=C[1], ms=3, label="measured")
    ax.set_xlabel("lag s")
    ax.set_ylabel("autocorrelation")
    ax.legend()
    panel(ax, "f", "autocorrelation e^(−s/τ)")
    ax = axs[1, 2]
    sk = d7["skews"]
    rr = np.geomspace(0.2, 200, 100)
    c = scenarios.sn.campbell_1d(1.0, cp.gamma(2.0, 0.5), scenarios.sn.exponential_kernel(d7["tau"], d7["dt"]), d7["dt"])
    ax.plot(rr, c["kappa3"] / c["variance"] ** 1.5 / np.sqrt(rr), color=INK, lw=1.2, label="κ3/κ2^1.5 ∝ λ^(−1/2)")
    ax.plot(sk[:, 0], sk[:, 2], "o", color=C[1], ms=6, label="measured")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("rate λ")
    ax.set_ylabel("skewness of X")
    ax.legend()
    panel(ax, "g", "Gaussian limit at high rates")
    ax = axs[1, 3]
    img = d7["psf_img"][:64, :64]
    image(ax, img, cmap="gray", vmin=img.mean() - 3 * img.std(), vmax=img.mean() + 3 * img.std())
    cc = d7["corr"]
    c0 = cc.shape[0] // 2
    ax.set_title(f"(h) photon noise through a PSF (σ = 0.7 px)\nVar {c7['PSF shot noise: Var y = Σh² x'].measured:.2f} "
                 f"(Σh² x = {c7['PSF shot noise: Var y = Σh² x'].theory:.2f}), neighbour corr "
                 f"{c7['PSF shot noise: correlation of neighbours = (h ⋆ h)(1)/Σh²'].measured:.3f} ({cc[c0, c0 + 1]:.3f})",
                 fontsize=8.5, loc="left")
    fig.tight_layout()
    save(fig, "p04_mixed_cox_and_shot_noise.png")


# ================================================================== p05: S8
def fig_p05():
    res = scenarios.s8_levy(1.0)
    d, ck = res.data, checks_of(res)
    fig, axs = plt.subplots(1, 4, figsize=(15.5, 3.8))
    ax = axs[0]
    times, J = d["path"]
    o = np.argsort(times)
    ax.step(np.concatenate([[0], times[o]]), np.concatenate([[0], np.cumsum(J[o])]), where="post", color=C[0], lw=1.2,
            label=f"{J.size} jumps > 10⁻⁴")
    ax.plot([0, 10], [0, 10 * d["a"] / d["b"]], "--", color=INK, lw=1, label="E Γ(t) = a t / b")
    ax.set_xlabel("t")
    ax.set_ylabel("Γ(t)")
    ax.legend(loc="upper left")
    panel(ax, "a", f"gamma process, a = {d['a']:g}, b = {d['b']:g}")
    ax = axs[1]
    x = np.linspace(0, 9, 300)
    ax.plot(x, stats.gamma.pdf(x, d["a"], scale=1 / d["b"]), color=INK, lw=1.4, label="Gamma(a, b)")
    for i, (e, v) in enumerate(d["trunc"].items()):
        ax.hist(v, bins=np.linspace(0, 9, 45), density=True, histtype="step", color=C[i + 1], lw=1.4,
                label=f"CPP of jumps > {e:g} (rate {scenarios.lv.cpp_rate(d['a'], d['b'], e):.1f})")
    ax.set_xlabel("Γ(1)")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    note(ax, f"ε = 10⁻³ with drift: mean {ck['Γ(1) from the CPP of jumps > ε: mean a/b'].measured:.3f}, "
             f"var {ck['Γ(1) from the CPP of jumps > ε: variance a/b²'].measured:.3f}", y=0.4)
    panel(ax, "b", "Γ(1) as a limit of CPPs")
    ax = axs[2]
    K = 15
    def ranked(ws):
        M = np.zeros((len(ws), K))
        for i, w in enumerate(ws):
            s = np.sort(w)[::-1][:K]
            M[i, :s.size] = s
        return M.mean(axis=0)
    ax.semilogy(np.arange(1, K + 1), ranked(d["wg"]), "o-", color=C[0], ms=4, label="normalised gamma jumps")
    ax.semilogy(np.arange(1, K + 1), ranked(d["ws"]), "s--", color=C[1], ms=3.5, label="stick breaking, ranked")
    ax.set_xlabel("rank i")
    ax.set_ylabel("E (i-th largest weight)")
    ax.legend()
    note(ax, f"E max w: {ck['DP(1) by normalised gamma: E max w = Golomb–Dickman'].measured:.4f} / "
             f"{ck['DP(1) by stick breaking: E max w = Golomb–Dickman'].measured:.4f}\n(Golomb–Dickman 0.6243)",
         x=0.03, y=0.05, ha="left", va="bottom")
    panel(ax, "c", "DP(α = 1): two constructions")
    ax = axs[3]
    bins = np.linspace(0, 1, 40)
    ax.hist(d["s2g"], bins=bins, density=True, histtype="step", lw=1.5, color=C[0], label="normalised gamma")
    ax.hist(d["s2s"], bins=bins, density=True, histtype="step", lw=1.5, color=C[1], label="stick breaking")
    ax.hist(d["bw"], bins=bins, density=True, histtype="step", lw=1.5, color=C[2], label="weak limit Dir(γ/K), K = 12")
    ax.axvline(0.5, color=INK, ls="--", lw=1, label="1/(1 + α)")
    ax.set_xlabel("Σ w²  (probability that two draws share an atom)")
    ax.set_ylabel("density")
    ax.set_ylim(0, 4.3)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    note(ax, f"means {np.mean(d['s2g']):.4f}, {np.mean(d['s2s']):.4f}, {np.mean(d['bw']):.4f}\n"
             f"(0.5, 0.5, (γ/K + 1)/(γ + 1) = 0.5417)", y=0.8)
    panel(ax, "d", "Σ w² of the cluster weights")
    fig.tight_layout()
    save(fig, "p05_levy_and_dirichlet.png")


# ================================================================== p06: S9
def fig_p06():
    res = scenarios.s9_hawkes(1.0)
    d, ck = res.data, checks_of(res)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    ax = axs[0]
    times, gen = d["demo"]
    ax.plot(d["grid"], d["intensity"], color=INK, lw=1, label="λ(t)")
    for g in range(int(gen.max()) + 1):
        m = gen == g
        ax.plot(times[m], np.full(m.sum(), -0.25 - 0.22 * g), "|", color=C[min(g, 7)], ms=7,
                label="immigrants" if g == 0 else (f"generation {g}" if g < 4 else None))
    ax.axhline(d["mu"], color=MUTED, ls=":", lw=1)
    ax.set_xlabel("t")
    ax.set_ylabel("intensity")
    ax.set_ylim(top=max(d["intensity"].max() * 1.45, 6))
    ax.legend(loc="upper center", ncol=3, fontsize=7)
    panel(ax, "a", f"Hawkes: μ = {d['mu']:g}, n = {d['n']:g}, β = {d['beta']:g}")
    ax = axs[1]
    f = d["fanos"]
    W = np.geomspace(0.05, 200, 200)
    L = hk.stationary_rate(d["mu"], d["n"])
    ax.plot(W, [hk.count_variance(d["mu"], d["n"], d["beta"], w) / (L * w) for w in W], color=INK, lw=1.3,
            label="exact Var N(W) / (ΛW)")
    ax.plot(f[:, 0], f[:, 2], "o", color=C[0], ms=6, label="measured (Ogata + branching)")
    ax.axhline(1 / (1 - d["n"]) ** 2, color=C[1], ls="--", lw=1, label="1/(1 − n)²: CPP with Borel marks")
    ax.axhline(1, color=MUTED, ls=":", lw=1, label="Poisson")
    ax.set_xscale("log")
    ax.set_xlabel("window W")
    ax.set_ylabel("Fano factor")
    ax.legend(loc="center right", fontsize=7)
    note(ax, f"rate: Ogata {ck['Ogata thinning: rate μ/(1 − n)'].measured:.3f}, branching "
             f"{ck['branching: rate μ/(1 − n)'].measured:.3f} (μ/(1 − n) = 2)", y=0.05, va="bottom")
    panel(ax, "b", "counts over-dispersed by self-excitation")
    ax = axs[2]
    Cs = d["C"]
    kk = np.arange(1, 40)
    ax.semilogy(kk, np.bincount(Cs, minlength=40)[1:40] / Cs.size, "o", color=C[0], ms=4, label=f"{Cs.size // 1000}k trees")
    ax.semilogy(kk, hk.borel_pmf(kk, d["n"]), color=INK, lw=1.2, label="Borel: e^(−nk)(nk)^(k−1)/k!")
    ax.set_xlabel("cluster size k")
    ax.set_ylabel("probability")
    ax.legend()
    note(ax, f"E C {ck['Borel cluster size: E C = 1/(1 − n)'].measured:.3f} (2), Var C "
             f"{ck['Borel cluster size: Var C = n/(1 − n)³'].measured:.3f} (4)\nafterpulsing pixel: Var y / x = "
             f"{ck['afterpulsing pixel: Var y = x/(1 − n)²'].measured / 20:.3f} (1/(1 − 0.3)² = 2.041)",
         x=0.03, y=0.04, ha="left", va="bottom")
    panel(ax, "c", "cluster sizes: the Borel law")
    fig.tight_layout()
    save(fig, "p06_hawkes.png")


# ================================================================== p07: S10
def fig_p07():
    res = scenarios.s10_renewal(1.0)
    d = res.data
    lam, T = d["lam"], d["T"]
    fig, axs = plt.subplots(1, 4, figsize=(15.5, 3.8))
    dd = np.arange(1, 21)
    for fam in ("poisson", "negbin", "geometric"):
        q = d["fam"][fam]
        axs[0].plot(dd, q["p"][1:21], "o-", color=FAM[fam], ms=3.5, label=FAM_LABEL[fam])
        axs[1].plot(dd, q["hazard"][1:21], "o-", color=FAM[fam], ms=3.5)
        axs[2].plot(np.arange(1, 31), q["u"][1:31], "o-", color=FAM[fam], lw=1.2, ms=3)
        law = q["law"]
        k = np.arange(law.size)
        axs[3].plot(k, law, "o-", color=FAM[fam], ms=3, lw=1,
                    label=f"mean {q['Em']:.2f}, sd {np.sqrt(q['Vm']):.2f} (sim. {q['M'].mean():.2f})")
    axs[0].set_xlabel("step d (bins)")
    axs[0].set_ylabel("P(d)")
    axs[0].legend(fontsize=7.5)
    panel(axs[0], "a", f"step laws, mean 1 + λ = {1 + lam:g}")
    axs[1].set_xlabel("d")
    axs[1].set_ylabel("hazard P(D = d) / P(D ≥ d)")
    panel(axs[1], "b", "hazard: memory of the step")
    axs[2].axhline(1 / (1 + lam), color=INK, ls="--", lw=1, label="1 / E[d]  (u(0) = 1)")
    axs[2].set_ylim(0, 0.34)
    axs[2].set_xlabel("bin t")
    axs[2].set_ylabel("u(t) = P(segment starts at t)")
    axs[2].legend(loc="lower right")
    panel(axs[2], "c", "renewal density")
    axs[3].set_xlim(4, 30)
    axs[3].set_xlabel(f"segments on {T} bins")
    axs[3].set_ylabel("probability (exact law)")
    axs[3].set_ylim(top=0.33)
    axs[3].legend(fontsize=7, loc="upper center")
    panel(axs[3], "d", "number of segments")
    fig.tight_layout()
    save(fig, "p07_renewal_steps.png")


# ================================================================== p08: S11
def fig_p08():
    res = scenarios.s11_imaging_noise(1.0)
    d = res.data
    lv_ = d["levels"]
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.0))
    models = imaging.noise_models()
    for i, nm in enumerate(models):
        s = d["stab"][nm.key]
        mom = s["moments"]
        axs[0].plot(lv_, mom[:, 1] / lv_, "o", color=C[i], ms=4)
        axs[0].plot(lv_, nm.variance(lv_) / lv_, "-", color=C[i], lw=1.1, label=nm.label)
        axs[1].plot(lv_, s["matched"], "o-", color=C[i], ms=4, lw=1.1, label=s["vst"])
        axs[2].plot(lv_, s["poisson"], "o-", color=C[i], ms=4, lw=1.1)
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("mean x (grey levels)")
    axs[0].set_ylabel("Var y / x")
    axs[0].set_ylim(0.5, 70)
    axs[0].legend(fontsize=7, loc="upper left")
    panel(axs[0], "a", "variance functions (dots: measured)")
    for ax in axs[1:]:
        ax.axhline(1.0, color=INK, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("mean x (grey levels)")
        ax.set_ylabel("Var f(y)")
    axs[1].set_ylim(0, 1.6)
    axs[1].legend(fontsize=7, loc="lower right")
    panel(axs[1], "b", "matched transform: unit variance")
    axs[2].set_yscale("log")
    panel(axs[2], "c", "Poisson GAT (a = 1) on every model")
    fig.tight_layout()
    save(fig, "p08_imaging_noise.png")


# ================================================================== p09: noise study
def fig_p09():
    summ = read_csv(RES / "noise_family_summary.csv")
    if not summ:
        print("p09: results/poisson/noise_family_summary.csv missing")
        return
    models = imaging.noise_models()
    meths = ["bicubic", "HDP-CPP, no denoising", "HDP-CPP + Poisson denoising (GAT, a = 1)", "HDP-CPP + matched denoising"]
    lab = {meths[0]: "bicubic", meths[1]: "HDP-CPP, no denoising", meths[2]: "HDP-CPP + Poisson GAT (a = 1)",
           meths[3]: "HDP-CPP + matched transform"}
    idx = {(r["noise"], r["method"]): r for r in summ}
    fig = plt.figure(figsize=(15, 8.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1.0])
    ax = fig.add_subplot(gs[0, :4])
    x = np.arange(len(models))
    w = 0.2
    for j, m in enumerate(meths):
        v = [idx[(nm.key, m)]["psnr"] for nm in models]
        ax.bar(x + (j - 1.5) * w, v, width=w * 0.92, color=[C[0], C[1], C[3], C[5]][j], label=lab[m])
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 1.5) * w, vi + 0.05, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.3, rotation=90)
    wkey = "HDP-CPP + matched variance, white-noise sub-band power"
    k = [i for i, nm in enumerate(models) if (nm.key, wkey) in idx]
    for i in k:
        v = idx[(models[i].key, wkey)]["psnr"]
        ax.plot([x[i] + 1.5 * w - w / 2, x[i] + 1.5 * w + w / 2], [v, v], color=INK, lw=2)
        ax.text(x[i] + 1.5 * w + w / 2 + 0.02, v, "white\nsub-band\npower", fontsize=6.3, va="center")
    lo = min(idx[(nm.key, m)]["psnr"] for nm in models for m in meths)
    hi = max(idx[(nm.key, m)]["psnr"] for nm in models for m in meths)
    ax.set_ylim(lo - 1.0, hi + 1.3)
    short = {"poisson": "Poisson", "poisson_gaussian": "Poisson–Gaussian\nσr = 4", "emccd": "EMCCD gain\nD ~ Exp(1)",
             "negbin": "mixed Poisson\nL = 50", "afterpulse": "afterpulsing\nn = 0.3",
             "correlated_shot": "filtered shot noise\na = 4, σh = 0.7 px"}
    ax.set_xticks(x)
    ax.set_xticklabels([short[nm.key] for nm in models], fontsize=8)
    ax.set_ylabel("PSNR (dB), Set5 + Set14, ×2")
    ax.legend(ncol=4, loc="upper center", fontsize=7.5)
    panel(ax, "a", "six noise models of the Poisson family through the up-scaling")
    ax = fig.add_subplot(gs[0, 4:])
    gm = [idx[(nm.key, meths[3])]["psnr"] - idx[(nm.key, meths[1])]["psnr"] for nm in models]
    gp = [idx[(nm.key, meths[2])]["psnr"] - idx[(nm.key, meths[1])]["psnr"] for nm in models]
    ax.barh(x + 0.18, gm, height=0.34, color=C[5], label="matched transform")
    ax.barh(x - 0.18, gp, height=0.34, color=C[3], label="Poisson GAT (a = 1)")
    for xi, a_, b_ in zip(x, gm, gp):
        for v, dy in ((a_, 0.18), (b_, -0.18)):
            ax.text(max(v, 0.0), xi + dy, f" {v:+.2f}".replace("-", "−"), va="center", fontsize=7)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(x)
    ax.set_yticklabels([short[nm.key].split("\n")[0] for nm in models], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("PSNR gain over no denoising (dB)")
    ax.legend(loc="lower right", fontsize=7)
    panel(ax, "b", "what the matched model adds")
    model = Model.load(ROOT / "models" / "hdpcpp_ideal_x2.npz")
    X, Y = lr_hr(example_image("camera"), 2, "ideal")
    box = (slice(150, 270), slice(170, 290))
    for i, nm in enumerate(models):
        Xn = nm.sample(X, np.random.default_rng(1000 + i))
        mat = nm.matched_vst()
        out = quantize(model.upscale(denoise_vst(Xn, model.bank, 2, mat.forward, mat.inverse,
                                                 noise_kernel=nm.noise_kernel())))
        bic = quantize(baseline_upscale(Xn, 2, "bicubic"))
        sub = fig.add_subplot(gs[1, i])
        both = np.concatenate([bic[box], out[box]], axis=0)
        image(sub, both, vmin=0, vmax=255)
        sub.axhline(box[0].stop - box[0].start - 0.5, color="white", lw=1.5)
        sub.set_title(f"({'cdefgh'[i]}) {short[nm.key].split(chr(10))[0]}\nbicubic {psnr(Y, bic, 2):.2f} dB (top)\nmatched {psnr(Y, out, 2):.2f} dB "
                      f"(bottom)", fontsize=8, loc="left")
    fig.tight_layout()
    save(fig, "p09_noise_study.png")


# ================================================================== p10: duration study
def fig_p10():
    syn = read_csv(ROOT / "results" / "synthetic" / "e05_step_laws.csv")
    fil = read_csv(RES / "durations_filter.csv")
    keys = [k for k, _l, _o in studies.DURATIONS]
    labs = {k: lab for k, lab, _o in studies.DURATIONS}
    short = {"poisson": "Poisson", "negbin4": "NB, r = 4", "negbin_learned": "NB, r learned", "geometric": "geometric"}
    kc = {"poisson": C[0], "negbin4": C[2], "negbin_learned": C[6], "geometric": C[1]}
    fig = plt.figure(figsize=(15, 7.6))
    gs = fig.add_gridspec(2, 3)
    if syn:
        truths = ["poisson", "negbin", "geometric"]
        for col, (metric, ylabel, letter) in enumerate((("brier", "Brier score of the boundaries (lower is better)", "a"),
                                                         ("count_error", "E #segments − true #segments", "b"))):
            ax = fig.add_subplot(gs[0, col])
            for j, k in enumerate(keys):
                vals = [np.array([r[metric] for r in syn if r["truth"] == t and r["fit"] == k]) for t in truths]
                m = [v.mean() for v in vals]
                se = [v.std(ddof=1) / np.sqrt(v.size) for v in vals]
                ax.bar(np.arange(3) + (j - 1.5) * 0.2, m, width=0.18, yerr=se, color=kc[k], label=labs[k],
                       error_kw=dict(lw=0.8, capsize=2))
            ax.set_xticks(np.arange(3))
            ax.set_xticklabels([FAM_LABEL[t].split('  ')[0] for t in truths])
            ax.set_xlabel("true steps")
            ax.set_ylabel(ylabel)
            if metric == "count_error":
                ax.axhline(0, color=INK, lw=0.8)
            ax.legend(fontsize=7)
            panel(ax, letter, "synthetic segmentations, 60 data sets per law" if letter == "a"
                  else "over- and under-segmentation")
        sub = gs[0, 2].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.08)
        ax = fig.add_subplot(sub[0])
        Y, z, bnd = studies.hsmm_data("geometric", 100, np.random.default_rng(500))
        ax.plot(np.arange(100), Y.mean(axis=0), ".", color=MUTED, ms=4, label="data (mean of 2 rows)")
        ax.step(np.arange(100), np.array([-1.0, 0.0, 1.0])[z], where="mid", color=INK, lw=1, label="truth")
        ax.tick_params(labelbottom=False)
        ax.set_yticks([-1, 0, 1])
        ax.legend(fontsize=6.5, loc="lower left", ncol=2)
        panel(ax, "c", "one data set with geometric steps")
        ax2 = fig.add_subplot(sub[1], sharex=ax)
        for t in np.flatnonzero(bnd) + 1:
            ax2.axvline(t - 0.5, color=INK, lw=0.6, ls=":")
        opts = {kk: o for kk, _l, o in studies.DURATIONS}
        for k in ("poisson", "geometric", "negbin_learned"):
            fit = studies.fit_segmentation(Y, opts[k], 600, 300, np.random.default_rng(900))
            ax2.plot(np.arange(1, 100) - 0.5, fit["boundary"], color=kc[k], lw=1.1,
                     label={"poisson": "Poisson", "geometric": "geometric", "negbin_learned": "NB, r learned"}[k])
        ax2.set_ylim(0, 1.45)
        ax2.set_yticks([0, 0.5, 1])
        ax2.set_xlabel("bin t (dotted: true boundaries)")
        ax2.set_ylabel("P(boundary)")
        ax2.legend(fontsize=6.3, loc="upper center", ncol=3, handlelength=1.2, columnspacing=0.8)
    if fil:
        groups = [(2, "ideal"), (2, "bicubic"), (3, "ideal")]
        for col, (s, deg) in enumerate(groups):
            ax = fig.add_subplot(gs[1, col])
            for j, k in enumerate(keys):
                rows = [r for r in fil if r["scale"] == s and r["degradation"] == deg and r["fit"] == k]
                if not rows:
                    continue
                b = np.array([[float(v) for v in str(r["boundary_prob"]).split()] for r in rows])
                p = np.array([r["psnr"] for r in rows])
                ax.plot(np.arange(1, b.shape[1] + 1) + (j - 1.5) * 0.08, b.mean(axis=0), "o-", color=kc[k], ms=4,
                        lw=1.1, label=f"{short[k]}: {p.mean():.4f} dB")
            ax.set_ylim(-0.05, 1.12)
            ax.set_xlabel("free frequency bin t (boundary between t − 1 and t)")
            ax.set_ylabel("posterior P(segment boundary)")
            if deg == "bicubic":
                ax.legend(fontsize=6.8, loc="lower right")
            else:
                ax.legend(fontsize=6.8, loc="center left", bbox_to_anchor=(0.21, 0.45))
            panel(ax, "def"[col], f"filter learning ×{s}, {deg}: 28 pairs, 3 seeds")
            stamp(ax, REAL, 0.02, 0.93, 7.5, ha="left")
    fig.tight_layout()
    save(fig, "p10_duration_study.png")


FIGS = {"p01": fig_p01, "p02": fig_p02, "p03": fig_p03, "p04": fig_p04, "p05": fig_p05, "p06": fig_p06,
        "p07": fig_p07, "p08": fig_p08, "p09": fig_p09, "p10": fig_p10}


def main() -> int:
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
