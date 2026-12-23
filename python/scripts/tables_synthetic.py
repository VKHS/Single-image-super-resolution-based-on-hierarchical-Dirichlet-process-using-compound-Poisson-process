"""Markdown tables of the experiments on synthetic data (docs/12), for make_tables.py: results/synthetic/*.csv -> text."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdpcpp.synthetic import dataset, tags  # noqa: E402

RES = ROOT / "results" / "synthetic"
FAMILY = {"lines": "line mosaic", "grid": "grid mosaic", "leaves": "dead leaves", "boolean": "Boolean discs", "shot": "shot noise",
          "cluster": "cluster noise", "power": "power law", "gauss-lines": "twin of lines", "gauss-grid": "twin of grid",
          "gauss-leaves": "twin of leaves", "gauss-boolean": "twin of Boolean"}
LAW = {"poisson": "one size (Poisson)", "emccd": "Exp(1), EMCCD", "gaussian": "N(1, 0.5²), the article", "borel0.3": "Borel(0.3), afterpulses",
       "borel0.5": "Borel(0.5)", "geometric": "geometric(0.4)"}
STEP = {"poisson": "Poisson", "geometric": "geometric", "negbin": "negative binomial"}
CASES = ((2.0, "ideal"), (2.0, "bicubic"), (3.0, "ideal"), (3.0, "bicubic"))


def read(name: str) -> list[dict]:
    path = RES / name
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def sel(rows, **cond):
    return [r for r in rows if all(r[k] == v for k, v in cond.items())]


def col(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def md(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def minus(t: str) -> str:
    """Typographic minus signs; a zero has no sign."""
    return re.sub(r"[+−](0(?:\.0+)?)(?![0-9.])", r"\1", t.replace("-", "−"))


def num(v: float, digits: int = 3) -> str:
    """Significant digits without exponents for ordinary sizes; m·10^e otherwise."""
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    if -4 <= e < 5:
        return minus(f"{v:.{max(digits - 1 - e, 0)}f}")
    m = f"{v / 10.0 ** e:.{max(digits - 2, 0)}f}"
    sup = str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return minus(f"{m}·10") + sup


def rank_p(p: float) -> str:
    return "< 10⁻⁶" if p < 1e-6 else f"{p:.3f}" if p >= 0.001 else num(p, 2)


# ------------------------------------------------------------------------ data
def data_tables() -> dict[str, str]:
    T, kinds = {}, ("images", "tables", "models", "figures")
    n = {t: dict.fromkeys(kinds, 0) for t in tags.TAGS}
    for p in tags.files():
        rel = p.relative_to(ROOT).as_posix()
        k = "figures" if rel.startswith("docs/") and p.suffix == ".png" else "models" if rel.startswith("models/") and p.suffix != ".json" else \
            "tables" if p.suffix == ".csv" else "images" if rel.startswith("data/") and p.suffix == ".png" else None
        if k:
            n[tags.tag_of(p)][k] += 1
    T["syn_tags"] = md(["Tag", "Meaning"] + [k.capitalize() for k in kinds],
                       [[f"`{t}`", m] + [n[t][k] or "" for k in kinds] for t, m in tags.TAGS.items()])
    rows = dataset.manifest()
    out = []
    for f, fd in dataset.families().items():
        r = [q for q in rows if q["family"] == f]
        p = {k: v for k, v in fd.params.items() if k not in ("twin", "twin_params")}
        text = ", ".join(f"{k} = {num(v, 3)}" for k, v in p.items()) or f"covariance of `{fd.params['twin']}`"
        out.append([f"`{f}`", text, f"{fd.mean:g}, {fd.sd:.1f}", sum(q["split"] == "train" for q in r), sum(q["split"] == "test" for q in r)])
    T["syn_set"] = md(["Family", "Parameters", "Mean, s.d. (grey levels)", "`train/`", "`test/`"], out)
    e = read("e00_covariance.csv")
    if e:
        z = np.abs(col(e, "z"))
        T["syn_e00"] = (f"{len(e)} comparisons, largest deviation {z.max():.2f} standard errors, {int((z > 2).sum())} beyond 2 "
                        f"({0.0455 * len(e):.0f} expected).")
    return T


# ------------------------------------------------------------------------ E1, E2
def law_tables() -> dict[str, str]:
    T = {}
    lim, dec, tail, nor, haar = (read(f"e01_{k}.csv") for k in ("poisson_limit", "decompounding", "tails", "normal_limit", "haar_coefficients"))
    if lim and dec and tail and nor and haar:
        q = [r for r in dec if r["lam"] <= 2]
        ratio = col(q, "sd_measured") / col(q, "sd_theory")
        big = [r for r in nor if r["lam"] == 4096 and r["marks"] != "N(0, 1)"]
        z = np.abs((col(tail, "importance") - col(tail, "exact")) / col(tail, "importance_se"))
        sad = np.abs(col(tail, "saddlepoint") / col(tail, "exact") - 1)
        za = np.abs((col(haar, "atom_measured") - col(haar, "atom")) / col(haar, "atom_se"))
        cpp = [r for r in haar if r["kind"] == "CPP path"]
        k = col(cpp, "excess_kurtosis_measured") / col(cpp, "excess_kurtosis")
        inside = sum(r["lower"] <= r["tv"] <= r["stein_chen"] for r in lim)
        share = col(lim, "tv") / col(lim, "stein_chen")
        T["syn_e01"] = md(["Theorem", "Compared", "Result"], [
            ["1, Poisson limit", f"exact distance of {len(lim)} sums of rare events and the bounds",
             f"inside the bounds in {inside} of {len(lim)}; {100 * share.min():.0f}–{100 * share.max():.0f} % of the Stein–Chen bound"],
            ["3, decompounding", f"scatter of {len(q)} estimates over 400 simulated flat fields and the formula, λ ≤ 2",
             f"ratio {ratio.min():.2f}–{ratio.max():.2f}, median {np.median(ratio):.3f}"],
            ["4, tails", f"{len(tail)} tail probabilities down to {num(col(tail, 'exact').min(), 2)}",
             f"tilted process within {z.max():.1f} standard errors; saddlepoint formula within {100 * sad.max():.1f} %"],
            ["5, normal limit", "distance to the normal law at λ = 4096 and its first-order term",
             "ratio " + ", ".join(f"{r['sup_distance'] / r['first_order']:.4f}" for r in big)],
            ["7, zero coefficients", f"share of constant blocks, {len(haar)} block sizes", f"largest deviation {za.max():.1f} standard errors"],
            ["7, kurtosis", "excess kurtosis of the Haar coefficients, 6 levels", f"ratio {k.min():.3f}–{k.max():.3f}"]])
    var, flat, den = read("e02_stabilised_variance.csv"), read("e02_offset_from_flat_field.csv"), read("e02_low_count_denoising.csv")
    if var and flat and den:
        out = []
        for k in ("poisson", "gaussian", "emccd", "borel0.3", "geometric"):
            f = sel(flat, law=k, x=5.0)[0]
            v = {o: sel(var, law=k, offset=o, x=5.0)[0] for o in ("gat", "matched")}
            out.append([LAW[k], f"{v['gat']['a']:.3g}", f"{v['gat']['c']:.3f}", f"**{v['matched']['c']:.3f}**",
                        f"{f['c_mean']:.3f} ± {f['c_sd']:.3f}", f"{v['gat']['variance']:.3f}", f"**{v['matched']['variance']:.3f}**"])
        T["syn_e02"] = md(["Marks", "a", "offset 3a/8", "matched offset c*", "c* read off a flat field, x = 5", "variance at x = 5, 3a/8", "matched"], out)
        P = sorted(set(r["peak"] for r in den))
        idx = {(r["image"], r["law"], r["peak"], r["method"]): r["psnr"] for r in den}
        names = sorted(set(r["image"] for r in den))
        d = lambda k, p, a, b: np.mean([idx[(n, k, p, a)] - idx[(n, k, p, b)] for n in names])
        mo, ei, cf = "matched offset, exact inverse", "3a/8, exact inverse", "3a/8, closed-form inverse"
        out = []
        for k in ("poisson", "emccd", "borel0.3", "borel0.5"):
            out.append([LAW[k]] + [f"{minus(f'{d(k, p, mo, ei):+.2f}')} / {minus(f'{d(k, p, mo, cf):+.2f}')}" for p in P])
        T["syn_e02_psnr"] = md(["PSNR of the matched offset (dB) against 3a/8 with the exact / closed-form inverse"] + [f"peak {p:g}" for p in P], out)
    return T


# ------------------------------------------------------------------------ E3, E4, E5
def sampler_tables() -> dict[str, str]:
    from scipy import stats
    T = {}
    g, r, e, f = read("e03_geweke.csv"), read("e03_restart_test.csv"), read("e03_exact_posterior.csv"), read("e03_filters_real.csv")
    if g and r and e:
        out = []
        for upd, lab in (("exact", "**Theorem 11**"), ("release 1.0", "release 1.0")):
            for d in STEP:
                z = np.abs(col(sel(g, duration=d, update=upd), "z"))
                p, runs = [], 0
                for s in ("alpha", "gamma", "lambda(1)", "mu(1)", "sigma2(1)"):
                    h = np.sum([[float(t) for t in v["counts"].split()] for v in sel(r, duration=d, update=upd, statistic=s)], axis=0)
                    runs = int(h.sum())
                    p.append(stats.chisquare(h).pvalue)
                q = sel(e, duration=d, sampler=("exact" if upd == "exact" else upd) + ", C kernel")
                out.append([lab, STEP[d], f"{z.max():.1f}", rank_p(min(p)), f"{col(q, 'error_boundary').max():.4f}",
                            minus(f"{col(q, 'error_alpha').mean():+.3f}")])
                lab = ""
        T["syn_e03"] = md(["Update", "Steps", "Geweke: largest \\|z\\| of 9 statistics", f"{runs:,} independent runs: smallest of 5 p-values".replace(",", " "),
                           "exact posterior, 15 problems: largest error of P(boundary)", "mean error of E[α]"], out)
    if f:
        out = []
        for s, deg in CASES:
            v = {u: sel(f, scale=s, degradation=deg, update=u) for u in ("exact", "release 1.0")}
            a = {u: np.array([[float(t) for t in q["amplitude"].split()] for q in v[u]]) for u in v}
            out.append([f"×{s:g} {deg}", f"{col(v['exact'], 'psnr').mean():.4f}", f"{col(v['release 1.0'], 'psnr').mean():.4f}",
                        f"{max(np.ptp(col(v[u], 'psnr')) for u in v):.4f}", f"{np.abs(a['exact'].mean(0) - a['release 1.0'].mean(0)).max():.4f}",
                        f"{col(v['exact'], 'gamma').mean():.2f} / {col(v['release 1.0'], 'gamma').mean():.2f}"])
        T["syn_e03_filters"] = md(["Filter (real data: T91)", "PSNR on Set5 + Set14, Theorem 11", "release 1.0", "range over 3 seeds",
                                   "largest difference of a coefficient", "E[γ], Theorem 11 / release 1.0"], out)
    c, a_ = read("e03_truncation.csv"), read("e03_atoms_real.csv")
    if c:
        Ks = sorted(set(q["K"] for q in c))
        z = np.abs((col(c, "simulated") - col(c, "tv")) / col(c, "se"))
        T["syn_e03_truncation"] = md(["Distance of the weak limit to the Dirichlet process, exact (first order)"] + [f"K = {k:g}" for k in Ks],
                                     [[f"{n:g} labels, γ = {g:g}"] + ["{:.3f} ({:.3f})".format(*(sel(c, labels=n, gamma=g, K=k)[0][v] for v in ("tv", "first_order"))) for k in Ks]
                                      for n in (5.0, 10.0, 20.0) for g in (1.0, 3.3)])
        T["syn_e03_truncation_check"] = f"Simulation of both laws: {len(c)} comparisons, largest deviation {z.max():.1f} standard errors."
    if a_:
        Ks = sorted(set(q["K"] for q in a_))
        T["syn_e03_atoms"] = md(["Filter (real data: T91), PSNR on Set5 + Set14 (segments)"] + [f"K = {k:g}" for k in Ks],
                                [[f"×{s:g} {dg}"] + ["{:.4f} ({:.2f})".format(*(sel(a_, scale=s, degradation=dg, K=k)[0][v] for v in ("psnr", "segments"))) for k in Ks] for s, dg in CASES])
    d, p, t = read("e04_detection.csv"), read("e04_posterior_boundary.csv"), read("e04_prior_against_gaussian_twin.csv")
    if d and p and t:
        z = np.abs((col(d, "detected") - col(d, "closed_form")) / col(d, "se"))
        T["syn_e04_detection"] = f"{len(d)} comparisons, largest deviation {z.max():.1f} standard errors."
        out = []
        for J in sorted(set(q["pairs"] for q in p)):
            q = sel(p, pairs=J)
            th, x2 = sel(q, relative_to_threshold=1.0)[0], sel(q, relative_to_threshold=1.5)[0]
            out.append([f"{J:g}", f"{th['price_mean']:.1f}", f"{th['price_variance']:.1f}", f"{-th['prior_log_odds']:.1f}", f"{th['threshold']:.2f}",
                        f"{th['detected']:.2f} / {th['closed_form']:.2f}", f"{x2['detected']:.2f} / {x2['closed_form']:.2f}"])
        T["syn_e04_posterior"] = md(["Pairs", "price of the mean (nats)", "of the variance", "of the prior", "threshold Δ/σ",
                                     "detected at the threshold: measured / formula", "at 1.5 thresholds"], out)
        out = []
        for s in sorted(set(q["noise_sd"] for q in t)):
            q = sel(t, noise_sd=s)
            m = {k: col(q, k).mean() for k in ("mse_data", "mse_linear", "mse_linear_theory", "mse_cpp", "mse_hmm")}
            out.append([f"{s:g}", num(m["mse_data"]), num(m["mse_linear_theory"]), num(m["mse_linear"]), f"**{num(m['mse_cpp'])}**", num(m["mse_hmm"]),
                        f"{m['mse_linear_theory'] / m['mse_cpp']:.1f}"])
        T["syn_e04_twin"] = md(["Noise σ", "data", "best linear estimate: exact", "measured", "HDP-CPP", "HDP-HMM", "linear / HDP-CPP"], out)
    s, k = read("e05_step_laws.csv"), read("e05_step_information.csv")
    if s:
        fits = (("poisson", "Poisson steps (HDP-CPP)"), ("negbin4", "NB steps, r = 4"), ("negbin_learned", "NB steps, r learned"),
                ("geometric", "geometric steps (HDP-HMM)"))
        name = {"poisson": "1 + Poisson(λ)", "negbin": "1 + NB(r = 4)", "geometric": "geometric"}
        out = []
        for tr in name:
            best = min(col(sel(s, truth=tr, fit=f_), "brier").mean() for f_, _l in fits)
            for f_, lab in fits:
                q = sel(s, truth=tr, fit=f_)
                b = col(q, "brier")
                txt = f"{b.mean():.4f}"
                out.append([name[tr] if f_ == "poisson" else "", lab, (f"**{txt}**" if b.mean() - best < 5e-5 else txt) + f" ± {b.std(ddof=1) / np.sqrt(b.size):.4f}",
                            f"{col(q, 'f1').mean():.3f}", minus(f"{col(q, 'count_error').mean():+.2f}"), f"{col(q, 'true_segments').mean():.1f}",
                            f"{col(q, 'mean_r').mean():.1f}" if f_ == "negbin_learned" else ""])
        T["poisson_durations_synthetic"] = md(["true steps", "fitted step law", "Brier score ± s.e.", "boundary F1", "segment-count error", "true segments",
                                               "mean learned r"], out)
    if k:
        L = sorted(set(q["lam"] for q in k))
        pairs = (("poisson", "geometric"), ("geometric", "poisson"), ("negbin", "poisson"), ("negbin", "geometric"), ("poisson", "negbin"), ("geometric", "negbin"))
        nm = {"poisson": "Poisson", "geometric": "geometric", "negbin": "NB(4)"}
        T["syn_e05_information"] = md(["Steps needed for 3 nats: true law against the closest"] + [f"λ = {v:g}" for v in L],
                                      [[f"{nm[a]} against {nm[b]}"] + [f"{sel(k, truth=a, model=b, lam=v)[0]['steps_for_3_nats']:.0f}" for v in L] for a, b in pairs])
    return T


# ------------------------------------------------------------------------ E6, E7, E8
METHOD = (("bicubic", "bicubic"), ("lanczos3", "Lanczos-3"), ("start", "Daub-8 start"), ("hdpcpp_ll", "HDP-CPP LL (T91)"), ("ideal", "DCT"))


def detail_gain(rows) -> tuple[float, float]:
    """PSNR gain of the full method over the LL path on the same images (ratio of mean errors) and its jackknife error."""
    a, b = col(rows, "mse_ll"), col(rows, "mse_full")
    n, A, B = a.size, a.sum(), b.sum()
    j = 10 * np.log10((A - a) / (B - b))
    return float(10 * np.log10(A / B)), float(np.sqrt((n - 1) / n * np.sum((j - j.mean()) ** 2)))


def filter_tables() -> dict[str, str]:
    T = {}
    r, f = read("e06_exact_risk.csv"), read("e06_optimal_filters.csv")
    if r:
        z = np.abs(col(r, "z"))
        rel = np.abs(col(r, "measured") / col(r, "exact_risk") - 1)
        T["syn_e06_check"] = (f"{len(r)} comparisons (11 fields × 2 scales × 2 degradations × 5 up-scalers, 200 images each): median deviation "
                              f"{100 * np.median(rel):.1f} %, largest {z.max():.2f} standard errors.")
        for s, deg in CASES:
            out = []
            for k in ("lines", "grid", "leaves", "boolean", "power", "cluster", "shot"):
                q = {v["method"]: v for v in sel(r, field=k, scale=s, degradation=deg)}
                db = lambda v: 10 * np.log10(255.0 ** 2 / v)
                b = max(q[m]["psnr_exact"] for m, _l in METHOD)
                out.append([FAMILY[k]] + [f"**{q[m]['psnr_exact']:.2f}**" if q[m]["psnr_exact"] == b else f"{q[m]['psnr_exact']:.2f}" for m, _l in METHOD]
                           + [f"{db(q['ideal']['best_filter_risk']):.2f}", f"{db(q['ideal']['lmmse_risk']):.2f}"])
            T[f"syn_e06_x{s:g}_{deg}"] = md([f"Exact PSNR (dB), ×{s:g} {deg}"] + [lab for _m, lab in METHOD] + ["best 16-tap filter" if s == 2 else "best 23-tap filter",
                                                                                                           "best linear estimator"], out)
    if f:
        kinds = (("start", "Daub-8 start"), ("learned", "HDP-CPP, learned from T91 (real)"), ("lines", "covariance of a line mosaic"), ("boolean", "of Boolean discs"),
                 ("leaves", "of dead leaves"), ("grid", "of a grid mosaic"), ("power 1/w^2", "spectrum 1/\\|ω\\|²"), ("power 1/w^3", "spectrum 1/\\|ω\\|³"),
                 ("power 1/w^4", "spectrum 1/\\|ω\\|⁴"))
        val = lambda k, s, d: sel(f, scale=s, degradation=d, filter=k)[0]["loss_db_t91"]
        T["syn_e06_filters"] = md(["Filter: loss on the 28 T91 images against least squares (dB)"] + [f"×{s:g} {d}" for s, d in CASES],
                                  [[lab] + [f"{val(k, s, d):.4f}" for s, d in CASES] for k, lab in kinds])
    q = read("e06_t91_spectrum_real.csv")
    if q:
        T["syn_e06_spectrum"] = (f"Power spectrum of the {q[0]['images']:.0f} T91 training images (real data): slope {minus(format(q[0]['slope_below_quarter'], '.2f'))} below the "
                                 f"frequency π/4 and {minus(format(q[0]['slope_above_quarter'], '.2f'))} above it.")
    L, H, G = read("e07_learning_curves.csv"), read("e07_learning_rates.csv"), read("e07_gallery_rate_real.csv")
    if L and H:
        out = []
        pc = lambda v: num(v, 2) if v < 100 else f"{v:.0f}"
        for h in H:
            f = lambda J, e: 100 * col(sel(L, field=h["field"], noise_variance=h["noise_variance"], J=J, estimator=e), "excess") / h["best_risk"]
            row = [FAMILY[h["field"]], f"{np.sqrt(h['noise_variance']):g}", f"{h['rate_field'] / h['rate_gaussian']:.1f}"]
            row += [f"{pc(100 * h['rate_field'] / J / h['best_risk'])} / {pc(f(J, 'least squares').mean())}" for J in (4.0, 64.0)]
            for e in ("HDP-CPP, own", "HDP-CPP, common"):
                v = f(64.0, e)
                row.append(f"{pc(np.median(v))} ({int(np.sum(v > 100))})")
            out.append(row)
        T["syn_e07"] = md(["Excess error, % of the best (48 × 48 pixels)", "noise σ", "rate / Gaussian rate", "J = 4: Theorem 15 / least squares", "J = 64: Theorem 15 / least squares",
                           "J = 64: HDP-CPP, own variances, median (useless filters of 100)", "HDP-CPP, common variance, median (useless of 100)"], out)
    w = read("e07_pair_weights_real.csv")
    if w:
        out = []
        for sc, d in CASES:
            q = {v["estimator"]: v for v in sel(w, scale=sc, degradation=d, J=28.0)}
            for k, lab in (("loss_pooled_db", "pooled error"), ("loss_mean_psnr_db", "mean PSNR")):
                out.append([f"×{sc:g} {d}" if k == "loss_pooled_db" else "", lab]
                           + [f"{abs(q[e][k]):.4f}" for e in ("least squares", "mean-PSNR filter", "HDP-CPP, own", "HDP-CPP, common")])
        T["syn_e07_weights"] = md(["T91 (real data), 28 pairs", "Loss (dB) in the", "least squares", "filter with the highest mean PSNR", "HDP-CPP, own variances", "HDP-CPP, common variance"], out)
    if G:
        J = sorted(set(q["J"] for q in G))
        T["syn_e07_real"] = md(["T91 (real data): loss in the pooled error, dB, measured / Theorem 15", "Filter"] + [f"J = {j:g}" for j in J] + ["Daub-8 start"],
                               [[f"×{s:g} {d}" if e == "least squares" else "", {"least squares": "least squares", "mean-PSNR filter": "highest mean PSNR"}[e]]
                                + ["{:.4f} / {:.4f}".format(*(sel(G, scale=s, degradation=d, J=j, estimator=e)[0][k] for k in ("loss_db_measured", "loss_db_theory"))) for j in J]
                                + [f"{sel(G, scale=s, degradation=d)[0]['loss_db_start']:.2f}" if e == "least squares" else ""] for s, d in CASES for e in ("least squares", "mean-PSNR filter")])
    e = read("e08_gaussian_twins.csv")
    if e:
        out = []
        for d in ("ideal", "bicubic"):
            for c in ("lines", "grid", "leaves", "boolean"):
                q0 = sel(e, covariance=c, field="edges", degradation=d)[0]
                row = [f"×2 {d}" if c == "lines" else "", FAMILY[c], minus(f"{10 * np.log10(q0['exact_ll'] / q0['lmmse']):+.2f}")]
                for fd in ("edges", "Gaussian twin"):
                    g, se = detail_gain(sel(e, covariance=c, field=fd, degradation=d))
                    row += [minus(f"{g:+.2f}") + f" ± {se:.2f}", "**" + minus(f"{10 * np.log10(q0['exact_ll'] / q0['lmmse']) - g:+.2f}") + "**"]
                out.append(row)
        T["syn_e08"] = md(["", "Covariance of", "LL path against the best linear estimator (dB, exact)", "*Edges:* gain of the details", "HDP-CPP against the best linear estimator",
                           "*Gaussian twin:* gain of the details", "HDP-CPP against the best linear estimator"], out)
    return T


# ------------------------------------------------------------------------ E9, E10
def method_tables() -> dict[str, str]:
    T = {}
    e, b = read("e09_noise_estimation.csv"), read("e09_blind_upscaling.csv")
    laws = (("poisson", "Poisson"), ("poisson-read", "Poisson, read noise 4"), ("scaled4", "4 × Poisson"), ("emccd-read", "Exp(1) marks, read noise 3"),
            ("afterpulse", "Borel(0.3) marks"))
    if e:
        out = []
        for k, lab in laws:
            q = sel(e, law=k, field="ramp")
            row = [lab, f"{q[0]['a']:.2f}, {np.sqrt(q[0]['sigma2']):.0f}", f"{col(q, 'a_hat').std(ddof=1):.3f} / {q[0]['crb_a']:.3f}"]
            for fd in ("ramp", "lines", "leaves", "power"):
                q = sel(e, law=k, field=fd)
                row.append(minus(f"{col(q, 'a_hat').mean():.2f} ({100 * (col(q, 'variance_ratio').mean() - 1):+.0f} %)"))
            out.append(row)
        T["syn_e09"] = md(["Noise", "true a, σ_r", "ramp: s.d. of â / Cramér–Rao", "ramp: mean â (error of the variance)", "line mosaic", "dead leaves", "power law"], out)
    if b:
        idx = {(r["dataset"], r["image"], r["law"], r["method"]): r["psnr"] for r in b}
        out = []
        for name, dss in (("synthetic test set", ("synthetic",)), ("Set5 + Set14 (real)", ("Set5", "Set14"))):
            ims = sorted(set((r["dataset"], r["image"]) for r in b if r["dataset"] in dss))
            for k, lab in (("poisson", "Poisson"), ("poisson-read", "Poisson, read noise 4"), ("emccd-read", "Exp(1) marks, read noise 3"), ("clean", "none")):
                m = {q: np.mean([idx[(*i, k, q)] for i in ims]) if (*ims[0], k, q) in idx else None for q in ("bicubic", "no denoising", "known noise", "estimated noise")}
                out.append([name if k == "poisson" else "", lab] + ["" if v is None else f"{v:.2f}" for v in m.values()]
                           + ["" if m["known noise"] is None else minus(f"{m['estimated noise'] - m['known noise']:+.2f}")])
        T["syn_e09_blind"] = md(["Images, ×2", "Noise on the LR image", "bicubic", "HDP-CPP, no denoising", "noise known", "noise estimated", "estimated − known"], out)
    s, t = read("e10_benchmark.csv"), read("e10_transfer_to_real_images.csv")
    for d, key in (("bicubic", "syn_e10"), ("ideal", "syn_e10_ideal")) if s else ():
        out = []
        for k in ("lines", "grid", "leaves", "boolean", "shot", "cluster", "gauss-lines", "gauss-leaves", "power"):
            row = [FAMILY[k]]
            for sc in (2.0, 3.0):
                q = {m: col(sel(s, split="test", family=k, scale=sc, degradation=d, method=m), "psnr").mean() for m in ("bicubic", "ideal", "hdpcpp_ll", "hdpcpp", "hdpcpp_corrected_gains")}
                row += [f"{q['bicubic']:.2f}", f"{q['ideal']:.2f}", f"{q['hdpcpp_ll']:.2f}", f"**{q['hdpcpp']:.2f}**", f"{q['hdpcpp_corrected_gains']:.2f}"]
            out.append(row)
        T[key] = md([f"Family, {d} degradation", "×2: bicubic", "DCT", "LL path", "**HDP-CPP**", "corrected gains", "×3: bicubic", "DCT", "LL path", "**HDP-CPP**", "corrected gains"], out)
    if t:
        idx = {}
        for r in t:
            idx.setdefault((r["dataset"], r["scale"], r["degradation"], r["train"], r["method"]), []).append(r["psnr"])
        out = []
        for sc, d in CASES:
            for ds in ("Set5", "Set14", "B100"):
                g = lambda tr, m: np.mean(idx[(ds, sc, d, tr, m)])
                out.append([f"×{sc:g} {d}" if ds == "Set5" else "", ds, f"{g('none', 'bicubic'):.2f}", f"{g('T91, exact updates', 'LL path'):.2f}", f"{g('synthetic', 'LL path'):.2f}",
                            f"{g('T91, bundled', 'full'):.2f}", f"{g('T91, exact updates', 'full'):.2f}", f"**{g('synthetic', 'full'):.2f}**",
                            minus(f"{g('synthetic', 'full') - g('T91, exact updates', 'full'):+.2f}")])
        T["syn_e10_transfer"] = md(["Real test images", "", "bicubic", "*LL path:* trained on T91", "on synthetic images", "*full method:* bundled (T91)", "T91, exact updates",
                                    "**synthetic images**", "synthetic − T91"], out)
    return T


# ------------------------------------------------------------------------ E11
def pooled(rows, key: str) -> float:
    """Mean of a gain over bands and images, weighted by the predicted energy (the quotient of the sums)."""
    w = col(rows, "energy")
    return float(np.sum(w * col(rows, key)) / w.sum())


def scale_tables() -> dict[str, str]:
    T = {}
    s, r = read("e11_self_validation.csv"), read("e11_self_validation_real.csv")
    if s:
        out = []
        f = lambda fd, b, k: minus(f"{pooled(sel(s, field=fd, blur=b), k):.2f}").replace("−0.00", "0.00")
        for fd in ("lines", "leaves", "gauss-lines"):
            for b in (0.0, 0.5, 1.0, 1.5, 2.0):
                q = [v for v in sel(s, field=fd, blur=b) if v["band"] == "HL"]
                out.append([FAMILY[fd] if b == 0 else "", f"{b:g}", f(fd, b, "rho_21"), f(fd, b / 2, "rho_10") if b in (0.0, 1.0, 2.0) else "",
                            f(fd, b, "rho_10")] + [minus(f"{col(q, k).mean():+.2f}") for k in ("gain_nosv", "gain_sv", "gain_three", "gain_best")])
        T["syn_e11"] = md(["Field", "Blur (HR pixels)", "gain read off the LR image", "predicted by Theorem 19: best gain at half the blur", "best gain",
                           "PSNR change of the details: gain 1", "self-validation", "three scales", "best gains"], out)
    if r:
        out, stat = [], []
        for sc, d in CASES:
            for ds in ("Set5", "Set14", "B100", "U100"):
                q = sel(r, dataset=ds, degradation=d, scale=sc)
                im = [v for v in q if v["band"] == q[0]["band"]]
                v = {k: col(im, k) for k in ("gain_sv", "gain_three", "gain_calibrated", "gain_best")}
                top = max(("gain_sv", "gain_three", "gain_calibrated"), key=lambda k: v[k].mean())
                out.append([f"×{sc:g} {d}" if ds == "Set5" else "", ds, f"{col(im, 'psnr_ll').mean():.2f}"]
                           + [("**{}**" if k == top else "{}").format(minus(f"{v[k].mean():+.3f}")) for k in v]
                           + [" / ".join(str(int(np.sum(v[k] < -0.005))) for k in ("gain_sv", "gain_three", "gain_calibrated")) + f" of {len(im)}"])
            q = sel(r, degradation=d, scale=sc)
            rho, best = np.clip(col(q, "rho_21"), 0, 1), col(q, "rho_10")
            stat.append([f"×{sc:g} {d}", f"{pooled(q, 'rho_21'):.2f}", f"{pooled(q, 'rho_10'):.2f}", f"{np.corrcoef(col(q, 'rho_21'), best)[0, 1]:.2f}",
                         f"{100 * np.mean((rho > 0) & (rho >= 2 * best)):.0f} %"])
        T["syn_e11_real"] = md(["Real images", "", "LL path (dB)", "details: self-validation (the method)", "three scales", "calibrated", "best gains", "images that lose more than 0.005 dB"], out)
        T["syn_e11_real_gains"] = md(["Four real image banks", "gain read off the LR image", "best gain", "correlation over images and bands", "bands with a gain above 2ρ*"], stat)
    return T


# ------------------------------------------------------------------------ overview for the front page
DOC = "docs/12_synthetic_data.md"
SECTION = {"E0": "122-the-families-and-their-covariances", "E1": "124-e1--laws-of-the-compound-poisson-process",
           "E2": "125-e2--the-transform-matched-to-the-marks", "E3": "126-e3--the-sampler-against-exact-answers",
           "E4": "127-e4--the-price-of-a-boundary-and-the-worth-of-the-prior", "E5": "128-e5--what-the-steps-can-tell",
           "E6": "129-e6--exact-risk-and-the-best-filter", "E7": "1210-e7--learning-curves", "E8": "1211-e8--edges-against-gaussian-twins",
           "E9": "1212-e9--the-noise-of-one-image", "E10": "1213-e10--benchmark-and-transfer", "E11": "1214-e11--self-validation-across-scales"}


def summary_table() -> dict[str, str]:
    from scipy import stats
    need = ("e00_covariance", "e01_tails", "e02_stabilised_variance", "e02_low_count_denoising", "e03_restart_test", "e03_exact_posterior", "e04_detection",
            "e04_prior_against_gaussian_twin", "e05_step_laws", "e05_step_information", "e06_exact_risk", "e06_optimal_filters", "e07_learning_rates",
            "e07_gallery_rate_real", "e08_gaussian_twins", "e09_blind_upscaling", "e10_transfer_to_real_images", "e11_self_validation", "e11_self_validation_real")
    d = {k: read(k + ".csv") for k in need}
    if not all(d.values()):
        return {}
    rows = []
    q = d["e00_covariance"]
    rows.append(("E0", "Do the random fields have the covariances derived for them?",
                 f"Yes: {len(q)} comparisons, largest deviation {np.abs(col(q, 'z')).max():.1f} standard errors."))
    q = d["e01_tails"]
    rows.append(("E1", "Do the limit theorems hold at the sizes of image noise?",
                 f"Yes. Tail probabilities down to {num(col(q, 'exact').min(), 2)} are estimated to {100 * np.max(col(q, 'importance_se') / col(q, 'exact')):.1f} % from 40,000 draws of a tilted process."))
    v, den = d["e02_stabilised_variance"], d["e02_low_count_denoising"]
    g = {o: sel(v, law="emccd", offset=o, x=5.0)[0]["variance"] for o in ("gat", "matched")}
    idx = {(r["image"], r["law"], r["peak"], r["method"]): r["psnr"] for r in den}
    keys = sorted(set((r["law"], r["peak"]) for r in den))
    ims = sorted(set(r["image"] for r in den))
    dif = [np.mean([idx[(i, *k, "matched offset, exact inverse")] - idx[(i, *k, "3a/8, exact inverse")] for i in ims]) for k in keys]
    rows.append(("E2", "Does the offset matched to the marks help the noise removal?",
                 minus(f"It repairs the variance ({g['gat']:.2f} → {g['matched']:.2f} for EMCCD noise at 5 grey levels) and hardly changes the PSNR ({min(dif):+.2f} to {max(dif):+.2f} dB).")))
    r, e = d["e03_restart_test"], d["e03_exact_posterior"]
    pv = {}
    for u in ("exact", "release 1.0"):
        for dur in STEP:
            for s_ in ("alpha", "gamma", "lambda(1)", "mu(1)", "sigma2(1)"):
                h = np.sum([[float(t) for t in k["counts"].split()] for k in sel(r, duration=dur, update=u, statistic=s_)], axis=0)
                pv.setdefault(u, []).append(stats.chisquare(h).pvalue)
    al = col(sel(e, sampler="release 1.0, C kernel"), "error_alpha").mean()
    rows.append(("E3", "Does the Gibbs sampler draw from the posterior?",
                 f"The new sweep does (smallest of {len(pv['exact'])} p-values {min(pv['exact']):.2f}). That of release 1.0 did not: E[α] {al:.2f} too large. The learned filters are the same."))
    t = d["e04_prior_against_gaussian_twin"]
    f = [col(sel(t, noise_sd=x), "mse_linear_theory").mean() / col(sel(t, noise_sd=x), "mse_cpp").mean() for x in (0.1, 0.8)]
    rows.append(("E4", "What is the compound Poisson prior worth against a Gaussian one?",
                 f"An error {f[0]:.1f} times smaller at low noise; nothing ({f[1]:.1f}) when the noise hides the segments."))
    k = d["e05_step_information"]
    n4 = sel(k, truth="poisson", model="geometric", lam=4.0)[0]["steps_for_3_nats"]
    rows.append(("E5", "Can the data tell Poisson from geometric steps?",
                 f"Not from clusters visited once. It takes {n4:.0f} segments of one cluster at λ = 4; the filters have one."))
    r, f = d["e06_exact_risk"], d["e06_optimal_filters"]
    rel = np.abs(col(r, "measured") / col(r, "exact_risk") - 1)
    gap = [10 * np.log10(v_["exact_risk"] / v_["best_filter_risk"]) for v_ in r if v_["method"] == "hdpcpp_ll" and v_["field"] in ("lines", "grid", "leaves", "boolean")]
    ln = [v_["loss_db_t91"] for v_ in f if v_["filter"] == "lines"]
    rows.append(("E6", "Is the learned filter the best one, and can it be computed?",
                 f"The exact risk matches {len(r)} measurements to {100 * np.median(rel):.1f} % (median). The filter learned from photographs is within {max(gap):.3f} dB of the best one for images with edges; the one "
                 f"computed for a line mosaic, from no image, loses at most {max(ln):.3f} dB on T91."))
    h, g = d["e07_learning_rates"], sel(d["e07_gallery_rate_real"], J=28.0, estimator="least squares")
    ra = [v_["rate_field"] / v_["rate_gaussian"] for v_ in h if v_["field"] == "lines"]
    rows.append(("E7", "How many images does the filter need?",
                 f"The loss with the 28 images of T91 is {min(col(g, 'loss_db_measured')):.4f} to {max(col(g, 'loss_db_measured')):.4f} dB, as the formula says. Line mosaics need {min(ra):.0f} to {max(ra):.0f} times the images of a "
                 "Gaussian field with the same covariance."))
    t = d["e08_gaussian_twins"]
    ed, tw = ([detail_gain(sel(t, covariance=c, field=fd, degradation=dg))[0] for dg in ("ideal", "bicubic") for c in ("lines", "grid", "leaves", "boolean")]
              for fd in ("edges", "Gaussian twin"))
    rows.append(("E8", "Where does the gain of the detail path come from?",
                 minus(f"From edges alone: {min(ed):+.2f} to {max(ed):+.2f} dB on mosaics, none on Gaussian fields with the same covariance ({min(tw):+.3f} to {max(tw):+.3f} dB).")))
    b = d["e09_blind_upscaling"]
    idx = {(r_["dataset"], r_["image"], r_["law"], r_["method"]): r_["psnr"] for r_ in b}
    im = {ds: sorted(set((r_["dataset"], r_["image"]) for r_ in b if (r_["dataset"] == "synthetic") == (ds == "s"))) for ds in "sr"}
    m = {ds: np.mean([idx[(*i, k_, "estimated noise")] - idx[(*i, k_, "known noise")] for i in im[ds] for k_ in ("poisson", "poisson-read", "emccd-read")]) for ds in "sr"}
    rows.append(("E9", "Can the noise be read off the noisy image?",
                 minus(f"Yes: estimated instead of known noise changes the PSNR by {m['s']:+.2f} dB on synthetic and {m['r']:+.2f} dB on real images. Only fine random textures are taken for noise.")))
    t = d["e10_transfer_to_real_images"]
    idx = {}
    for r_ in t:
        idx.setdefault((r_["dataset"], r_["scale"], r_["degradation"], r_["train"], r_["method"]), []).append(r_["psnr"])
    df = lambda meth: [np.mean(idx[(ds, sc, dg, "synthetic", meth)]) - np.mean(idx[(ds, sc, dg, "T91, exact updates", meth)]) for ds in ("Set5", "Set14", "B100") for sc, dg in CASES]
    rows.append(("E10", "Can the method be trained on synthetic images only?",
                 minus(f"Yes: on Set5, Set14 and B100 the filter path differs by {min(df('LL path')):+.2f} to {max(df('LL path')):+.2f} dB and the full method by {min(df('full')):+.2f} to {max(df('full')):+.2f} dB from training on T91.")))
    s_, r = d["e11_self_validation"], d["e11_self_validation_real"]
    f = lambda b_, key: pooled(sel(s_, field="lines", blur=b_), key)
    gn = lambda dg, k: np.mean([col(sel(r, dataset=ds, degradation=dg, scale=2.0, band="HL"), k).mean() - col(sel(r, dataset=ds, degradation=dg, scale=2.0, band="HL"), "gain_sv").mean() for ds in ("Set5", "Set14", "B100", "U100")])
    rows.append(("E11", "When does self-validation find the right gain?",
                 f"When the image has no preferred scale ({f(0.0, 'rho_21'):.2f} against {f(0.0, 'rho_10'):.2f}). A blur of w pixels is judged as w/2. Two corrections follow; on the four real image banks at ×2 they add "
                 f"{gn('ideal', 'gain_three'):.3f} dB (a third scale, ideal degradation) and {gn('bicubic', 'gain_calibrated'):.3f} dB (one learned factor, bicubic)."))
    return {"syn_summary": md(["", "Question", "Answer"], [[f"[{a}]({DOC}#{SECTION[a]})", b_, c] for a, b_, c in rows])}


def synthetic_tables() -> dict[str, str]:
    T = data_tables()
    for fn in (law_tables, sampler_tables, filter_tables, method_tables, scale_tables, summary_table):
        T.update(fn())
    return T


if __name__ == "__main__":
    for k_, v_ in synthetic_tables().items():
        print(f"== {k_}\n{v_}\n")
