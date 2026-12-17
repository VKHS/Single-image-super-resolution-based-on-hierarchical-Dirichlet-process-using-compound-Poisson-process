"""Markdown tables from results/*.csv and paper_results/*.csv, written between markers.

    python python/scripts/make_tables.py

Every table is placed between ``<!-- BEGIN:name -->`` and ``<!-- END:name -->`` in README.md and in
the documents of docs/; the numbers are never typed by hand.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
PAPER = ROOT / "paper_results"
TARGETS = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))

LABEL = {"bicubic": "bicubic", "lanczos3": "Lanczos-3", "ideal": "ideal (DCT)", "start": "Daub-8 start",
         "hdpcpp_ll": "HDP-CPP, LL path", "hdpcpp": "**HDP-CPP**"}
METHODS = ["bicubic", "lanczos3", "ideal", "start", "hdpcpp_ll", "hdpcpp"]
SETS = ["Set5", "Set14", "B100", "U100"]


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def md(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def tables() -> dict[str, str]:
    T = {}
    summ = read(RES / "main_summary.csv")
    if summ:
        idx = {(r["dataset"], int(r["scale"]), r["degradation"], r["method"]): r for r in summ}
        for s in (2, 3):
            for deg in ("ideal", "bicubic"):
                rows = []
                for ds in SETS:
                    best = max(idx[(ds, s, deg, m)]["psnr"] for m in METHODS if (ds, s, deg, m) in idx)
                    row = [ds]
                    for m in METHODS:
                        r = idx.get((ds, s, deg, m))
                        if r is None:
                            row.append("")
                            continue
                        p = f"{r['psnr']:.2f}"
                        p = f"**{p}**" if abs(r["psnr"] - best) < 5e-3 else p
                        row.append(f"{p} / {r['ssim']:.4f}")
                    rows.append(row)
                T[f"main_x{s}_{deg}"] = md(["Image bank"] + [LABEL[m] for m in METHODS], rows)
        rows = []
        for s in (2, 3):
            for ds in SETS:
                row = [f"×{s}", ds]
                for deg in ("ideal", "bicubic"):
                    b = idx.get((ds, s, deg, "bicubic"))
                    i = idx.get((ds, s, deg, "ideal"))
                    l_ = idx.get((ds, s, deg, "hdpcpp_ll"))
                    f = idx.get((ds, s, deg, "hdpcpp"))
                    row += [f"{b['psnr']:.2f}", f"{i['psnr']:.2f}", f"{l_['psnr']:.2f}", f"{f['psnr']:.2f} / {f['ssim']:.3f}",
                            f"{f['psnr'] - b['psnr']:+.2f}"]
                rows.append(row)
        T["main_compact"] = md(["Scale", "Image bank", "*ideal degr.:* bicubic", "ideal (DCT)", "HDP-CPP LL",
                                "**HDP-CPP**", "gain", "*bicubic degr.:* bicubic", "ideal (DCT)", "HDP-CPP LL",
                                "**HDP-CPP**", "gain"], rows)
        rows = []
        for s in (2, 3):
            for ds in SETS:
                row = [f"×{s}", ds]
                for m in ("bicubic", "ideal", "hdpcpp_ll", "hdpcpp"):
                    vals = [idx[(ds, s, d, m)]["seconds"] for d in ("ideal", "bicubic") if (ds, s, d, m) in idx]
                    row.append(f"{np.mean(vals):.3f}")
                rows.append(row)
        T["runtime"] = md(["Scale", "Image bank", "bicubic", "ideal (DCT)", "HDP-CPP LL path", "HDP-CPP"], rows)
        # published against measured
        pub = {}
        for s, name in ((2, "table1_x2.csv"), (3, "table2_x3.csv")):
            for r in read(PAPER / name):
                pub[(r["image_bank"], s, r["method"])] = r
        rows = []
        for s in (2, 3):
            for ds in SETS:
                p = pub.get((ds, s, "Proposed (HDP-CPP)"))
                q = pub.get((ds, s, "[3] HDP-HMM"))
                row = [f"×{s}", ds, f"{p['psnr_db']:.2f} / {p['ssim']:.3f}",
                       f"{q['psnr_db']:.2f} / {q['ssim']:.3f}"]
                for deg in ("bicubic", "ideal"):
                    f = idx[(ds, s, deg, "hdpcpp")]
                    b = idx[(ds, s, deg, "bicubic")]
                    row.append(f"{f['psnr']:.2f} / {f['ssim']:.3f}")
                    row.append(f"{b['psnr']:.2f}")
                row.append(f"{p['seconds']:.2f}")
                row.append(f"{np.mean([idx[(ds, s, d, 'hdpcpp')]['seconds'] for d in ('ideal', 'bicubic')]):.2f}")
                rows.append(row)
        T["published_vs_measured"] = md(["Scale", "Image bank", "article: proposed", "article: HDP-HMM [3]",
                                         "measured HDP-CPP, bicubic degr.", "measured bicubic, bicubic degr.",
                                         "measured HDP-CPP, ideal degr.", "measured bicubic, ideal degr.",
                                         "article: s / image", "measured: s / image"], rows)
    for s, name in ((2, "table1_x2.csv"), (3, "table2_x3.csv")):
        rs = read(PAPER / name)
        if rs:
            meths = []
            for r in rs:
                if r["method"] not in meths:
                    meths.append(r["method"])
            rows = []
            for ds in SETS:
                rows.append([ds] + [f"{[q for q in rs if q['image_bank'] == ds and q['method'] == m][0]['psnr_db']:.2f} / "
                                    f"{[q for q in rs if q['image_bank'] == ds and q['method'] == m][0]['ssim']:.3f}"
                                    for m in meths])
            T[f"paper_x{s}"] = md(["Image bank"] + meths, rows)
    abl = read(RES / "ablation.csv")
    if abl:
        names = []
        for r in abl:
            if r["method"] not in names:
                names.append(r["method"])
        ref = "A2 Daub-8 start (symmetrised)"
        idx = {(r["degradation"], r["method"]): r for r in abl}
        rows = []
        for n in names:
            row = [n]
            for deg in ("ideal", "bicubic"):
                r = idx[(deg, n)]
                row += [f"{r['psnr']:.3f}", f"{r['psnr'] - idx[(deg, ref)]['psnr']:+.3f}", f"{r['ssim']:.4f}"]
            rows.append(row)
        T["ablation"] = md(["Variant (Set14 + B100, ×2)", "PSNR ideal", "Δ vs A2", "SSIM", "PSNR bicubic", "Δ vs A2",
                            "SSIM"], rows)
    gal = read(RES / "gallery_size.csv")
    if gal:
        Js = sorted(set(int(r["J"]) for r in gal))
        rows = []
        for deg in ("ideal", "bicubic"):
            for meth in ("LL path", "full"):
                row = [deg, meth]
                for J in Js:
                    r = [q for q in gal if q["degradation"] == deg and q["method"] == meth and int(q["J"]) == J]
                    row.append(f"{r[0]['psnr']:.3f}" if r else "")
                rows.append(row)
        T["gallery_size"] = md(["Degradation", "Output"] + [f"J = {J}" for J in Js], rows)
    bud = read(RES / "gibbs_budget.csv")
    if bud:
        rows = []
        for deg in ("ideal", "bicubic"):
            for S in sorted(set(int(r["sweeps_per_pair"]) for r in bud)):
                r = [q for q in bud if q["degradation"] == deg and int(q["sweeps_per_pair"]) == S]
                A = np.array([[float(t) for t in q["amplitude"].split()] for q in r])
                rows.append([deg, S, f"{np.mean([q['psnr'] for q in r]):.4f}",
                             f"{np.max([q['psnr'] for q in r]) - np.min([q['psnr'] for q in r]):.4f}",
                             f"{np.max(A.std(axis=0)):.4f}", f"{np.mean([q['n_segments'] for q in r]):.1f}",
                             f"{np.mean([q['seconds'] for q in r]):.0f}"])
        T["gibbs_budget"] = md(["Degradation", "Sweeps per pair", "PSNR (mean of 3 seeds)", "range over seeds",
                                "largest s.d. of a coefficient", "segments", "seconds"], rows)
    pri = read(RES / "prior_vs_bank_size.csv")
    if pri:
        priors = []
        for r in pri:
            if r["prior"] not in priors:
                priors.append(r["prior"])
        Js = sorted(set(int(r["J"]) for r in pri))
        rows = []
        for deg in ("ideal", "bicubic"):
            for pr in priors:
                row = [deg, pr]
                for J in Js:
                    v = [q["psnr"] for q in pri if q["degradation"] == deg and q["prior"] == pr and int(q["J"]) == J]
                    row.append(f"{np.mean(v):.3f}" if v else "")
                rows.append(row)
        T["prior_vs_bank_size"] = md(["Degradation", "Prior of the filter"] + [f"J = {J}" for J in Js], rows)
    noi = read(RES / "noise.csv")
    if noi:
        settings, meths = [], []
        for r in noi:
            if r["setting"] not in settings:
                settings.append(r["setting"])
            if r["method"] not in meths:
                meths.append(r["method"])
        idx = {(r["setting"], r["method"]): r for r in noi}
        rows = []
        for st in settings:
            rows.append([st, f"{idx[(st, meths[0])]['lr_psnr']:.2f}"] +
                        [f"{idx[(st, m)]['psnr']:.2f} / {idx[(st, m)]['ssim']:.3f}" for m in meths])
        T["noise"] = md(["Noise (LR image)", "LR PSNR"] + meths, rows)
    post = read(RES / "post_filter.csv")
    if post:
        sig = sorted(set(r["sigma"] for r in post))
        rows = []
        for st in ("clean", "poisson a=1"):
            rows.append([st] + [f"{[q for q in post if q['setting'] == st and q['sigma'] == g][0]['psnr']:.3f}" for g in sig])
        T["post_filter"] = md(["Input"] + [f"σ = {g:g}" for g in sig], rows)
    ti = read(RES / "test_images.csv")
    if ti:
        for s, deg in ((2, "ideal"), (2, "bicubic"), (3, "ideal"), (3, "bicubic")):
            rows = []
            names = []
            for r in ti:
                if r["image"] not in names:
                    names.append(r["image"])
            for n in names:
                r = {q["method"]: q for q in ti if q["image"] == n and int(q["scale"]) == s and q["degradation"] == deg}
                if not r:
                    continue
                rows.append([f"`{n}`"] + [f"{r[m]['psnr']:.2f}" for m in METHODS] +
                            [f"{r['hdpcpp']['psnr'] - r['hdpcpp_ll']['psnr']:+.2f}",
                             f"{r['hdpcpp']['psnr'] - r['bicubic']['psnr']:+.2f}", f"{float(r['hdpcpp']['rho']):.2f}"])
            T[f"test_images_x{s}_{deg}"] = md(["Image"] + [LABEL[m] for m in METHODS] +
                                              ["details", "vs bicubic", "mean ρ"], rows)
    sv = read(RES / "self_validation.csv")
    if sv:
        imgs = {}
        for q in sv:
            imgs.setdefault((q["dataset"], q["image"]), q)
        g1 = np.array([q["gain_sv"] for q in imgs.values()])
        g0 = np.array([q["gain_nosv"] for q in imgs.values()])
        r21 = np.array([q["rho_21"] for q in sv])
        r10 = np.array([q["rho_10"] for q in sv])
        rows = [["mean gain of the detail path (dB)", f"{g0.mean():+.3f}", f"{g1.mean():+.3f}"],
                ["images with a loss", f"{int(np.sum(g0 < -0.005))} / {g0.size}", f"{int(np.sum(g1 < -0.005))} / {g1.size}"],
                ["worst image (dB)", f"{g0.min():+.3f}", f"{g1.min():+.3f}"],
                ["best image (dB)", f"{g0.max():+.3f}", f"{g1.max():+.3f}"]]
        T["self_validation"] = md(["Set14 + B100, ×2, ideal", "without self-validation", "with self-validation"], rows)
        T["self_validation_corr"] = (f"Correlation of ρ(2→1) with the best ρ(1→0) over {r21.size} image-band pairs: "
                                     f"{np.corrcoef(r21, r10)[0, 1]:.2f}.")
    T.update(poisson_tables())
    return T


# ------------------------------------------------------------------------ the Poisson family
POI = RES / "poisson"
SCEN = {"S1": ("homogeneous Poisson process", "`test_s01_homogeneous_poisson_process`", "p01 (a–c)"),
        "S2": ("inhomogeneous Poisson process", "`test_s02_inhomogeneous_poisson_process`", "p01 (d–f)"),
        "S3": ("spatial Poisson process, photon-limited images", "`test_s03_spatial_poisson_process_and_photon_imaging`",
               "p02 (a–f)"),
        "S4": ("superposition, thinning, marking", "`test_s04_superposition_thinning_marking`", "p02 (g–h)"),
        "S5": ("compound Poisson process, six mark families", "`test_s05_compound_poisson_mark_families`", "p03"),
        "S6": ("mixed Poisson laws, Cox processes", "`test_s06_mixed_poisson_and_cox_processes`", "p04 (a–d)"),
        "S7": ("shot noise (filtered Poisson process)", "`test_s07_shot_noise`", "p04 (e–h)"),
        "S8": ("Lévy view: gamma process, Dirichlet process", "`test_s08_levy_gamma_process_and_dirichlet_process`",
               "p05"),
        "S9": ("Hawkes self-exciting process", "`test_s09_hawkes_process`", "p06"),
        "S10": ("discrete renewal steps of the segmentation", "`test_s10_renewal_steps`", "p07"),
        "S11": ("image-formation noise models", "`test_s11_imaging_noise_models`", "p08")}
NOISE_METHODS = ["bicubic", "HDP-CPP, no denoising", "HDP-CPP + Poisson denoising (GAT, a = 1)",
                 "HDP-CPP + matched denoising"]
DUR = [("poisson", "Poisson steps (HDP-CPP)"), ("negbin4", "NB steps, r = 4"), ("negbin_learned", "NB steps, r learned"),
       ("geometric", "geometric steps (HDP-HMM)")]


def _num(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e4 or a < 1e-3:
        return f"{v:.3g}"
    return f"{v:.4g}"


def poisson_tables() -> dict[str, str]:
    T = {}
    summ = read(POI / "scenario_summary.csv")
    if summ:
        rows = []
        for r in summ:
            title, test, fig = SCEN[r["scenario"]]
            rows.append([f"**{r['scenario']}**", title, f"{int(r['held'])} / {int(r['checks'])}", test, fig])
        tot = sum(int(r["checks"]) for r in summ)
        held = sum(int(r["held"]) for r in summ)
        rows.append(["", "**all scenarios**", f"**{held} / {tot}**", "`python -m pytest python/tests/test_poisson_family.py`",
                     ""])
        T["poisson_scenarios"] = md(["", "Scenario", "closed-form checks that hold (full size)", "smoke test (¼ size)",
                                     "figure"], rows)
    chk = read(POI / "scenarios.csv")
    if chk:
        rows = [[r["scenario"], str(r["quantity"]).replace("|", "\\|"), _num(r["theory"]), _num(r["measured"]),
                 _num(r["error"]) + (" (rel.)" if r["kind"] == "rel" else ""), _num(r["tolerance"]),
                 "yes" if int(r["ok"]) else "**no**"] for r in chk]
        T["poisson_checks"] = md(["", "quantity", "theory", "measured", "error", "tolerance", "holds"], rows)
    ns = read(POI / "noise_family_summary.csv")
    if ns:
        idx = {(r["noise"], r["method"]): r for r in ns}
        keys = list(dict.fromkeys(r["noise"] for r in ns))
        rows = []
        for k in keys:
            any_ = next(r for r in ns if r["noise"] == k)
            best = max(idx[(k, m)]["psnr"] for m in NOISE_METHODS)
            row = [any_["label"], f"{any_['lr_psnr']:.2f}"]
            for m in NOISE_METHODS:
                q = idx[(k, m)]
                p = f"{q['psnr']:.2f}"
                row.append((f"**{p}**" if abs(q["psnr"] - best) < 5e-3 else p) + f" / {q['ssim']:.3f}")
            row.append(any_["vst"])
            rows.append(row)
        T["poisson_noise"] = md(["Noise on the LR image (Set5 + Set14, ×2)", "LR PSNR", "bicubic", "HDP-CPP, no denoising",
                                 "HDP-CPP + Poisson GAT (a = 1)", "HDP-CPP + matched transform", "matched transform"], rows)
        w = [r for r in ns if r["method"] == "HDP-CPP + matched variance, white-noise sub-band power"]
        if w:
            k = w[0]["noise"]
            T["poisson_noise_white"] = (
                f"Filtered shot noise with the matched variance but the white-noise sub-band power: "
                f"{w[0]['psnr']:.2f} dB / {w[0]['ssim']:.3f}, against {idx[(k, NOISE_METHODS[3])]['psnr']:.2f} dB with "
                f"the sub-band power of its covariance and {idx[(k, NOISE_METHODS[1])]['psnr']:.2f} dB without denoising.")
    syn = read(POI / "durations_synthetic.csv")
    if syn:
        truths = list(dict.fromkeys(r["truth"] for r in syn))
        tl = {"poisson": "1 + Poisson(λ)", "negbin": "1 + NB(r = 4)", "geometric": "geometric"}
        rows = []
        for t in truths:
            best = min(np.mean([r["brier"] for r in syn if r["truth"] == t and r["fit"] == k]) for k, _ in DUR)
            for k, lab in DUR:
                q = [r for r in syn if r["truth"] == t and r["fit"] == k]
                b = np.mean([r["brier"] for r in q])
                bs = f"{b:.4f}"
                rows.append([tl[t] if k == DUR[0][0] else "", lab, f"**{bs}**" if abs(b - best) < 5e-5 else bs,
                             f"{np.mean([r['f1'] for r in q]):.3f}", f"{np.mean([r['count_error'] for r in q]):+.2f}",
                             f"{np.mean([r['true_segments'] for r in q]):.1f}",
                             f"{np.mean([r['mean_r'] for r in q]):.1f}" if k == "negbin_learned" else ""])
        T["poisson_durations_synthetic"] = md(
            ["true steps", "fitted step law", "Brier score", "boundary F1", "segment-count error", "true segments",
             "mean learned r"], rows)
    fil = read(POI / "durations_filter.csv")
    if fil:
        rows = []
        for s_, deg in ((2, "ideal"), (2, "bicubic"), (3, "ideal")):
            for k, lab in DUR:
                q = [r for r in fil if int(r["scale"]) == s_ and r["degradation"] == deg and r["fit"] == k]
                if not q:
                    continue
                p = np.array([r["psnr"] for r in q])
                b = np.mean([[float(v) for v in str(r["boundary_prob"]).split()] for r in q], axis=0)
                rows.append([f"×{s_} {deg}" if k == DUR[0][0] else "", lab, f"{p.mean():.4f}",
                             f"{p.min():.4f}–{p.max():.4f}", f"{np.mean([r['segments'] for r in q]):.2f}",
                             " ".join(f"{v:.2f}" for v in b)])
        T["poisson_durations_filter"] = md(
            ["filter", "step law", "PSNR (dB), mean of 3 seeds", "range over seeds", "segments",
             "P(boundary) at free bins 1, 2, ..."], rows)
    return T


def inject(tabs: dict[str, str]) -> None:
    for path in TARGETS:
        text = path.read_text()
        new = text
        for name, table in tabs.items():
            pat = re.compile(rf"(<!-- BEGIN:{re.escape(name)} -->)\n?.*?\n?(<!-- END:{re.escape(name)} -->)", re.S)
            new = pat.sub(lambda m: m.group(1) + "\n" + table + "\n" + m.group(2), new)
        if new != text:
            path.write_text(new)
            print("updated", path.relative_to(ROOT))


def main() -> int:
    tabs = tables()
    print("tables:", ", ".join(sorted(tabs)))
    inject(tabs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
