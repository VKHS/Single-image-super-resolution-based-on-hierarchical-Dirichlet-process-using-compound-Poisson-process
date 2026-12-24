"""Experiments of the repository: results/*.csv.

    python python/scripts/run_experiments.py main        # Tables 1-2: x2 / x3, ideal / bicubic, Set5, Set14, B100, U100
    python python/scripts/run_experiments.py testimages  # the redistributable test images (per image)
    python python/scripts/run_experiments.py ablation    # variants of every block (x2)
    python python/scripts/run_experiments.py gallery     # size of the training image bank
    python python/scripts/run_experiments.py budget      # Gibbs sweeps per pair, several seeds
    python python/scripts/run_experiments.py noise       # compound-Poisson noise and the post-filter
    python python/scripts/run_experiments.py selfval     # self-validation across scales (rho 2->1 vs 1->0)
    python python/scripts/run_experiments.py prior       # prior of the filter (CPP / HMM / none) vs bank size
    python python/scripts/run_experiments.py all

Protocol: HR luma (BT.601, rounded) cropped to a multiple of s; LR = degradation
rounded to 8 bits; outputs rounded to 8 bits; PSNR and SSIM on the luma with an
s-pixel border excluded; times are wall-clock seconds of one up-scaling on one
CPU thread (training excluded).  Variant models are trained with the
concentration updates of release 1.0 (``release1()``), like the bundled models.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdpcpp import Model, ModelConfig, psnr, ssim  # noqa: E402
from dwt_hdpcpp.baselines import upscale as baseline_upscale  # noqa: E402
from dwt_hdpcpp.datasets import BENCHMARKS, TEST_SET, benchmark, example_image, gallery, lr_hr  # noqa: E402
from dwt_hdpcpp.degradation import compound_poisson_noise, quantize  # noqa: E402
from dwt_hdpcpp.dwt import detail_synthesis, wzp  # noqa: E402
from dwt_hdpcpp.filter_learning import FilterLearningConfig  # noqa: E402
from dwt_hdpcpp.interscale import oracle_details  # noqa: E402
from dwt_hdpcpp.synthetic.tags import row_tag  # noqa: E402

RES = ROOT / "results"
MODELS = ROOT / "models"
FIELDS = ["dataset", "image", "scale", "degradation", "method", "psnr", "ssim", "seconds", "rho"]


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    """Rows with their data tag (real, synthetic, real+synthetic-noise; data/TAGS.csv)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [dict(r, data_tag=row_tag(path, r)) for r in rows]
    fields = [f for f in (fields or list(rows[0].keys())) if f != "data_tag"] + ["data_tag"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def bundled(scale: int, deg: str) -> Model:
    return Model.load(MODELS / f"hdpcpp_{deg}_x{scale}.npz")


def score(Y, out, s):
    out = quantize(out)
    return psnr(Y, out, s), ssim(Y, out, s)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def evaluate_methods(images, scale: int, deg: str, methods: dict, dataset: str, rows: list, verbose=True):
    for name, Yfull in images:
        X, Y = lr_hr(Yfull, scale, deg)
        for mname, fn in methods.items():
            out, dt = timed(lambda: fn(X))
            rho = ""
            if isinstance(out, tuple):
                out, rho = out
            p, q = score(Y, out, scale)
            rows.append(dict(dataset=dataset, image=name, scale=scale, degradation=deg, method=mname,
                             psnr=p, ssim=q, seconds=dt, rho=rho))
        if verbose:
            last = {r["method"]: r["psnr"] for r in rows[-len(methods):]}
            print(f"  {dataset} {name} x{scale} {deg}: " + " ".join(f"{k} {v:.2f}" for k, v in last.items()),
                  flush=True)


def model_methods(model: Model, with_ll: bool = True) -> dict:
    out = {}
    if with_ll:
        out["hdpcpp_ll"] = lambda X: model.upscale(X, details=False)

    def full(X):
        y = model.upscale(X)
        return y, float(np.mean(model.last_rho)) if model.last_rho is not None else ""
    out["hdpcpp"] = full
    return out


def baseline_methods(scale: int) -> dict:
    return {m: (lambda X, m=m: baseline_upscale(X, scale, m)) for m in ("bicubic", "lanczos3", "ideal", "start")}


def summarise(rows: list[dict], keys=("dataset", "scale", "degradation", "method")) -> list[dict]:
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for k, rs in groups.items():
        d = dict(zip(keys, k))
        d["n"] = len(rs)
        d["psnr"] = float(np.mean([r["psnr"] for r in rs]))
        d["ssim"] = float(np.mean([r["ssim"] for r in rs]))
        d["seconds"] = float(np.mean([r["seconds"] for r in rs]))
        out.append(d)
    return out


# ------------------------------------------------------------------------------- parts
def part_main(args):
    datasets = args.datasets or list(BENCHMARKS)
    for scale in args.scales:
        out = RES / f"main_results_x{scale}.csv"
        keep = []
        if args.datasets and out.exists():           # re-run of some image banks: keep the others
            with open(out, newline="", encoding="utf-8") as f:
                keep = [r for r in csv.DictReader(f) if r["dataset"] not in datasets]
        rows = []
        for deg in ("ideal", "bicubic"):
            model = bundled(scale, deg)
            methods = dict(baseline_methods(scale), **model_methods(model))
            for ds in datasets:
                evaluate_methods(benchmark(ds), scale, deg, methods, ds, rows)
                write_csv(out, keep + rows, FIELDS)
    part_summary(args)


def part_summary(args):
    """Merge results/main_results_x*.csv into main_results.csv and main_summary.csv."""
    rows = []
    for path in sorted(RES.glob("main_results_x*.csv")):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["scale"] = int(r["scale"])
                for k in ("psnr", "ssim", "seconds"):
                    r[k] = float(r[k])
                rows.append(r)
    order = {d: i for i, d in enumerate(BENCHMARKS)}
    rows.sort(key=lambda r: (r["scale"], r["degradation"] != "ideal", order.get(r["dataset"], 9)))
    if rows:
        write_csv(RES / "main_results.csv", rows, FIELDS)
        write_csv(RES / "main_summary.csv", summarise(rows))


def part_testimages(args):
    rows = []
    for scale in (2, 3):
        for deg in ("ideal", "bicubic"):
            model = bundled(scale, deg)
            methods = dict(baseline_methods(scale), **model_methods(model))
            images = [(n, example_image(n)) for n in TEST_SET]
            evaluate_methods(images, scale, deg, methods, "test_images", rows)
    write_csv(RES / "test_images.csv", rows, FIELDS)
    write_csv(RES / "test_images_summary.csv", summarise(rows))


def ablation_models(deg: str, sweeps: int):
    """Train the variant models of the ablation study (x2)."""
    pairs = gallery(2, deg, 28)
    base = bundled(2, deg)
    out = {"full": base}

    def train(name, cfg):
        print(f"  training {name} ({deg})", flush=True)
        out[name] = Model.train(pairs, cfg)

    def cfg_with(**kw):
        cfg = ModelConfig(scale=2, degradation=deg).release1()
        cfg.filter.sweeps_per_pair = sweeps
        for k, v in kw.items():
            setattr(cfg, k, v)
        return cfg

    c = cfg_with(details=False)
    c.filter.method = "pooled_ls"
    train("pooled_ls", c)
    c = cfg_with(details=False)
    c.filter.hdp.duration = "geometric"
    train("hdphmm", c)
    c = cfg_with(details=False)
    c.filter.hdp.K = 2
    train("two_state", c)
    c = cfg_with(details=False)
    c.filter.crp_init = False
    c.filter.precision_weights = False
    train("no_precision", c)
    from dwt_hdpcpp.interscale import collect_training_data, train_interscale
    for name, kw in (("single_operator", dict(K=1)), ("relation_10_only", dict(relations=("10",)))):
        # the detail variants keep the learned filter of the bundled model
        cfg = cfg_with()
        for k, v in kw.items():
            setattr(cfg.interscale, k, v)
        rng = np.random.default_rng(cfg.seed)
        data = collect_training_data(pairs, base.h, base.bank, 2, cfg.interscale, rng)
        print(f"  training {name} ({deg})", flush=True)
        ism = train_interscale(data, 2, cfg.interscale, rng)
        out[name] = Model(base.spec, base.c, ism, 0.0, True, dict(base.meta, variant=name))
    return out


def part_ablation(args):
    rows = []
    images = benchmark("Set14") + benchmark("B100")
    for deg in ("ideal", "bicubic"):
        ms = ablation_models(deg, args.sweeps)
        full = ms["full"]
        start = Model.start(2)
        variants = {
            "A1 Daub-8, extremal phase (no symmetrising)": lambda X: baseline_upscale(X, 2, "daub8"),
            "A2 Daub-8 start (symmetrised)": lambda X: start.upscale(X),
            "A3 least-squares filter (no HDP)": lambda X: ms["pooled_ls"].upscale(X),
            "A4 HDP-HMM filter (geometric steps)": lambda X: ms["hdphmm"].upscale(X),
            "A5 HDP-CPP filter, two states (K = 2)": lambda X: ms["two_state"].upscale(X),
            "A6 HDP-CPP filter, equal weights, no CRP": lambda X: ms["no_precision"].upscale(X),
            "A7 HDP-CPP filter (LL path)": lambda X: full.upscale(X, details=False),
            "A8 + details, one Gaussian operator": lambda X: ms["single_operator"].upscale(X),
            "A9 + details, relation 1->0 only": lambda X: ms["relation_10_only"].upscale(X),
            "A10 + details, no self-validation": lambda X: _no_sv(full, X),
            "A11 full HDP-CPP": lambda X: full.upscale(X),
            "A12 oracle level-0 sub-bands": lambda X: None,
            "R  ideal (DCT) interpolation": lambda X: baseline_upscale(X, 2, "ideal"),
            "R  bicubic": lambda X: baseline_upscale(X, 2, "bicubic"),
        }
        for ds_name, Yfull in images:
            X, Y = lr_hr(Yfull, 2, deg)
            for vname, fn in variants.items():
                if vname.startswith("A12"):
                    t0 = time.perf_counter()
                    det = oracle_details(Y, X, full.h, full.bank, 2)
                    out = wzp(X, full.h, 2) + detail_synthesis(det, full.bank, 2, Y.shape)
                    dt = time.perf_counter() - t0
                else:
                    out, dt = timed(lambda: fn(X))
                p, q = score(Y, out, 2)
                rows.append(dict(dataset="Set14+B100", image=ds_name, scale=2, degradation=deg, method=vname,
                                 psnr=p, ssim=q, seconds=dt, rho=""))
            print(f"  ablation {deg} {ds_name}: full {rows[-4]['psnr']:.2f}", flush=True)
        write_csv(RES / "ablation_results.csv", rows, FIELDS)
    write_csv(RES / "ablation.csv", summarise(rows, ("degradation", "method")))


def _no_sv(model: Model, X):
    sv = model.self_validation
    model.self_validation = False
    try:
        return model.upscale(X)
    finally:
        model.self_validation = sv


def part_gallery(args):
    from dwt_hdpcpp.datasets import gallery_files
    rows = []
    images = benchmark("Set5") + benchmark("Set14")
    for deg in ("ideal", "bicubic"):
        for J in (1, 2, 4, 7, 14, 28, 56, 91):
            cfg = ModelConfig(scale=2, degradation=deg).release1()
            cfg.filter.sweeps_per_pair = args.sweeps
            pairs = gallery(2, deg, J, files=gallery_files(J))
            t0 = time.perf_counter()
            m = Model.train(pairs, cfg)
            tt = time.perf_counter() - t0
            for name, Yfull in images:
                X, Y = lr_hr(Yfull, 2, deg)
                for mname, fn in (("LL path", lambda X: m.upscale(X, details=False)),
                                  ("full", lambda X: m.upscale(X))):
                    p, q = score(Y, fn(X), 2)
                    rows.append(dict(degradation=deg, J=J, image=name, method=mname, psnr=p, ssim=q,
                                     train_seconds=tt, amplitude=" ".join(f"{a:.4f}" for a in m.spec.normalised(m.c))))
            print(f"  gallery {deg} J={J}: LL {np.mean([r['psnr'] for r in rows[-2 * len(images)::2]]):.3f} "
                  f"full {np.mean([r['psnr'] for r in rows[-2 * len(images) + 1::2]]):.3f} ({tt:.0f} s)", flush=True)
            write_csv(RES / "gallery_size_results.csv", rows)
    summ = {}
    for r in rows:
        summ.setdefault((r["degradation"], r["J"], r["method"]), []).append(r)
    write_csv(RES / "gallery_size.csv", [dict(degradation=k[0], J=k[1], method=k[2],
                                              psnr=float(np.mean([r["psnr"] for r in v])),
                                              ssim=float(np.mean([r["ssim"] for r in v])),
                                              train_seconds=v[0]["train_seconds"], amplitude=v[0]["amplitude"])
                                         for k, v in summ.items()])


def part_budget(args):
    from dwt_hdpcpp.filter_learning import learn_filter
    from dwt_hdpcpp.filters import FilterSpec
    rows = []
    images = benchmark("Set5") + benchmark("Set14")
    spec = FilterSpec.for_scale(2)
    for deg in ("ideal", "bicubic"):
        pairs = gallery(2, deg, 28)
        lr = [(n, *lr_hr(Y, 2, deg)) for n, Y in images]
        for S in (10, 100, 1000, 8000):
            for seed in (1, 2, 3):
                cfg = FilterLearningConfig(sweeps_per_pair=S).release1()
                t0 = time.perf_counter()
                fl = learn_filter(pairs, spec, cfg, np.random.default_rng(seed))
                tt = time.perf_counter() - t0
                h = spec.half_to_full(fl.c)
                ps = [psnr(Y, quantize(wzp(X, h, 2)), 2) for _, X, Y in lr]
                a = spec.normalised(fl.c)
                rows.append(dict(degradation=deg, sweeps_per_pair=S, seed=seed, psnr=float(np.mean(ps)),
                                 seconds=tt, n_states=fl.n_states_trace[-1], n_segments=fl.n_segments_trace[-1],
                                 amplitude=" ".join(f"{v:.5f}" for v in a),
                                 posterior_sd=" ".join(f"{v:.5f}" for v in fl.posterior_sd),
                                 boundary_prob=" ".join(f"{v:.3f}" for v in fl.boundary_prob)))
                print(f"  budget {deg} S={S} seed={seed}: {rows[-1]['psnr']:.4f} dB ({tt:.0f} s)", flush=True)
                write_csv(RES / "gibbs_budget.csv", rows)


def part_noise(args):
    rows = []
    images = [(f"{ds}/{n}", Y) for ds in ("Set5", "Set14") for n, Y in benchmark(ds)]
    model = bundled(2, "ideal")
    settings = [("poisson a=0.25", 0.25, 0.0, 0.0), ("poisson a=1", 1.0, 0.0, 0.0),
                ("poisson a=4", 4.0, 0.0, 0.0), ("cpp a=1, sD=0.5, sr=2", 1.0, 0.5, 2.0)]
    for label, a, sd, sr in settings:
        from dwt_hdpcpp.degradation import cpp_dispersion
        aeff = cpp_dispersion(a, sd)
        for i, (name, Yfull) in enumerate(images):
            X, Y = lr_hr(Yfull, 2, "ideal")
            Xn = compound_poisson_noise(X, a, sd, sr, np.random.default_rng(1000 + i))  # one noise draw per image
            noise = {"a": aeff, "sigma_r": sr}
            methods = {
                "bicubic": lambda: baseline_upscale(Xn, 2, "bicubic"),
                "HDP-CPP, no denoising": lambda: model.upscale(Xn),
                "HDP-CPP + post-filter 0.7": lambda: model.upscale(Xn, post_sigma=0.7),
                "HDP-CPP + CPP denoising": lambda: model.upscale(Xn, noise=noise),
                "HDP-CPP + CPP denoising + post-filter 0.5": lambda: model.upscale(Xn, noise=noise, post_sigma=0.5),
            }
            for mname, fn in methods.items():
                out, dt = timed(fn)
                p, q = score(Y, out, 2)
                rows.append(dict(setting=label, image=name, method=mname, psnr=p, ssim=q, seconds=dt,
                                 lr_psnr=psnr(X, Xn)))
        print(f"  noise {label}: " + ", ".join(
            f"{m} {np.mean([r['psnr'] for r in rows if r['setting'] == label and r['method'] == m]):.2f}"
            for m in methods), flush=True)
        write_csv(RES / "noise_results.csv", rows)
    # post-filter sweep (clean and noisy)
    prow = []
    for label, a in (("clean", 0.0), ("poisson a=1", 1.0)):
        for sig in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
            ps = []
            for i, (name, Yfull) in enumerate(images):
                X, Y = lr_hr(Yfull, 2, "ideal")
                Xin = compound_poisson_noise(X, a, rng=np.random.default_rng(1000 + i)) if a else X
                ps.append(psnr(Y, quantize(model.upscale(Xin, post_sigma=sig)), 2))
            prow.append(dict(setting=label, sigma=sig, psnr=float(np.mean(ps))))
            print(f"  post-filter {label} sigma={sig}: {prow[-1]['psnr']:.3f}", flush=True)
    write_csv(RES / "post_filter.csv", prow)
    summ = {}
    for r in rows:
        summ.setdefault((r["setting"], r["method"]), []).append(r)
    write_csv(RES / "noise.csv", [dict(setting=k[0], method=k[1], psnr=float(np.mean([r["psnr"] for r in v])),
                                       ssim=float(np.mean([r["ssim"] for r in v])),
                                       lr_psnr=float(np.mean([r["lr_psnr"] for r in v])))
                                  for k, v in summ.items()])


def part_selfval(args):
    """rho of relation 2->1 (LR only) against the best rho of relation 1->0, per image and band."""
    from dwt_hdpcpp.dwt import band_name, detail_keys
    from dwt_hdpcpp.interscale import coarse_of, fit_detail_targets
    model = bundled(2, "ideal")
    keys = detail_keys(2)
    rows = []
    for ds in ("Set14", "B100"):
        for name, Yfull in benchmark(ds):
            X, Y = lr_hr(Yfull, 2, "ideal")
            pr, pc = (-X.shape[0]) % 2, (-X.shape[1]) % 2
            Xp = np.pad(X, ((0, pr), (0, pc)), mode="symmetric")
            det = model.interscale.predict(Xp)
            Yp = np.pad(Y, ((0, 2 * pr), (0, 2 * pc)), mode="symmetric")
            T0 = fit_detail_targets(Yp - wzp(Xp, model.h, 2), model.bank, 2, 20)
            C1 = coarse_of(Xp, model.h, 2)
            T1 = fit_detail_targets(Xp - wzp(C1, model.h, 2), model.bank, 2, 10)
            P1 = model.interscale.predict(C1)
            ll = psnr(Y, quantize(model.upscale(X, details=False)), 2)
            sv = psnr(Y, quantize(model.upscale(X)), 2)
            nosv = psnr(Y, quantize(_no_sv(model, X)), 2)
            for k in keys:
                r21 = float(np.sum(P1[k] * T1[k]) / max(np.sum(P1[k] ** 2), 1e-12))
                r10 = float(np.sum(det[k] * T0[k]) / max(np.sum(det[k] ** 2), 1e-12))
                rows.append(dict(dataset=ds, image=name, band=band_name(k, 2), rho_21=r21, rho_10=r10,
                                 gain_sv=sv - ll, gain_nosv=nosv - ll))
            print(f"  self-validation {ds} {name}: gain {sv - ll:+.3f} (without {nosv - ll:+.3f})", flush=True)
    write_csv(RES / "self_validation.csv", rows)


def part_prior(args):
    """Prior of the filter (CPP, HMM, none) against the size of the image bank: LL path only."""
    from dwt_hdpcpp.datasets import gallery_files
    from dwt_hdpcpp.filter_learning import learn_filter, pooled_lm
    from dwt_hdpcpp.filters import FilterSpec, daub8_start
    rows = []
    images = benchmark("Set5") + benchmark("Set14")
    spec = FilterSpec.for_scale(2)
    for deg in ("ideal", "bicubic"):
        lr = [(n, *lr_hr(Y, 2, deg)) for n, Y in images]
        for J in (1, 2, 4, 7, 14, 28):
            pairs = gallery(2, deg, J, files=gallery_files(J))
            variants = [("pooled least squares", None, 0)]
            variants += [("HDP-CPP (Poisson steps)", "poisson", sd) for sd in (1, 2, 3)]
            variants += [("HDP-HMM (geometric steps)", "geometric", sd) for sd in (1, 2, 3)]
            for name, dur, seed in variants:
                if dur is None:
                    c = pooled_lm(pairs, spec, daub8_start(spec))
                else:
                    cfg = FilterLearningConfig(sweeps_per_pair=args.sweeps).release1()
                    cfg.hdp.duration = dur
                    c = learn_filter(pairs, spec, cfg, np.random.default_rng(seed)).c
                h = spec.half_to_full(c)
                p = float(np.mean([psnr(Y, quantize(wzp(X, h, 2)), 2) for _, X, Y in lr]))
                rows.append(dict(degradation=deg, J=J, prior=name, seed=seed, psnr=p,
                                 amplitude=" ".join(f"{a:.4f}" for a in spec.normalised(c))))
            print(f"  prior {deg} J={J}: " + ", ".join(
                f"{n} {np.mean([r['psnr'] for r in rows if r['degradation'] == deg and r['J'] == J and r['prior'] == n]):.3f}"
                for n in ("pooled least squares", "HDP-CPP (Poisson steps)", "HDP-HMM (geometric steps)")), flush=True)
            write_csv(RES / "prior_vs_bank_size.csv", rows)


def part_noise_bank(args) -> None:
    """Noise removal with the learned bank as it is and with the tight frame next to it, for all four models."""
    from dwt_hdpcpp.denoise import denoise
    images = [(f"{ds}/{n}", Y) for ds in ("Set5", "Set14") for n, Y in benchmark(ds)]
    rows = []
    for scale in (2, 3):
        for deg in ("ideal", "bicubic"):
            model = bundled(scale, deg)
            for label, a, sr in (("poisson a=0.25", 0.25, 0.0), ("poisson a=1", 1.0, 0.0), ("poisson a=4, sr=3", 4.0, 3.0)):
                got = {}
                for i, (name, Yfull) in enumerate(images):
                    X, Y = lr_hr(Yfull, scale, deg)
                    Xn = compound_poisson_noise(X, a, 0.0, sr, np.random.default_rng(1000 + i))
                    for method, out in (("bicubic", baseline_upscale(Xn, scale, "bicubic")), ("no denoising", model.upscale(Xn)),
                                        ("learned bank", model.upscale(denoise(Xn, model.bank, scale, a, sr, tight=False))),
                                        ("tight bank", model.upscale(denoise(Xn, model.bank, scale, a, sr)))):
                        got.setdefault(method, []).append(score(Y, out, scale))
                rows += [dict(scale=scale, degradation=deg, setting=label, method=m, psnr=float(np.mean([p for p, _ in v])),
                              ssim=float(np.mean([q for _, q in v]))) for m, v in got.items()]
                print(f"  x{scale} {deg} {label}: " + ", ".join(f"{r['method']} {r['psnr']:.2f}" for r in rows[-4:]), flush=True)
    write_csv(RES / "noise_bank.csv", rows)


PARTS = {"main": part_main, "summary": part_summary, "selfval": part_selfval, "prior": part_prior,
         "testimages": part_testimages, "ablation": part_ablation, "gallery": part_gallery, "budget": part_budget,
         "noise": part_noise, "noisebank": part_noise_bank}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+", choices=list(PARTS) + ["all"])
    ap.add_argument("--sweeps", type=int, default=1000, help="Gibbs sweeps per pair of the variant models")
    ap.add_argument("--scales", type=int, nargs="+", default=[2, 3], help="scales of the main experiment")
    ap.add_argument("--datasets", nargs="+", default=None, help="image banks of the main experiment (default all)")
    args = ap.parse_args()
    parts = [p for p in PARTS if p != "summary"] if "all" in args.parts else args.parts
    for p in parts:
        print(f"== {p}", flush=True)
        t0 = time.perf_counter()
        PARTS[p](args)
        print(f"== {p} done in {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
