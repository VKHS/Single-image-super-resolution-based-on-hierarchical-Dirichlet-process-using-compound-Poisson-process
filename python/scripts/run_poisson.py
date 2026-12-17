"""The Poisson family (docs/10_poisson_family.md): scenarios and studies -> results/poisson/*.csv.

    python python/scripts/run_poisson.py scenarios   # S1-S11 at full size: every closed-form check
    python python/scripts/run_poisson.py synthetic   # step laws fitted to synthetic segmentations
    python python/scripts/run_poisson.py filter      # step laws in the filter learning (T91, x2 and x3)
    python python/scripts/run_poisson.py noise       # six noise models through the up-scaling (Set5 + Set14)
    python python/scripts/run_poisson.py all

``filter`` and ``noise`` need the fetched image banks (python/scripts/fetch_data.py);
``scenarios`` and ``synthetic`` need nothing but the repository.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdpcpp import Model, psnr  # noqa: E402
from dwt_hdpcpp.datasets import benchmark, gallery, gallery_files, lr_hr  # noqa: E402
from dwt_hdpcpp.degradation import quantize  # noqa: E402
from dwt_hdpcpp.dwt import wzp  # noqa: E402
from dwt_hdpcpp.poisson import imaging, scenarios, studies  # noqa: E402

RES = ROOT / "results" / "poisson"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", path.relative_to(ROOT), flush=True)


# --------------------------------------------------------------------------- scenarios
def part_scenarios(args):
    rows, summ = [], []
    for key, fn in scenarios.SCENARIOS:
        t0 = time.perf_counter()
        r = fn(1.0)
        dt = time.perf_counter() - t0
        rows += [c.row() for c in r.checks]
        held = sum(c.ok for c in r.checks)
        summ.append({"scenario": key, "title": r.title, "checks": len(r.checks), "held": held, "seconds": dt})
        print(f"  {key} {r.title}: {held}/{len(r.checks)} checks hold ({dt:.1f} s)", flush=True)
    write_csv(RES / "scenarios.csv", rows)
    write_csv(RES / "scenario_summary.csv", summ)


# --------------------------------------------------------------------------- synthetic
def part_synthetic(args):
    rows = []
    for truth in ("poisson", "negbin", "geometric"):
        for rep in range(args.reps):
            Y, z, bnd = studies.hsmm_data(truth, 100, np.random.default_rng(500 + rep))
            ntrue = int(bnd.sum()) + 1
            for key, _lab, opts in studies.DURATIONS:
                fit = studies.fit_segmentation(Y, opts, args.synthetic_sweeps, args.synthetic_sweeps // 2,
                                               np.random.default_rng(900 + rep))
                sc = studies.segmentation_scores(fit["boundary"], bnd, ntrue, fit["n_segments"])
                rows.append({"truth": truth, "rep": rep, "fit": key, "true_segments": ntrue,
                             "mean_segments": float(fit["n_segments"].mean()), **sc,
                             "mean_r": float(fit["r"].mean()), "seconds": fit["seconds"]})
            last = rows[-len(studies.DURATIONS):]
            print(f"  truth {truth} rep {rep}: " + ", ".join(f"{q['fit']} Brier {q['brier']:.4f}" for q in last),
                  flush=True)
        write_csv(RES / "durations_synthetic.csv", rows)


# ------------------------------------------------------------------------------ filter
_PAIRS = {}


def _filter_task(task):
    from dwt_hdpcpp.filter_learning import FilterLearningConfig, learn_filter
    from dwt_hdpcpp.filters import FilterSpec
    scale, deg, key, seed, sweeps = task
    opts = {k: o for k, _l, o in studies.DURATIONS}[key]
    if (scale, deg) not in _PAIRS:
        _PAIRS[(scale, deg)] = (gallery(scale, deg, 28, files=gallery_files(28)),
                                [lr_hr(Y, scale, deg) for _n, Y in benchmark("Set5") + benchmark("Set14")])
    pairs, test = _PAIRS[(scale, deg)]
    spec = FilterSpec.for_scale(scale)
    cfg = FilterLearningConfig(sweeps_per_pair=sweeps)
    for k, v in opts.items():
        setattr(cfg.hdp, k, v)
    t0 = time.perf_counter()
    res = learn_filter(pairs, spec, cfg, np.random.default_rng(seed))
    dt = time.perf_counter() - t0
    h = spec.half_to_full(res.c)
    p = float(np.mean([psnr(Y, quantize(wzp(X, h, scale)), scale) for X, Y in test]))
    occ = np.unique(res.final_path)
    return {"scale": scale, "degradation": deg, "fit": key, "seed": seed, "psnr": p,
            "segments": float(np.mean(res.n_segments_trace[-sweeps // 2:])),
            "states": float(np.mean(res.n_states_trace[-sweeps // 2:])),
            "r_occupied": " ".join(f"{v:g}" for v in res.final_state.r[occ]),
            "lam_occupied": " ".join(f"{v:.3g}" for v in res.final_state.lam[occ]),
            "boundary_prob": " ".join(f"{v:.4f}" for v in res.boundary_prob),
            "amplitude": " ".join(f"{a:.5f}" for a in spec.normalised(res.c)), "seconds": dt}


def part_filter(args):
    tasks = [(s, d, key, seed, args.sweeps) for s, d in ((2, "ideal"), (2, "bicubic"), (3, "ideal"))
             for key, _l, _o in studies.DURATIONS for seed in (1, 2, 3)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for row in ex.map(_filter_task, tasks):
            rows.append(row)
            print(f"  x{row['scale']} {row['degradation']} {row['fit']} seed {row['seed']}: {row['psnr']:.4f} dB, "
                  f"{row['segments']:.2f} segments ({row['seconds']:.0f} s)", flush=True)
            write_csv(RES / "durations_filter.csv", rows)


# ------------------------------------------------------------------------------- noise
def part_noise(args):
    model = Model.load(ROOT / "models" / "hdpcpp_ideal_x2.npz")
    images = [(f"{ds}/{n}", Y) for ds in ("Set5", "Set14") for n, Y in benchmark(ds)]
    rows = []
    for nm in imaging.noise_models():
        for i, (name, Yfull) in enumerate(images):
            X, Y = lr_hr(Yfull, 2, "ideal")
            for r in studies.noise_study_image(model, X, Y, nm, np.random.default_rng(1000 + i)):
                rows.append({"image": name, **r})
        sub = [r for r in rows if r["noise"] == nm.key]
        print(f"  {nm.key}: " + ", ".join(
            f"{m} {np.mean([r['psnr'] for r in sub if r['method'] == m]):.2f}"
            for m in dict.fromkeys(r["method"] for r in sub)), flush=True)
        write_csv(RES / "noise_family.csv", rows)
    write_csv(RES / "noise_family_summary.csv", summarise_noise(rows))


def summarise_noise(rows: list[dict]) -> list[dict]:
    summ = []
    for nm in imaging.noise_models():
        for m in dict.fromkeys(r["method"] for r in rows if r["noise"] == nm.key):
            sub = [r for r in rows if r["noise"] == nm.key and r["method"] == m]
            summ.append({"noise": nm.key, "label": nm.label, "method": m,
                         "psnr": float(np.mean([float(r["psnr"]) for r in sub])),
                         "ssim": float(np.mean([float(r["ssim"]) for r in sub])),
                         "lr_psnr": float(np.mean([float(r["lr_psnr"]) for r in sub])),
                         "vst": nm.matched_vst().label, "n": len(sub)})
    return summ


PARTS = {"scenarios": part_scenarios, "synthetic": part_synthetic, "filter": part_filter, "noise": part_noise}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+", choices=list(PARTS) + ["all"])
    ap.add_argument("--sweeps", type=int, default=1000, help="Gibbs sweeps per pair in the filter study")
    ap.add_argument("--synthetic-sweeps", type=int, default=600, help="Gibbs sweeps per synthetic fit")
    ap.add_argument("--reps", type=int, default=10, help="synthetic data sets per step law")
    ap.add_argument("--jobs", type=int, default=2, help="processes of the filter study")
    args = ap.parse_args()
    parts = list(PARTS) if "all" in args.parts else args.parts
    for p in parts:
        print(f"== {p}", flush=True)
        t0 = time.perf_counter()
        PARTS[p](args)
        print(f"== {p} done in {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
