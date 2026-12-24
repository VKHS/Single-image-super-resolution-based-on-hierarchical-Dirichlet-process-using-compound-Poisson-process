"""Train the bundled models (models/hdpcpp_<degradation>_x<s>.npz) with the article's budget.

* gallery: J = 28 T91 images (``data/external/T91``, see fetch_data.py);
* intra-scale HDP-CPP: 8000 blocked Gibbs sweeps after every pair (burn-in half);
* inter-scale HDP: up to 200,000 coarse pixels per scale relation, 120 sweeps;
* gain factor of the details (``gains="calibrated"``) from the same pairs.

Usage:  python python/scripts/train_models.py [--scales 2 3] [--degradations ideal bicubic] [--exact] [--engine native]
        python python/scripts/train_models.py --calibrate         # gain factor of the stored models only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdpcpp import Model, ModelConfig  # noqa: E402
from dwt_hdpcpp.datasets import gallery, gallery_files  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--degradations", nargs="+", default=["ideal", "bicubic"])
    ap.add_argument("--sweeps", type=int, default=8000)
    ap.add_argument("--gallery", type=int, default=28)
    ap.add_argument("--exact", action="store_true",
                    help="exact concentration updates (default: those of release 1.0, which made the bundled models)")
    ap.add_argument("--engine", default="python", choices=["python", "native"], help="sampler of the filter learning")
    ap.add_argument("--calibrate", action="store_true", help="keep the stored models, compute their gain factor only")
    ap.add_argument("--out", default=str(ROOT / "models"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    if args.calibrate:
        report = json.loads((out / "training_report.json").read_text(encoding="utf-8"))
    for s in args.scales:
        for deg in args.degradations:
            if args.calibrate:
                path = out / f"hdpcpp_{deg}_x{s}.npz"
                model = Model.load(path)
                model.calibrate(gallery(s, deg, args.gallery))
                model.save(path.with_suffix(".new.npz"))
                path.with_suffix(".new.npz").replace(path)          # a running experiment never sees half a file
                report[path.name]["gain_factor"] = round(model.gain_factor, 4)
                print(f"{path.name}: gain factor {model.gain_factor:.4f}", flush=True)
                continue
            cfg = ModelConfig(scale=s, degradation=deg)
            if not args.exact:
                cfg.release1()                         # the sampler the bundled models were trained with
            cfg.filter.engine = args.engine
            cfg.filter.sweeps_per_pair = args.sweeps
            pairs = gallery(s, deg, args.gallery)
            t0 = time.perf_counter()
            model, fl = Model.train(pairs, cfg, verbose=False, return_parts=True)
            path = out / f"hdpcpp_{deg}_x{s}.npz"
            model.save(path)
            np.savez_compressed(out / f"filter_learning_{deg}_x{s}.npz",
                                pair_amplitudes=fl.pair_amplitudes, pair_variances=fl.pair_variances,
                                posterior_amplitude=fl.posterior_amplitude, posterior_sd=fl.posterior_sd,
                                boundary_prob=fl.boundary_prob, coassign=fl.coassign, final_path=fl.final_path,
                                trace_step=10,
                                n_states=np.array(fl.n_states_trace[::10], dtype=np.int16),
                                n_segments=np.array(fl.n_segments_trace[::10], dtype=np.int16),
                                loglik=np.array(fl.loglik_trace[::10], dtype=np.float32),
                                alpha=np.array(fl.alpha_trace[::10], dtype=np.float32),
                                gamma=np.array(fl.gamma_trace[::10], dtype=np.float32), c=fl.c, c_start=fl.c_start,
                                lam=fl.final_state.lam, mu=fl.final_state.mu,
                                interscale_occupancy=model.interscale.trace["occupancy"],
                                interscale_group_occupancy=model.interscale.trace["group_occupancy"],
                                interscale_n_states=np.array(model.interscale.trace["n_states"]),
                                interscale_alpha=np.array(model.interscale.trace["alpha"]),
                                interscale_gamma=np.array(model.interscale.trace["gamma"]),
                                interscale_loglik=np.array(model.interscale.trace["loglik"]))
            report[path.name] = dict(model.summary(), total_seconds=time.perf_counter() - t0,
                                     gallery=[f.name for f in gallery_files(args.gallery)])
            print(f"{path.name}: {report[path.name]['total_seconds']:.1f} s", flush=True)
    (out / "training_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
