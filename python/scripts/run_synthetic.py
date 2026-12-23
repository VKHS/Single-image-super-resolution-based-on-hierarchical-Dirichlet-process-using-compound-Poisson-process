"""The experiments on synthetic data (docs/12_synthetic_data.md) -> results/synthetic/*.csv, every row tagged.

    python python/scripts/run_synthetic.py data            # data/synthetic: images and manifest (seconds)
    python python/scripts/run_synthetic.py e00 e01 ...     # some of the experiments; a prefix selects a group
    python python/scripts/run_synthetic.py train           # models trained on the synthetic gallery (and on T91)
    python python/scripts/run_synthetic.py transfer        # those models on Set5, Set14 and B100 (real images)
    python python/scripts/run_synthetic.py all             # everything (about 2 h on two cores)

The studies are in ``dwt_hdpcpp.synthetic.studies``.  Only the parts whose tables are tagged ``real`` need the
fetched image banks (python/scripts/fetch_data.py).  The samplers run in the C kernel (``dwt_hdpcpp.native``).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdpcpp import native  # noqa: E402
from dwt_hdpcpp.model import Model  # noqa: E402
from dwt_hdpcpp.synthetic import dataset, studies  # noqa: E402
from dwt_hdpcpp.synthetic.tags import REAL, write_csv  # noqa: E402

RES = ROOT / "results" / "synthetic"
CACHE = ROOT / "results" / "cache"


def _call(job):
    key, task = job
    return studies.STUDIES[key][1](task)


def run_study(key: str, size: float, jobs: int, out: Path) -> None:
    tasks, _fn, name, tag = studies.STUDIES[key]
    todo = [(key, t) for t in tasks(size)]
    t0, rows = time.perf_counter(), []
    if key == "e03-speed" or jobs == 1:                          # timings: one process
        for j in todo:
            rows += _call(j)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for r in ex.map(_call, todo):
                rows += r
    write_csv(out / name, rows, tag)
    print(f"{key}: {len(todo)} tasks, {len(rows)} rows -> {name} ({time.perf_counter() - t0:.0f} s)", flush=True)


# --------------------------------------------------------------------- training and transfer
def _model_path(train: str, s: int, deg: str) -> Path:
    return ROOT / "models" / f"hdpcpp_syn_{deg}_x{s}.npz" if train == "synthetic" else CACHE / f"t91_exact_{deg}_x{s}.npz"


def _train(task):
    t0 = time.perf_counter()
    m = studies.e10_train(task)
    train, s, deg, _size = task
    path = _model_path(train, s, deg)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(path)
    return f"  {path.name}: {time.perf_counter() - t0:.0f} s"


def part_train(size: float, jobs: int) -> None:
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for msg in ex.map(_train, studies.e10_train_tasks(size)):
            print(msg, flush=True)


def _transfer(task):
    _ds, s, deg = task
    models = {"T91, bundled": studies.bundled(deg, s), "T91, exact updates": Model.load(_model_path("T91", s, deg)),
              "synthetic": Model.load(_model_path("synthetic", s, deg))}
    return studies.e10_transfer(task, models)


def part_transfer(size: float, jobs: int) -> None:
    rows, t0 = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for r in ex.map(_transfer, studies.e10_transfer_tasks(size)):
            rows += r
    write_csv(RES / "e10_transfer_to_real_images.csv", rows, REAL)
    print(f"transfer: {len(rows)} rows ({time.perf_counter() - t0:.0f} s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+", help="data, train, transfer, all, or a prefix of: " + " ".join(studies.STUDIES))
    ap.add_argument("--size", type=float, default=1.0, help="fraction of the repetitions (1: the stored tables)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, default=RES)
    args = ap.parse_args()
    if not native.available():
        raise SystemExit("the experiments need a C compiler (cc, gcc or clang) for the native sampler")
    native.library()                                             # compile once, before the processes start
    every = "all" in args.parts
    if every or "data" in args.parts:
        rows = dataset.build()
        print(f"data/synthetic: {len(rows)} images, {sum(r['clipped_pixels'] for r in rows)} clipped pixels", flush=True)
    for key in studies.STUDIES:
        if every or any(key.startswith(p) for p in args.parts if p not in ("data", "train", "transfer")):
            run_study(key, args.size, args.jobs, args.out)
    if every or "train" in args.parts:
        part_train(args.size, args.jobs)
    if every or "transfer" in args.parts:
        part_transfer(args.size, args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
