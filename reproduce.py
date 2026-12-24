#!/usr/bin/env python3
"""Recompute the results of this repository and compare them, value by value, with the published ones.

    python reproduce.py                     quick: everything that needs no download (a few minutes)
    python reproduce.py --level standard    + the image banks: the main tables and every study that trains nothing
    python reproduce.py --level full        every number, model and figure, training included (hours)
    python reproduce.py benchmarks noise    only these steps
    python reproduce.py --list              the steps: what they make, what they need, how long they take
    python reproduce.py --combine a.json b.json     one table from the report.json of several machines

The steps run on a copy of the repository in ``reproduced/``, so nothing in your checkout is overwritten.  Every table,
model and image that a step makes is deleted from the copy first, computed again, and compared with the published file:

    identical    the same text, bit for bit
    equal        the same up to rounding (the tolerances are in ``TOLERANCE`` below)
    DIFFERENT    not the same: the largest deviation is printed, and the exit status is 1

``reproduced/REPORT.md`` and ``report.json`` say what was compared, on which system and with which versions;
``reproduced/logs/`` has the output of every step (``tail -f reproduced/logs/benchmarks.out``).  If you change the code,
the same command tells which published numbers your change moves.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEVELS = ("quick", "standard", "full")
SCRIPTS = "python/scripts/"

# --------------------------------------------------------------------------------- tolerances of "equal"
# Results are printed with six significant digits.  Two machines may differ in the last bits of a sum, which can move
# the last printed digit, and a pixel at a rounding boundary by one grey level.  Times are never compared.
TIMES = re.compile(r"seconds|^time")
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|\bnan\b|[-+]?\binf\b")
TOLERANCE = [                                     # (columns, absolute tolerance, relative tolerance); first match counts
    (re.compile(r"psnr|_db$|^gain"), 1e-3, 0.0),
    (re.compile(r"ssim"), 1e-4, 0.0),
    (re.compile(r"."), 1e-6, 1e-3),
]
ARRAY_RELATIVE = 1e-6                             # arrays of a model, relative to the largest entry
FIGURE_GREY = 1.0                                 # mean absolute difference of two drawings, grey levels of 255


# --------------------------------------------------------------------------------- the steps
@dataclass
class Step:
    name: str
    level: str
    command: list
    makes: list                                   # files or glob patterns, relative to the repository
    what: str
    minutes: float                                # on a GitHub machine (x86-64, two cores, four threads), four steps at a time
    needs: tuple = ()                             # image banks
    after: tuple = ()                             # steps that must run first
    kernel: bool = False                          # needs a C compiler
    timing: tuple = ()                            # files with nothing but times: made, not compared
    folder: str = ""                              # where the step puts its files, if not in their published place

    def made(self, work: Path, file: str) -> Path:
        return work / self.folder / Path(file).name if self.folder else work / file


def _exp(name, part, level, makes, what, minutes, needs):
    return Step(name, level, [SCRIPTS + "run_experiments.py", part], [f"results/{m}.csv" for m in makes], what, minutes, needs)


def _syn(name, level, makes, what, minutes, needs=()):
    return Step(name, level, [SCRIPTS + "run_synthetic.py", name, "--jobs", "1"], [f"results/synthetic/{makes}.csv"], what,
                minutes, needs, kernel=True, timing=(f"results/synthetic/{makes}.csv",) if name == "e03-speed" else ())


BENCH = ("Set5", "Set14", "B100", "U100")
BANKS = ("T91",) + BENCH
STEPS = [
    Step("tables", "quick", [SCRIPTS + "make_tables.py", "--check"], [], "the tables of README.md and docs/ are those of results/*.csv", 0.1),
    Step("synthetic-images", "quick", [SCRIPTS + "run_synthetic.py", "data"], ["data/synthetic/**/*.png", "data/synthetic/manifest.csv"],
         "the 68 synthetic images", 0.1, kernel=True),
    Step("matlab-files", "quick", [SCRIPTS + "export_matlab.py"], ["models/*.mat", "matlab/tests/golden/*.mat"],
         "the models for MATLAB and the reference values of its tests", 0.1),
    _exp("test-images", "testimages", "quick", ["test_images", "test_images_summary"], "six methods on the 16 test images, x2 and x3", 0.6, ()),
    Step("poisson-checks", "quick", [SCRIPTS + "run_poisson.py", "scenarios"],
         ["results/poisson/scenarios.csv", "results/poisson/scenario_summary.csv"], "146 closed-form checks of the Poisson family", 0.2),
    _exp("benchmarks", "main", "standard", ["main_results_x2", "main_results_x3", "main_results", "main_summary"],
         "the main tables: Set5, Set14, B100, U100, x2 and x3, two degradations", 16, BENCH),
    _exp("noise", "noise", "standard", ["noise_results", "noise", "post_filter"], "compound-Poisson noise and the post-filter", 3.4, BENCH[:2]),
    _exp("noise-bank", "noisebank", "standard", ["noise_bank"], "noise removal with the learned bank and with its tight frame", 4.6, BENCH[:2]),
    _exp("self-validation", "selfval", "standard", ["self_validation"], "gains across scales on Set14 and B100", 2.2, BENCH[1:3]),
    Step("poisson-noise", "standard", [SCRIPTS + "run_poisson.py", "noise"],
         ["results/poisson/noise_family.csv", "results/poisson/noise_family_summary.csv"], "six noise models through the up-scaling", 2.6, BENCH[:2]),
    _exp("ablation", "ablation", "full", ["ablation_results", "ablation"], "12 variants of the method", 15, ("T91",) + BENCH[1:3]),
    _exp("bank-size", "gallery", "full", ["gallery_size_results", "gallery_size"], "1 to 91 training images", 45, ("T91",) + BENCH[:2]),
    _exp("gibbs-budget", "budget", "full", ["gibbs_budget"], "10 to 8000 sweeps per pair, three seeds", 53, ("T91",) + BENCH[:2]),
    _exp("prior", "prior", "full", ["prior_vs_bank_size"], "priors of the filter against the size of the bank", 20, ("T91",) + BENCH[:2]),
    Step("poisson-filter", "full", [SCRIPTS + "run_poisson.py", "filter", "--jobs", "1"], ["results/poisson/durations_filter.csv"],
         "step laws in the filter learning", 36, ("T91",) + BENCH[:2]),
    *(Step(f"train-{d}-x{s}", "full", [SCRIPTS + "train_models.py", "--scales", f"{s}", "--degradations", d, "--out", f"models_new/{d}_x{s}"],
           [f"models/hdpcpp_{d}_x{s}.npz", f"models/filter_learning_{d}_x{s}.npz"],
           f"the trained model x{s}, {d} degradation: 28 T91 images, 8000 Gibbs sweeps per pair", 11, ("T91",), folder=f"models_new/{d}_x{s}")
      for s in (2, 3) for d in ("ideal", "bicubic")),
    Step("train-synthetic", "full", [SCRIPTS + "run_synthetic.py", "train", "--jobs", "1"], ["models/hdpcpp_syn_*.npz"],
         "four models from synthetic images, four from T91 with the exact updates", 20, ("T91",), kernel=True),
    Step("transfer", "full", [SCRIPTS + "run_synthetic.py", "transfer", "--jobs", "1"], ["results/synthetic/e10_transfer_to_real_images.csv"],
         "E10: the models from synthetic images on photographs", 8.1, ("T91",) + BENCH[:3], ("train-synthetic",), True),
    _syn("e00", "standard", "e00_covariance", "E0: covariances of the random fields", 0.9),
    _syn("e01-limit", "standard", "e01_poisson_limit", "E1: Poisson limit", 0.1),
    _syn("e01-decompounding", "standard", "e01_decompounding", "E1: decompounding", 0.1),
    _syn("e01-tails", "standard", "e01_tails", "E1: tail probabilities", 0.1),
    _syn("e01-normal", "standard", "e01_normal_limit", "E1: normal limit", 0.1),
    _syn("e01-haar", "standard", "e01_haar_coefficients", "E1: Haar coefficients", 0.1),
    _syn("e02-variance", "standard", "e02_stabilised_variance", "E2: variance after the matched transform", 0.1),
    _syn("e02-flat", "standard", "e02_offset_from_flat_field", "E2: the offset from one flat field", 1.7),
    _syn("e02-denoising", "standard", "e02_low_count_denoising", "E2: denoising at low light", 2.6),
    _syn("e03-geweke", "full", "e03_geweke", "E3: Geweke's test", 3.1),
    _syn("e03-exact", "full", "e03_exact_posterior", "E3: sampler against exact posteriors", 19),
    _syn("e03-restart", "full", "e03_restart_test", "E3: independent runs", 7),
    _syn("e03-truncation", "full", "e03_truncation", "E3: truncation of the Dirichlet process", 1.1),
    _syn("e03-atoms", "full", "e03_atoms_real", "E3: number of atoms", 11, ("T91",)),
    _syn("e03-speed", "full", "e03_speed", "E3: speed of one sweep (times, not compared)", 0.3),
    _syn("e03-filters", "full", "e03_filters_real", "E3: filters with both concentration updates", 4.8, ("T91",)),
    _syn("e04-detection", "standard", "e04_detection", "E4: detection of a boundary", 0.1),
    _syn("e04-posterior", "full", "e04_posterior_boundary", "E4: exact posterior of a boundary", 11),
    _syn("e04-filters", "standard", "e04_filter_boundaries_real", "E4: boundaries of the learned filters", 0.1),
    _syn("e04-twin", "full", "e04_prior_against_gaussian_twin", "E4: the prior against its Gaussian twin", 5.1),
    _syn("e05-durations", "full", "e05_step_laws", "E5: step laws on synthetic segmentations", 13),
    _syn("e05-information", "standard", "e05_step_information", "E5: information of one step", 0.1),
    _syn("e05-marginal", "standard", "e05_marginal_step", "E5: marginal law of a step", 0.1),
    _syn("e06-risk", "standard", "e06_exact_risk", "E6: exact against measured risk", 1),
    _syn("e06-filters", "standard", "e06_optimal_filters", "E6: optimal filters of image laws on T91", 0.1, ("T91",)),
    _syn("e06-spectrum", "standard", "e06_t91_spectrum_real", "E6: spectrum of T91", 0.1, ("T91",)),
    _syn("e07-learning", "full", "e07_learning_curves", "E7: learning curves", 18),
    _syn("e07-theory", "full", "e07_learning_rates", "E7: rates of the learning curves", 2.5),
    _syn("e07-weights", "full", "e07_pair_weights_real", "E7: weights of the training pairs", 2.4, ("T91",) + BENCH[:2]),
    _syn("e07-gallery", "full", "e07_gallery_rate_real", "E7: learning curves on T91", 14, ("T91",)),
    _syn("e08", "standard", "e08_gaussian_twins", "E8: edges against Gaussian twins", 0.7),
    _syn("e09-estimation", "standard", "e09_noise_estimation", "E9: noise estimated from one image", 1.1),
    _syn("e09-blind", "standard", "e09_blind_upscaling", "E9: blind noise removal", 2.7, BENCH[:2]),
    _syn("e10-benchmark", "standard", "e10_benchmark", "E10: benchmark on synthetic images", 1),
    _syn("e11-synthetic", "standard", "e11_self_validation", "E11: self-validation of blurred images", 1.5),
    _syn("e11-real", "standard", "e11_self_validation_real", "E11: self-validation on the image banks", 19, BENCH),
    Step("figures", "full", [SCRIPTS + "make_figures.py"], ["docs/figures/fig*.png", "docs/diagrams/hdpcpp_graphical_model.png"],
         "figures of chapters 1 to 5", 0.2, timing=("docs/figures/fig17_runtime.png",)),
    Step("animation", "full", [SCRIPTS + "make_animation.py"], ["docs/figures/learning.gif", "docs/figures/uses.png", "docs/figures/social_preview.png"],
         "the pictures at the top of the README", 0.2),
    Step("figures-poisson", "full", [SCRIPTS + "figures_poisson.py"], ["docs/figures/poisson/*.png"], "figures of chapter 10", 0.5),
    Step("figures-synthetic", "full", [SCRIPTS + "figures_synthetic.py"], ["docs/figures/synthetic/*.png"], "figures of chapters 11 and 12", 0.3),
]
FIRST = ("tables", "synthetic-images", "matlab-files")          # before a step deletes a result or a model that these read
FIGURES = ("figures", "figures-poisson", "figures-synthetic", "animation")          # last: drawn from the new results


# --------------------------------------------------------------------------------- comparing files
@dataclass
class Result:
    file: str
    status: str                                   # identical, equal, DIFFERENT, missing, times
    values: int = 0                               # numbers compared (tables and models; images count as files)
    moved: int = 0                                # numbers whose text differs
    worst: str = ""                               # the largest deviation, in units of the tolerance, and where
    ratio: float = 0.0


def _tolerance(column: str) -> tuple[float, float]:
    return next((a, r) for pattern, a, r in TOLERANCE if pattern.search(column))


def compare_csv(new: Path, ref: Path, name: str) -> Result:
    """Row by row and column by column; every number in a cell, also inside a list or a text, within the tolerance."""
    with open(ref, newline="", encoding="utf-8") as f:
        a = list(csv.DictReader(f))
    with open(new, newline="", encoding="utf-8") as f:
        b = list(csv.DictReader(f))
    out = Result(name, "identical")
    if len(a) != len(b) or (a and set(a[0]) != set(b[0])):
        return Result(name, "DIFFERENT", worst=f"{len(b)} rows with {len(b[0]) if b else 0} columns instead of {len(a)} with {len(a[0]) if a else 0}")
    for i, (x, y) in enumerate(zip(a, b), 2):
        for col, u in x.items():
            v = y[col]
            if TIMES.search(col):
                continue
            numbers, frame = NUMBER.findall(u), NUMBER.sub("#", u)
            if not frame.replace("#", "").strip():               # a number or a list of numbers, not a name such as "Set14"
                out.values += len(numbers)
            if u == v:
                continue
            if NUMBER.sub("#", v) != frame:
                return Result(name, "DIFFERENT", out.values, out.moved + 1, f"line {i}, {col}: {v!r} instead of {u!r}", float("inf"))
            atol, rtol = _tolerance(col)
            for p, q in zip(map(float, numbers), map(float, NUMBER.findall(v))):
                if p == q or (p != p and q != q):
                    continue
                out.moved += 1
                r = abs(p - q) / (atol + rtol * max(abs(p), abs(q))) if math.isfinite(p) and math.isfinite(q) else math.inf
                if r > out.ratio:
                    out.ratio, out.worst = r, f"line {i}, {col}: {q:g} instead of {p:g}"
    if out.moved:
        out.status = "equal" if out.ratio <= 1 else "DIFFERENT"
    return out


def _without_times(v):
    if isinstance(v, dict):
        return {k: _without_times(x) for k, x in v.items() if not TIMES.search(k)}
    return v


def _arrays(path: Path) -> dict:
    if path.suffix == ".mat":
        from scipy.io import loadmat
        return {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
    import numpy as np
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def compare_arrays(new: Path, ref: Path, name: str) -> Result:
    """Array by array (.npz, .mat); the times inside the description of a model are left out."""
    import numpy as np
    a, b = _arrays(ref), _arrays(new)
    out = Result(name, "identical")
    if set(a) != set(b):
        return Result(name, "DIFFERENT", worst=f"missing arrays {sorted(set(a) - set(b))}, new arrays {sorted(set(b) - set(a))}")
    for k in a:
        x, y = a[k], b[k]
        if x.dtype.kind in "US":
            u, v = ("".join(np.ravel(t).tolist()) for t in (x, y))
            if u != v and (k != "meta" or _without_times(json.loads(u)) != _without_times(json.loads(v))):
                return Result(name, "DIFFERENT", out.values, out.moved, f"{k}: {v[:80]!r} instead of {u[:80]!r}", float("inf"))
            continue
        out.values += x.size
        if x.shape != y.shape:
            return Result(name, "DIFFERENT", out.values, out.moved, f"{k}: shape {y.shape} instead of {x.shape}", float("inf"))
        p, q = x.astype(float), y.astype(float)
        other = ~((p == q) | (np.isnan(p) & np.isnan(q)))
        if other.any():
            p, q = p[other], q[other]
            out.moved += p.size
            finite = np.isfinite(p) & np.isfinite(q)
            d = float(np.abs(p - q).max()) if finite.all() else math.inf
            r = d / (ARRAY_RELATIVE * max(float(np.abs(x[np.isfinite(x)]).max(initial=0.0)), 1e-300))
            if r > out.ratio:
                out.ratio, out.worst = r, f"{k}: largest difference {d:.2g}"
    if out.moved:
        out.status = "equal" if out.ratio <= 1 else "DIFFERENT"
    return out


def _frames(path: Path):
    import numpy as np
    from PIL import Image, ImageSequence
    with Image.open(path) as im:
        return np.concatenate([np.asarray(f.convert("RGB"), dtype=np.int16) for f in ImageSequence.Iterator(im)])


def compare_images(new: Path, ref: Path, name: str) -> Result:
    """Data images pixel by pixel; drawings (.png, .gif) by their mean absolute difference."""
    import numpy as np
    x, y = _frames(ref), _frames(new)
    if x.shape != y.shape:
        return Result(name, "DIFFERENT", worst=f"{y.shape[1]} x {y.shape[0]} pixels instead of {x.shape[1]} x {x.shape[0]}", ratio=float("inf"))
    d = np.abs(x - y)
    if not d.any():
        return Result(name, "identical")
    drawing = name.startswith("docs/")
    r = float(d.mean() / FIGURE_GREY) if drawing else float("inf")
    return Result(name, "equal" if r <= 1 else "DIFFERENT",
                  worst=f"mean difference {d.mean():.3g} grey levels, largest {d.max()}, {100 * np.mean(d.any(-1)):.2f} % of the pixels", ratio=r)


def compare(new: Path, ref: Path, name: str, timing: bool = False) -> Result:
    if not new.is_file():
        return Result(name, "missing", worst="the step did not make this file", ratio=float("inf"))
    if timing:
        return Result(name, "times")
    return {".csv": compare_csv, ".npz": compare_arrays, ".mat": compare_arrays, ".png": compare_images, ".gif": compare_images}[ref.suffix](new, ref, name)


def matching(pattern: str) -> list[str]:
    """The published files with this name or pattern."""
    return sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern) if p.is_file())


def published(step: Step) -> list[str]:
    """The published files that the step makes."""
    return sorted({f for m in step.makes for f in matching(m)})


# --------------------------------------------------------------------------------- environment
def pinned() -> dict[str, str]:
    """{package: version} of requirements-lock.txt."""
    lock = ROOT / "requirements-lock.txt"
    return dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)", lock.read_text(), re.M)) if lock.is_file() else {}


def environment() -> dict:
    packages = {}
    for p in ("numpy", "scipy", "pillow", "matplotlib"):
        try:
            packages[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            packages[p] = None
    cc = next((c for c in (os.environ.get("CC"), "cc", "gcc", "clang") if c and shutil.which(c)), None)
    git = shutil.which("git") and (ROOT / ".git").exists()
    run = lambda *c: subprocess.run(c, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"python": platform.python_version(), **packages, "system": platform.platform(), "processor": platform.machine(),
            "cores": os.cpu_count(), "compiler": run(cc, "--version").splitlines()[0] if cc else None,
            "commit": run("git", "rev-parse", "--short=12", "HEAD") if git else None,
            "changed_files": len([s for s in run("git", "status", "--porcelain", "--untracked-files=no").splitlines() if s]) if git else None}


def unpinned(env: dict) -> list[str]:
    """Packages whose version differs from the pinned one."""
    pin = pinned()
    return [f"{p} {env[p]} instead of {pin[p]}" for p in ("numpy", "scipy", "pillow", "matplotlib") if p in pin and env.get(p) != pin[p]]


# --------------------------------------------------------------------------------- running the steps
@dataclass
class Run:
    step: Step
    process: subprocess.Popen | None = None
    started: float = 0.0
    seconds: float = 0.0
    exit: int | None = None
    skipped: str = ""
    results: list = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.skipped:
            return "skipped"
        if self.exit:
            return "FAILED"
        order = ("missing", "DIFFERENT", "equal", "identical", "times")
        found = [r.status for r in self.results]
        return next((s for s in order if s in found), "identical")


def make_copy(work: Path) -> None:
    """The files of the repository in ``work`` (without fetched images, caches and version control)."""
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True) \
        if shutil.which("git") and (ROOT / ".git").exists() else None
    if listed is not None and listed.returncode == 0:
        files = [f for f in listed.stdout.splitlines() if (ROOT / f).is_file()]
    else:
        skip = {".git", "external", "cache", "__pycache__", "build", ".pytest_cache", work.name}
        files = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() and not skip & set(p.relative_to(ROOT).parts)]
    for f in files:
        dst = work / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)


def launch(run: Run, work: Path, external: Path) -> None:
    for f in published(run.step):
        run.step.made(work, f).unlink(missing_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8",
               PYTHONUNBUFFERED="1", DWT_HDPCPP_DATA=str(external))
    env.pop("PYTHONPATH", None)
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    with open(logs / f"{run.step.name}.out", "w") as out, open(logs / f"{run.step.name}.err", "w") as err:
        run.process = subprocess.Popen([sys.executable, *run.step.command], cwd=work, env=env, stdout=out, stderr=err)
    run.started = time.time()


def finish(run: Run, work: Path) -> None:
    run.exit, run.seconds = run.process.returncode, time.time() - run.started
    if run.exit == 0:
        run.results = [compare(run.step.made(work, f), ROOT / f, f, f in run.step.timing) for f in published(run.step)]
        for f in (f for f in run.step.timing if f.endswith(".csv")):          # a figure that shows times is drawn with the published ones
            os.replace(work / f, work / f.replace(".csv", "_here.csv"))
            shutil.copy2(ROOT / f, work / f)
    mark = {"identical": "ok", "equal": "ok", "times": "ok"}.get(run.status, "!!")
    print(f"  {mark}  {run.step.name:18s} {describe(run):62s} {run.seconds / 60:6.1f} min", flush=True)
    for r in run.results:
        if r.status in ("DIFFERENT", "missing"):
            print(f"        {r.file}: {r.worst}" + (f" ({r.ratio:.3g} times the tolerance)" if 1 < r.ratio < float("inf") else ""), flush=True)
    if run.exit:
        tail = (work / "logs" / f"{run.step.name}.err").read_text(errors="replace").strip().splitlines()[-4:]
        print("\n".join("        " + t for t in tail), flush=True)


def describe(run: Run) -> str:
    if run.skipped:
        return f"skipped: {run.skipped}"
    if run.exit:
        return f"FAILED with exit status {run.exit}, see logs/{run.step.name}.err"
    if not run.results:
        return "the documents agree with the results"
    return summary(run.results, run.status)


def summary(results: list[Result], status: str) -> str:
    n, v, m = len(results), sum(r.values for r in results), sum(r.moved for r in results)
    text = f"{n} file{'s' * (n > 1)}" + (f", {v:,} values" if v else "") + f": {status}"
    if status in ("equal", "DIFFERENT") and m:
        text += f" ({m:,} differ" + (" in rounding)" if status == "equal" else ")")
    return text


def execute(steps: list[Step], work: Path, external: Path, jobs: int, have: dict[str, bool], compiler: bool) -> list[Run]:
    """Run the steps, at most ``jobs`` at a time, the longest first."""
    runs = {s.name: Run(s) for s in steps}
    for r in runs.values():
        lack = [b for b in r.step.needs if not have.get(b)]
        if lack:
            r.skipped = f"needs {', '.join(lack)} (python reproduce.py --level standard fetches them)"
        elif r.step.kernel and not compiler:
            r.skipped = "needs a working C compiler (cc, gcc or clang)"
    waiting = sorted((r for r in runs.values() if not r.skipped), key=lambda r: -r.step.minutes)
    active: list[Run] = []
    while waiting or active:
        for r in list(waiting):
            if len(active) >= jobs:
                break
            name = r.step.name
            first = FIRST[:FIRST.index(name)] if name in FIRST else FIRST
            before = [q for q in runs.values() if q.step.name in (*first, *r.step.after) or name in FIGURES and q.step.name not in FIGURES]
            if any(b.skipped or b.exit for b in before if b.step.name != "tables"):
                r.skipped = "a step before it did not run"
                waiting.remove(r)
            elif all(b.exit is not None for b in before):
                launch(r, work, external)
                active.append(r)
                waiting.remove(r)
        time.sleep(0.2)
        for r in list(active):
            if r.process.poll() is not None:
                active.remove(r)
                finish(r, work)
    for r in runs.values():
        if r.skipped:
            print(f"  --  {r.step.name:18s} skipped: {r.skipped}")
    return list(runs.values())


# --------------------------------------------------------------------------------- report
def rows(run: Run) -> list[tuple[str, int, str]]:
    """(file, values, result) for the report: a line per file, a line per pattern where a step makes many images."""
    if not run.results:
        return [("", 0, {"skipped": "skipped", "FAILED": "FAILED"}.get(run.status, "the documents agree with the results"))]
    found, out = {r.file: r for r in run.results}, []
    for m in run.step.makes:
        mine = [found.pop(f) for f in matching(m) if f in found]
        if len(mine) > 3:
            bad = [r for r in mine if r.status != "identical"]
            out.append((f"`{m}`", sum(r.values for r in mine), f"{len(mine) - len(bad)} of {len(mine)} files identical"))
            mine = bad
        for r in mine:
            detail = f" ({r.worst})" if r.worst and (r.ratio > 0.01 or r.status in ("DIFFERENT", "missing")) else ""
            out.append((f"`{r.file}`", r.values, {"times": "times, not compared"}.get(r.status, r.status) + detail))
    return out


def report(runs: list[Run], env: dict, level: str, seconds: float, work: Path) -> str:
    files = [r for run in runs for r in run.results]
    count = {s: sum(r.status == s for r in files) for s in ("identical", "equal", "DIFFERENT", "missing", "times")}
    failed, skipped = [r.step.name for r in runs if r.exit], [r.step.name for r in runs if r.skipped]
    versions = ", ".join(f"{p} {env[p]}" for p in ("numpy", "scipy", "pillow", "matplotlib"))
    lines = ["# Reproduction report", "",
             f"* **{count['identical']} of {len(files) - count['times']} compared files are identical**, {count['equal']} equal up to rounding, "
             f"{count['DIFFERENT'] + count['missing']} different; {sum(r.values for r in files):,} values compared.",
             f"* Level `{level}`, {len(runs)} steps, {seconds / 60:.0f} minutes, {time.strftime('%Y-%m-%d')}."
             + (f" Failed: {', '.join(failed)}." if failed else "") + (f" Skipped: {', '.join(skipped)}." if skipped else ""),
             f"* Commit {env['commit'] or 'unknown'}" + (f" with {env['changed_files']} changed files" if env["changed_files"] else "") + ".",
             f"* Python {env['python']}, {versions}; {env['compiler'] or 'no C compiler'}; {env['system']}, {env['cores']} cores.",
             f"* Pinned versions (`requirements-lock.txt`): {'the same' if not unpinned(env) else '; '.join(unpinned(env))}.", "",
             "| Step | What it makes | File | Values | Result | Minutes |", "|---|---|---|---|---|---|"]
    for run in runs:
        for i, (file, values, result) in enumerate(rows(run)):
            first = (run.step.name, run.step.what, f"{run.seconds / 60:.1f}" if not run.skipped else "") if i == 0 else ("", "", "")
            lines.append(f"| {first[0]} | {first[1]} | {file} | {f'{values:,}' if values else ''} | {result} | {first[2]} |")
    text = "\n".join(lines) + "\n"
    (work / "REPORT.md").write_text(text, encoding="utf-8")
    (work / "report.json").write_text(json.dumps({
        "level": level, "environment": env, "seconds": seconds, "files": count, "failed": failed, "skipped": skipped,
        "steps": [{"step": r.step.name, "status": r.status, "seconds": r.seconds, "results": [vars(q) for q in r.results]} for r in runs]}, indent=1))
    return text


def combine(files: list[str]) -> str:
    """The reports of several machines (report.json) side by side, a column for each; NAME=report.json names the column."""
    split = [str(f).rpartition("=") for f in files]
    reports = [json.loads(Path(f).read_text(encoding="utf-8")) for _, _, f in split]
    env = [r["environment"] for r in reports]
    cpu = {"x86_64": "x86-64", "AMD64": "x86-64", "aarch64": "ARM", "arm64": "ARM"}
    names = [n or f"{e['system'].split('-')[0]} {cpu.get(e['processor'], e['processor'])}" for (n, _, _), e in zip(split, env)]
    found = [{q["file"]: Result(**q) for s in r["steps"] for q in s["results"]} for r in reports]
    done = [{s["step"]: s["status"] for s in r["steps"]} for r in reports]
    order = ("identical", "equal", "DIFFERENT", "missing")

    def cell(results: list[Result]) -> str:
        if not results:
            return "not run"
        if results[0].status == "times":
            return "times, not compared"
        words, worst = [], max((r.ratio for r in results if r.status == "equal"), default=0.0)
        for s in order:
            n = sum(r.status == s for r in results)
            if n:
                words.append((f"{n} " if len(results) > 1 else "") + s + (f" ({100 * worst:.0f} % of the tolerance)" if s == "equal" and worst >= 0.01 else ""))
        return ", ".join(words)

    def line(*cells) -> str:
        return "| " + " | ".join(str(c) for c in cells) + " |"

    compared = [[q for q in f.values() if q.status != "times"] for f in found]
    versions = [f"Python {e['python']}, " + ", ".join(f"{p} {e[p]}" for p in ("numpy", "scipy", "pillow", "matplotlib")) for e in env]
    lines = [line("", *names), line("---", *["---"] * len(names))]
    lines += [line(s, *(sum(q.status == s for q in f) for f in compared)) for s in order if s != "missing" or any(q.status == s for f in compared for q in f)]
    lines += [line("largest deviation of an equal file", *(f"{100 * max((q.ratio for q in f if q.status == 'equal'), default=0.0):.0f} % of its tolerance" for f in compared)),
              line("numbers compared", *(f"{sum(q.values for q in f):,}" for f in compared)),
              line("system", *(e["system"] for e in env)), line("C compiler", *(e["compiler"] or "none" for e in env))]
    lines += [line("versions", *versions)] if len(set(versions)) > 1 else []
    lines += [line("cores", *(e["cores"] for e in env)), line("minutes", *(f"{r['seconds'] / 60:.0f}" for r in reports)), ""]
    lines += [f"All with {versions[0]}.", ""] if len(set(versions)) == 1 else []
    lines += [line("Step", "File", "Numbers", *names), line("---", "---", "---", *["---"] * len(names))]
    for step in (s for s in STEPS if any(s.name in d for d in done)):
        if not step.makes:
            lines.append(line(f"`{step.name}`", step.what, "", *({"identical": "yes"}.get(d.get(step.name), d.get(step.name, "not run")) for d in done)))
        left = set(published(step))
        for i, m in enumerate(step.makes):
            mine = [f for f in matching(m) if f in left]
            left -= set(mine)
            values = max((sum(f[n].values for n in mine if n in f) for f in found), default=0)
            lines.append(line(f"`{step.name}`" if i == 0 else "", f"`{m}`" + (f", {len(mine)} files" if len(mine) > 1 else ""), f"{values:,}" if values else "",
                              *(cell([f[n] for n in mine if n in f and (f[n].status != "times" or len(mine) == 1)]) for f in found)))
    return "\n".join(lines) + "\n"


def select(args) -> list[Step]:
    names = {s.name: s for s in STEPS}
    if args.steps:
        unknown = [n for n in args.steps if n not in names]
        if unknown:
            raise SystemExit(f"unknown step {', '.join(unknown)}; python reproduce.py --list shows them")
        return [names[n] for n in args.steps]
    top = LEVELS.index(args.level)
    return [s for s in STEPS if LEVELS.index(s.level) <= top]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", help="only these steps")
    ap.add_argument("--level", choices=LEVELS, default="quick")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="steps at a time (default: the number of cores)")
    ap.add_argument("--work", type=Path, default=ROOT / "reproduced", help="folder of the copy (default: reproduced/)")
    ap.add_argument("--no-fetch", action="store_true", help="do not download image banks; steps without theirs are skipped")
    ap.add_argument("--list", action="store_true", help="list the steps and stop")
    ap.add_argument("--combine", nargs="+", metavar="report.json",
                    help="print one table from the reports of several machines and stop; NAME=report.json names the column")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.combine:
        print(combine(args.combine), end="")
        return 0
    if args.list:
        for level in LEVELS:
            mine = [s for s in STEPS if s.level == level]
            print(f"{level} ({len(mine)} steps, {sum(s.minutes for s in mine):.0f} core minutes" + (", with those above)" if level != "quick" else ")"))
            for s in mine:
                print(f"  {s.name:18s} {s.minutes:5.1f} min  {s.what}" + (f"  [{', '.join(s.needs)}]" if s.needs else ""))
        return 0
    sys.path.insert(0, str(ROOT / "python"))
    try:
        from dwt_hdpcpp import fetch, native
    except ImportError as e:
        raise SystemExit(f"{e}\ninstall the pinned environment first: python -m pip install -r requirements-lock.txt")
    steps, env, t0 = select(args), environment(), time.time()
    level = "chosen steps" if args.steps else args.level
    print(f"{level}: {len(steps)} steps, about {sum(s.minutes for s in steps):.0f} core minutes, {args.jobs} at a time")
    print(f"Python {env['python']}, " + ", ".join(f"{p} {env[p]}" for p in ("numpy", "scipy", "pillow", "matplotlib")) + f"; {env['compiler'] or 'no C compiler'}")
    if unpinned(env):
        print("not the pinned versions (" + "; ".join(unpinned(env)) + "): rounding may differ, and NumPy may draw other random numbers")
    banks = [b for b in fetch.BANKS if any(b in s.needs for s in steps)]
    if banks and not args.no_fetch and fetch.main(banks) != 0:
        print("the steps without their image banks are skipped")
    have = {b: fetch.available(b) for b in banks}
    work = args.work.resolve()
    if work == ROOT or ROOT in work.parents and work.parent != ROOT:
        raise SystemExit("--work must be a folder of its own")
    if work.exists():
        if not (work / "reproduce.py").is_file() and any(work.iterdir()):
            raise SystemExit(f"{work} is not empty and not a copy of the repository")
        for p in work.iterdir():                                 # the folder itself stays: it can be a volume of a container
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    make_copy(work)
    print(f"copy in {work}")
    runs = execute(steps, work, fetch.EXTERNAL.resolve(), max(args.jobs, 1), have, native.available())
    text = report(runs, env, level, time.time() - t0, work)
    print("\n" + "\n".join(text.splitlines()[2:4]))
    print(f"report: {work / 'REPORT.md'}")
    return 1 if any(r.status in ("DIFFERENT", "missing", "FAILED") for r in runs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
