"""Native (C) kernel of the HDP-CPP sampler: the sweep of ``hdpcpp.HDPCPP`` for long chains.

The kernel is compiled on first use with the system C compiler (``cc``, ``gcc`` or ``clang``) into
``$DWT_HDPCPP_CACHE`` or ``~/.cache/dwt_hdpcpp``; without a compiler the Python sampler is used.

    from dwt_hdpcpp import native
    native.available()                                  # True when the kernel can be built
    out = native.run(model, stats, sweeps=20000, burn=2000, thin=10, seed=1)
    out["mean"], out["boundary"], out["coassign"]       # posterior summaries over the kept sweeps
    out["paths"], out["scalars"]                        # recorded draws

``FilterLearningConfig(engine="native")`` trains with it.  The kernel draws from its own random-number
generator, so a native chain is a different sample of the same posterior; the two samplers are
compared with each other, with the exact posterior and with the prior (docs/11, Theorem 11; docs/12, E3).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("hdpcpp_kernel.c")
DURATIONS = {"poisson": 0, "geometric": 1, "negbin": 2}
SCALARS = ("n_segments", "n_states", "alpha", "gamma", "loglik")
# no option that changes the arithmetic, and no fused multiply-add, which some processors have and others not
FLAGS = ["-O3", "-fno-math-errno", "-ffp-contract=off", "-shared", "-fPIC"]


def compiler() -> str | None:
    for name in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if name and shutil.which(name):
            return name
    return None


def _cache_dir() -> Path:
    for d in (os.environ.get("DWT_HDPCPP_CACHE"), Path.home() / ".cache" / "dwt_hdpcpp",
              Path(tempfile.gettempdir()) / "dwt_hdpcpp"):
        if not d:
            continue
        try:
            Path(d).mkdir(parents=True, exist_ok=True)
            return Path(d)
        except OSError:
            continue
    raise OSError("no writable cache directory for the native kernel")


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    """Compile (once per source version) and load the kernel."""
    cc = compiler()
    if cc is None:
        raise RuntimeError("no C compiler found (cc, gcc or clang); use the Python sampler")
    tag = hashlib.sha256(SOURCE.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:16]
    lib = _cache_dir() / f"hdpcpp_kernel-{tag}.so"
    if not lib.exists():
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([cc, *FLAGS, str(SOURCE), "-o", str(tmp), "-lm"], check=True)
        os.replace(tmp, lib)
    so = ctypes.CDLL(str(lib))
    for f in ("hc_run", "hc_messages", "hc_prior", "hc_geweke", "hc_restart"):
        getattr(so, f).restype = ctypes.c_int
    return so


def available() -> bool:
    try:
        library()
        return True
    except (RuntimeError, OSError, subprocess.CalledProcessError):
        return False


# ------------------------------------------------------------------------ marshalling
def _d(a):
    return None if a is None else a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i(a):
    return None if a is None else a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _config(cfg, T: int):
    grid = np.asarray(cfg.nb_shape_grid, dtype=np.float64)
    ic = np.array([T, cfg.K, DURATIONS[cfg.duration], int(cfg.nb_learn_shape), grid.size, int(cfg.resample_hyper),
                   int(cfg.exact_hyper)], dtype=np.int32)
    dc = np.array([cfg.m0, cfg.k0, cfg.a0, cfg.b0, cfg.a_lam, cfg.b_lam, cfg.a_alpha, cfg.b_alpha, cfg.a_gamma,
                   cfg.b_gamma], dtype=np.float64)
    return ic, dc, grid


def _pack(s) -> np.ndarray:
    return np.concatenate([s.beta, s.pi0, s.pibar.ravel(), s.mu, s.sig2, s.lam, s.r, [s.alpha, s.gamma]]).astype(np.float64)


def _unpack(v: np.ndarray, s) -> None:
    K = s.beta.size
    s.beta, s.pi0 = v[:K].copy(), v[K:2 * K].copy()
    o = 2 * K + K * K
    s.pibar = v[2 * K:o].reshape(K, K).copy()
    s.mu, s.sig2, s.lam, s.r = (v[o + i * K:o + (i + 1) * K].copy() for i in range(4))
    s.alpha, s.gamma = float(v[o + 4 * K]), float(v[o + 4 * K + 1])


def _state_size(K: int) -> int:
    return 2 * K + K * K + 4 * K + 2


def _records(n: int, T: int):
    return (np.zeros((n, T), dtype=np.int32), np.zeros((n, 4, T)), np.zeros((n, 5)))


def _as_dict(paths, nodes, scal) -> dict:
    out = {} if paths is None else {"paths": paths}
    out.update(mu=nodes[:, 0], sig2=nodes[:, 1], lam=nodes[:, 2], r=nodes[:, 3],
               scalars={k: scal[:, i] for i, k in enumerate(SCALARS)})
    return out


# ------------------------------------------------------------------------ entry points
def run(model, st, sweeps: int, burn: int = 0, thin: int = 0, seed: int | None = None) -> dict:
    """Run ``sweeps`` sweeps of ``model`` (an ``HDPCPP``) on the node statistics and update its state.

    Returns the posterior means over the sweeps after ``burn`` (``mean``, ``sd`` of the node values,
    ``boundary``, ``coassign``) and, with ``thin`` > 0, every thin-th draw (``paths``, ``mu``, ``sig2``,
    ``lam``, ``r`` per node and ``scalars``).
    """
    T = st.T
    ic, dc, grid = _config(model.cfg, T)
    seed = int(model.rng.integers(1 << 62)) if seed is None else int(seed)
    stats = np.ascontiguousarray(np.concatenate([st.n, st.sw, st.swy, st.swyy, st.slogw]), dtype=np.float64)
    v = _pack(model.state)
    acc = np.zeros(3 * T + T * T + 1)
    n = (sweeps - burn + thin - 1) // thin if thin > 0 else 0
    paths, nodes, scal = _records(n, T) if n else (None, None, None)
    rc = library().hc_run(_i(ic), _d(dc), _d(grid), _d(stats), _d(v), ctypes.c_long(sweeps), ctypes.c_long(burn),
                          ctypes.c_long(thin), ctypes.c_uint64(seed), _d(acc), _i(paths), _d(nodes), _d(scal))
    if rc != 0:
        raise RuntimeError(f"native kernel returned {rc}")
    _unpack(v, model.state)
    kept = max(acc[-1], 1.0)
    mean = acc[:T] / kept
    out = {"mean": mean, "sd": np.sqrt(np.maximum(acc[T:2 * T] / kept - mean ** 2, 0.0)),
           "boundary": acc[2 * T:3 * T] / kept, "coassign": acc[3 * T:3 * T + T * T].reshape(T, T) / kept,
           "kept": int(acc[-1])}
    if n:
        out.update(_as_dict(paths, nodes, scal))
    return out


def messages(model, ell: np.ndarray):
    """(logp, logS, Bstar, B) of the current parameters; rows d = 1..T and t = 0..T(-1)."""
    ell = np.ascontiguousarray(ell, dtype=np.float64)
    T, K = ell.shape
    ic, dc, grid = _config(model.cfg, T)
    logp, logS, Bs, B = np.zeros((T, K)), np.zeros((T, K)), np.zeros((T, K)), np.zeros((T + 1, K))
    library().hc_messages(_i(ic), _d(dc), _d(grid), _d(ell), _d(_pack(model.state)), _d(logp), _d(logS), _d(Bs), _d(B))
    return logp, logS, Bs, B


def prior(cfg, T: int, draws: int, seed: int = 0) -> dict:
    """Independent draws of the path and the parameters from the prior."""
    ic, dc, grid = _config(cfg, T)
    v = np.zeros(_state_size(cfg.K))
    v[2 * cfg.K + cfg.K ** 2 + 3 * cfg.K:-2] = cfg.nb_shape
    v[-2:] = cfg.alpha, cfg.gamma
    paths, nodes, scal = _records(draws, T)
    library().hc_prior(_i(ic), _d(dc), _d(grid), _d(v), ctypes.c_long(draws), ctypes.c_uint64(seed), _i(paths),
                       _d(nodes), _d(scal))
    return _as_dict(paths, nodes, scal)


def _joint(entry: str, cfg, nobs, n: int, a: int, b: int, seed: int) -> dict:
    nobs = np.ascontiguousarray(nobs, dtype=np.float64)
    T = nobs.size
    ic, dc, grid = _config(cfg, T)
    v = np.zeros(_state_size(cfg.K))
    v[2 * cfg.K + cfg.K ** 2 + 3 * cfg.K:-2] = cfg.nb_shape
    v[-2:] = cfg.alpha, cfg.gamma
    _, nodes, scal = _records(n, T)
    getattr(library(), entry)(_i(ic), _d(dc), _d(grid), _d(nobs), _d(v), ctypes.c_long(a), ctypes.c_long(b),
                              ctypes.c_uint64(seed), _d(nodes), _d(scal))
    return _as_dict(None, nodes, scal)


def geweke(cfg, nobs: np.ndarray, iters: int, thin: int = 1, seed: int = 0) -> dict:
    """Successive-conditional simulator (Geweke, 2004): data given the parameters, then one sweep.

    With a sweep that leaves the posterior invariant, the recorded parameters follow the prior.
    """
    return _joint("hc_geweke", cfg, nobs, (iters + thin - 1) // thin, iters, thin, seed)


def restart(cfg, nobs: np.ndarray, reps: int, sweeps: int, seed: int = 0) -> dict:
    """``reps`` independent runs: parameters, path and data from the model, then ``sweeps`` sweeps from the truth.

    The truth is a posterior draw given its data, so with an invariant sweep the last draws are independent
    draws from the prior: the comparison has exact p-values, whatever the autocorrelation of the chain.
    """
    return _joint("hc_restart", cfg, nobs, reps, reps, sweeps, seed)
