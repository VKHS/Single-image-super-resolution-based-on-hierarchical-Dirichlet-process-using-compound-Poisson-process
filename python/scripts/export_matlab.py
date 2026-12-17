"""Export the bundled models to MATLAB (.mat) and write the golden vectors of the MATLAB parity tests.

    python python/scripts/export_matlab.py

* models/hdpcpp_<deg>_x<s>.npz -> models/hdpcpp_<deg>_x<s>.mat (read by matlab/core/hc_load_model.m)
* matlab/tests/golden/*.mat - inputs and Python outputs of every deterministic stage
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdpcpp import Model, dwt  # noqa: E402
from dwt_hdpcpp.datasets import example_image, lr_hr  # noqa: E402
from dwt_hdpcpp.degradation import bicubic_degrade, ideal_degrade, ideal_upsample  # noqa: E402
from dwt_hdpcpp.filter_learning import lm_fit  # noqa: E402
from dwt_hdpcpp.filters import FilterSpec, daub8_start, modulated_bank, two_state_seed  # noqa: E402
from dwt_hdpcpp.hdpcpp import HDPCPP, HDPCPPConfig  # noqa: E402
from dwt_hdpcpp.interscale import fit_detail_targets, patches  # noqa: E402
from dwt_hdpcpp.metrics import psnr, ssim  # noqa: E402
from dwt_hdpcpp.resize import imresize  # noqa: E402

GOLD = ROOT / "matlab" / "tests" / "golden"


def export_models() -> list[Path]:
    out = []
    for p in sorted((ROOT / "models").glob("hdpcpp_*_x*.npz")):
        d = dict(np.load(p, allow_pickle=False))
        d["meta"] = str(d["meta"])
        savemat(p.with_suffix(".mat"), d, do_compression=True)
        out.append(p.with_suffix(".mat"))
    return out


def golden() -> None:
    GOLD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    # filters
    g = {}
    for s in (2, 3):
        spec = FilterSpec.for_scale(s)
        c = daub8_start(spec)
        g[f"D{s}"] = spec.D
        g[f"start{s}"] = c
        g[f"h{s}"] = spec.half_to_full(c)
        g[f"seed{s}"] = two_state_seed(spec) + 1
        g[f"free{s}"] = spec.free + 1
        g[f"bank{s}"] = np.stack(modulated_bank(spec.half_to_full(c), s))
    savemat(GOLD / "golden_filters.mat", g)
    # dwt, wzp, least-squares targets
    g = {}
    for s in (2, 3):
        spec = FilterSpec.for_scale(s)
        h = spec.half_to_full(daub8_start(spec))
        bank = modulated_bank(h, s)
        X = rng.uniform(0, 255, (6 * s, 8 * s))
        b = dwt.dwt2(X, bank, s)
        g[f"X{s}"] = X
        g[f"bands{s}"] = np.stack([b[(i, j)] for i in range(s) for j in range(s)])
        g[f"wzp{s}"] = dwt.wzp(X, h, s)
        R = rng.standard_normal((4 * s * s, 5 * s * s))
        T = fit_detail_targets(R, bank, s, 20)
        g[f"R{s}"] = R
        g[f"T{s}"] = np.stack([T[k] for k in dwt.detail_keys(s)])
    savemat(GOLD / "golden_dwt.mat", g)
    # degradations and metrics
    Y = example_image("camera")[100:172, 200:290]
    g = {"Y": Y, "ideal2": ideal_degrade(Y, 2), "ideal3": ideal_degrade(Y, 3),
         "bicubic2": bicubic_degrade(Y, 2), "bicubic3": bicubic_degrade(Y, 3),
         "up2": ideal_upsample(ideal_degrade(Y, 2), 2), "resize_bicubic": imresize(Y[:20, :30], 2.0, "bicubic"),
         "resize_lanczos3": imresize(Y[:20, :30], 2.0, "lanczos3")}
    Z = Y + rng.normal(0, 8, Y.shape)
    g.update({"Z": Z, "psnr": psnr(Y, Z, 2), "ssim": ssim(Y, Z, 2), "patches": patches(Y[:9, :11], 5)})
    savemat(GOLD / "golden_degradation.mat", g)
    # HDP-CPP messages for a fixed state
    for dur in ("poisson", "geometric", "negbin"):
        m = HDPCPP(HDPCPPConfig(K=4, duration=dur), np.random.default_rng(3))
        s_ = m.state
        s_.pi0 = rng.dirichlet(np.ones(4))
        s_.pibar = rng.dirichlet(np.ones(4), size=4)
        s_.lam = rng.uniform(0.2, 3.0, 4)
        ell = rng.normal(0, 1, (7, 4))
        g = {"pi0": s_.pi0, "pibar": s_.pibar, "lam": s_.lam, "ell": ell}
        if dur == "negbin":                       # shapes 1 (geometric) .. 30 (near Poisson)
            s_.r = np.array([1.0, 2.5, 7.0, 30.0])
            g["r"] = s_.r
        _, logp, logS, Bstar, B = m.backward(ell)
        g.update({"logp": logp, "logS": logS, "Bstar": Bstar, "B": B})
        savemat(GOLD / f"golden_hdpcpp_{dur}.mat", g)
    # LM fit of one pair
    spec = FilterSpec.for_scale(2)
    X, Y2 = lr_hr(example_image("coffee")[50:114, 100:180], 2, "bicubic")
    c, E, cov = lm_fit(X, Y2, spec, daub8_start(spec), 6)
    savemat(GOLD / "golden_lm.mat", {"X": X, "Y": Y2, "c": c, "E": E, "cov": cov})
    # full pipeline with the bundled models
    for path in sorted((ROOT / "models").glob("hdpcpp_*_x*.npz")):
        model = Model.load(path)
        s = model.scale
        Xl, Yh = lr_hr(example_image("astronaut")[120:120 + 30 * s, 160:160 + 36 * s], s, model.meta["degradation"])
        full = model.upscale(Xl)
        rho = model.last_rho
        ll = model.upscale(Xl, details=False)
        det = model.interscale.predict(Xl)
        savemat(GOLD / f"golden_pipeline_{path.stem}.mat",
                {"X": Xl, "Y": Yh, "full": full, "ll": ll, "rho": rho,
                 "det": np.stack([det[k] for k in dwt.detail_keys(s)])})


def main() -> int:
    for p in export_models():
        print("exported", p.relative_to(ROOT))
    golden()
    print("golden vectors ->", GOLD.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
