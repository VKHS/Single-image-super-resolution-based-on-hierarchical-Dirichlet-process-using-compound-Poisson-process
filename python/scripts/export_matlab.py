"""Export the bundled models to MATLAB (.mat) and write the golden vectors of the MATLAB parity tests.

    python python/scripts/export_matlab.py

* models/hdpcpp_<deg>_x<s>.npz -> models/hdpcpp_<deg>_x<s>.mat (read by matlab/core/hc_load_model.m)
* matlab/tests/golden/*.mat - inputs and Python outputs of every deterministic stage
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdpcpp import Model, dwt  # noqa: E402
from dwt_hdpcpp.datasets import example_image, lr_hr  # noqa: E402
from dwt_hdpcpp.degradation import bicubic_degrade, compound_poisson_noise, degrade, ideal_degrade, ideal_upsample  # noqa: E402
from dwt_hdpcpp.denoise import denoise, post_filter  # noqa: E402
from dwt_hdpcpp.filter_learning import lm_fit  # noqa: E402
from dwt_hdpcpp.filters import FilterSpec, daub8_start, modulated_bank, two_state_seed  # noqa: E402
from dwt_hdpcpp.hdpcpp import HDPCPP, HDPCPPConfig, NodeStats  # noqa: E402
from dwt_hdpcpp.interscale import fit_detail_targets, patches  # noqa: E402
from dwt_hdpcpp.metrics import psnr, ssim  # noqa: E402
from dwt_hdpcpp.resize import imresize  # noqa: E402
from dwt_hdpcpp.synthetic.fields import Field, power_spectrum  # noqa: E402
from dwt_hdpcpp.theory import exact, noise, risk, stabilise  # noqa: E402

GOLD = ROOT / "matlab" / "tests" / "golden"


def save(path: Path, content: dict, **options) -> None:
    """``savemat`` with a constant header text in place of the date, so that the same content gives the same file."""
    f = io.BytesIO()
    savemat(f, content, **options)
    text = b"MATLAB 5.0 MAT-file, written by python/scripts/export_matlab.py"
    path.write_bytes(text.ljust(116) + f.getvalue()[116:])


def export_models() -> list[Path]:
    out = []
    for p in sorted((ROOT / "models").glob("hdpcpp_*_x*.npz")):
        d = dict(np.load(p, allow_pickle=False))
        d["meta"] = str(d["meta"])
        save(p.with_suffix(".mat"), d, do_compression=True)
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
    save(GOLD / "golden_filters.mat", g)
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
    save(GOLD / "golden_dwt.mat", g)
    # degradations and metrics
    Y = example_image("camera")[100:172, 200:290]
    g = {"Y": Y, "ideal2": ideal_degrade(Y, 2), "ideal3": ideal_degrade(Y, 3),
         "bicubic2": bicubic_degrade(Y, 2), "bicubic3": bicubic_degrade(Y, 3),
         "up2": ideal_upsample(ideal_degrade(Y, 2), 2), "resize_bicubic": imresize(Y[:20, :30], 2.0, "bicubic"),
         "resize_lanczos3": imresize(Y[:20, :30], 2.0, "lanczos3")}
    Z = Y + rng.normal(0, 8, Y.shape)
    g.update({"Z": Z, "psnr": psnr(Y, Z, 2), "ssim": ssim(Y, Z, 2), "patches": patches(Y[:9, :11], 5)})
    save(GOLD / "golden_degradation.mat", g)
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
        save(GOLD / f"golden_hdpcpp_{dur}.mat", g)
    # LM fit of one pair
    spec = FilterSpec.for_scale(2)
    X, Y2 = lr_hr(example_image("coffee")[50:114, 100:180], 2, "bicubic")
    c, E, cov = lm_fit(X, Y2, spec, daub8_start(spec), 6)
    save(GOLD / "golden_lm.mat", {"X": X, "Y": Y2, "c": c, "E": E, "cov": cov})
    # full pipeline with the bundled models
    for path in sorted((ROOT / "models").glob("hdpcpp_*_x*.npz")):
        model = Model.load(path)
        s = model.scale
        Xl, Yh = lr_hr(example_image("astronaut")[120:120 + 30 * s, 160:160 + 36 * s], s, model.meta["degradation"])
        full = model.upscale(Xl)
        rho = model.last_rho
        ll = model.upscale(Xl, details=False)
        det = model.interscale.predict(Xl)
        save(GOLD / f"golden_pipeline_{path.stem}.mat",
                {"X": Xl, "Y": Yh, "full": full, "ll": ll, "rho": rho,
                 "det": np.stack([det[k] for k in dwt.detail_keys(s)])})
    # gains corrected with a third scale, on an image that is blurred at full resolution
    model = Model.load(ROOT / "models" / "hdpcpp_ideal_x2.npz")
    Xl = degrade(post_filter(example_image("astronaut")[100:196, 140:252], 1.0), 2, "ideal")
    save(GOLD / "golden_three_scales.mat", {"X": Xl, "two": model.validated_gains(Xl), "three": model.validated_gains(Xl, "three-scales"),
                                               "calibrated": model.validated_gains(Xl, "calibrated"), "full": model.upscale(Xl, gains="three-scales")})
    pairs = [lr_hr(example_image(n)[100:164, 100:180], 2, "ideal") for n in ("coffee", "chelsea")]
    save(GOLD / "golden_calibration.mat", {"X1": pairs[0][0], "Y1": pairs[0][1], "X2": pairs[1][0], "Y2": pairs[1][1],
                                              "factor": Model.load(ROOT / "models" / "hdpcpp_ideal_x2.npz").calibrate(pairs)})


def golden_denoise() -> None:
    """The tight frame next to a learned bank, and the noise removal with it."""
    g = {}
    for name in ("bicubic_x2", "ideal_x3"):
        m = Model.load(ROOT / "models" / f"hdpcpp_{name}.npz")
        noisy = compound_poisson_noise(example_image("coffee")[60:123, 90:161], 1.3, 0.0, 2.0, np.random.default_rng(12))
        g.update({f"{name}_tight": np.array(dwt.tight_bank(m.bank, m.scale)), f"{name}_noisy": noisy,
                  f"{name}_clean": denoise(noisy, m.bank, m.scale, 1.3, 2.0)})
    save(GOLD / "golden_denoise.mat", g)


def golden_theory() -> None:
    """Chapter 11: folding, exact risk, sufficient statistics, matched transform, blind noise, exact posterior."""
    rng = np.random.default_rng(1911)
    g = {}
    for s in (2, 3):
        spec = FilterSpec.for_scale(s)
        N1, N2 = 24 * s, 18 * s
        f = risk.folding(N1, s)
        w = f.omega
        c = daub8_start(spec)
        g.update({f"v{s}": f.v + 1, f"sign{s}": f.sign, f"weight{s}": f.weight,
                  f"bicubic{s}": risk.interpolation_amplitude("bicubic", w, s),
                  f"lanczos{s}": risk.interpolation_amplitude("lanczos3", w, s),
                  f"degr{s}": risk.degradation_response("bicubic", w, s),
                  f"filter{s}": risk.interpolation_amplitude((spec, c), w, s)})
        S = 500.0 * power_spectrum((N1, N2), 3.0, 0.1)
        cc = risk.ClassCovariance.diagonal(S, s)
        g[f"S{s}"] = S
        g[f"risk{s}"] = np.array([risk.risk(cc, (spec, c), "ideal"), risk.risk(cc, "bicubic", "bicubic", 9.0)])
        X, Y = lr_hr(example_image("coins")[40:40 + N1, 60:60 + N2], s, "ideal")
        st = risk.pair_statistics(X, Y, spec)
        a, E, cov = risk.least_squares_filter(st, spec)
        g.update({f"X{s}": X, f"Y{s}": Y, f"B{s}": st.B, f"Q{s}": st.Q.reshape(spec.M ** 2, spec.M ** 2, order="F"),
                  f"yy{s}": st.yy, f"a{s}": a, f"E{s}": E, f"cov{s}": cov})
    save(GOLD / "golden_risk.mat", g)
    # compound noise laws: offset, transform, exact expectation, inverse
    g = {}
    x, y = np.array([0.3, 1.0, 4.0, 25.0, 180.0]), np.array([0.0, 0.7, 3.0, 30.0, 210.0])
    for name, law in (("poisson", stabilise.CompoundNoise("poisson", {"alpha": 2.0}, 1.5)),
                      ("exponential", stabilise.CompoundNoise("exponential", {"g": 1.5})),
                      ("gaussian", stabilise.CompoundNoise("gaussian", {"alpha": 1.0, "sd": 0.5}, 2.0)),
                      ("borel", stabilise.CompoundNoise("borel", {"n": 0.3}))):
        t = stabilise.MatchedVST(law)
        D = np.array([0.5, 1.5, 3.0, 9.0, 20.0])
        g.update({f"{name}_offset": t.offset, f"{name}_f": t.forward(y), f"{name}_E": t.mean(x),
                  f"{name}_inv": t.inverse(D)})
    g.update({"x": x, "y": y, "D": D})
    img = Field("lines", {"tau": 0.1}).sample((64, 72), rng)
    noisy = stabilise.CompoundNoise("exponential", {"g": 1.0}, 3.0).sample(img, rng)
    e = noise.estimate_noise(noisy)
    g.update({"noisy": noisy, "a_hat": e.a, "sigma2_hat": e.sigma2, "share": e.share})
    save(GOLD / "golden_noise.mat", g)
    # the exact posterior of a short path: reference for the MATLAB sampler
    cfg = HDPCPPConfig(K=3, m0=0.0, k0=0.2, a0=2.5, b0=0.2)
    y = np.array([0.0, 0.1, -0.1, 0.9, 0.7, 0.8, 0.05])[None, :] + 0.35 * rng.standard_normal((2, 7))
    r = exact.posterior(cfg, NodeStats.from_data(y), 30, 16)
    save(GOLD / "golden_exact_posterior.mat", {"y": y, "boundary": r["boundary"], "mean": r["mean"], "alpha": r["alpha"],
                                                  "gamma": r["gamma"], "segments": r["segments"]})


def main() -> int:
    for p in export_models():
        print("exported", p.relative_to(ROOT))
    golden()
    golden_denoise()
    golden_theory()
    print("golden vectors ->", GOLD.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
