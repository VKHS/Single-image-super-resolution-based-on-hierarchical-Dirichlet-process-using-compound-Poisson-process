"""Self-validation across scales (docs/11, Theorem 19).

The predicted detail bands P_b of the relation 1 -> 0 are added with a gain rho_b.  With an orthonormal synthesis the
squared error changes by

    ||P_b||^2 (rho^2 - 2 rho rho*),   rho* = <P_b, T_b> / ||P_b||^2,

so a gain helps if 0 < rho < 2 rho* and its loss against the best gain is (rho - rho*)^2 ||P_b||^2.  rho* needs the HR
image; the method takes the same quotient from the relation 2 -> 1 inside the LR image, which estimates it
consistently when the law of the image does not change with the scale.
"""

from __future__ import annotations

import numpy as np

from ..degradation import quantize
from ..dwt import band_name, detail_keys, detail_synthesis, wzp
from ..interscale import fit_detail_targets
from ..metrics import psnr
from ..model import blur_factor


def best_gain(P: np.ndarray, T: np.ndarray) -> float:
    """rho* = <P, T> / ||P||^2: the least-squares gain of a predicted band."""
    d = float(np.sum(P * P))
    return float(np.sum(P * T)) / d if d > 0 else 0.0


def error_change(rho, rho_star, energy):
    """Change of the squared error when a band of predicted energy ||P||^2 is added with the gain rho."""
    return energy * (np.asarray(rho) ** 2 - 2.0 * np.asarray(rho) * rho_star)


def helps(rho, rho_star) -> np.ndarray:
    return (np.asarray(rho) > 0) & (np.asarray(rho) < 2.0 * np.asarray(rho_star))


def gains(model, X: np.ndarray, Y: np.ndarray) -> list[dict]:
    """Per detail band of one LR-HR pair (sides divisible by s): the gain read off the LR image and the best gain.

    Also the PSNR gains over the LL path with self-validation (the method: gains clipped to [0, 1]), with three
    scales, with calibrated gains (models that have a gain factor), with gains clipped at 0 only, without
    self-validation, and with the best gains.
    """
    s, h, bank = model.scale, model.h, model.bank
    keys = detail_keys(s)
    base = wzp(X, h, s)
    P0, T0 = model.interscale.predict(X), fit_detail_targets(Y - base, bank, s, 20)
    C1, q1 = model.relation(X)
    r, c = C1.shape[0] // s * s, C1.shape[1] // s * s
    _, q2 = model.relation(C1[:r, :c])
    quot = lambda q: np.divide(q[:, 0], q[:, 1], out=np.zeros(len(q)), where=q[:, 1] > 0)
    r21, r32 = quot(q1), quot(q2)
    r10 = np.array([best_gain(P0[k], T0[k]) for k in keys])
    three, p1, p2 = np.clip(r21 * blur_factor(q1, q2, s), 0.0, 1.0), q1.sum(0), q2.sum(0)
    ll = psnr(Y, quantize(base), s)

    def gain(rho):
        return psnr(Y, quantize(base + detail_synthesis({k: rho[i] * P0[k] for i, k in enumerate(keys)}, bank, s, Y.shape)), s) - ll
    sv = np.clip(r21, 0.0, 1.0)
    g = {"gain_sv": gain(sv), "gain_three": gain(three), "gain_calibrated": gain((model.gain_factor or 1.0) * sv),
         "gain_unclipped": gain(np.maximum(r21, 0.0)), "gain_nosv": gain(np.ones(len(keys))), "gain_best": gain(r10), "psnr_ll": ll}
    return [dict(band=band_name(k, s), rho_32=r32[i], rho_21=r21[i], rho_10=r10[i], energy=float(np.sum(P0[k] ** 2)) / Y.size,
                 energy_21=q1[i, 1] / X.size, energy_32=q2[i, 1] / C1.size, pooled_21=p1[0] / max(p1[1], 1e-300), pooled_32=p2[0] / max(p2[1], 1e-300),
                 **g) for i, k in enumerate(keys)]
