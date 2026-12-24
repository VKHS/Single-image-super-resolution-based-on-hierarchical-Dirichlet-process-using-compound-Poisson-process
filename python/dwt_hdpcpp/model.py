"""The complete HDP-CPP super-resolution model: training, up-scaling, storage.

Up-scaling an LR image X by s (Fig. 2, end stage; Fig. 8):

1. (optional) remove compound-Poisson noise in the learned wavelet domain;
2. LL path: ``WZP_s(X) = A_h^T (s X) A_h`` with the filter learned by the
   HDP-CPP (the LR image is the level-0 LL sub-band);
3. level-0 detail sub-bands from the inter-scale HDP mixture of Gaussian
   operators (relation 1->0);
4. self-validation across scales: the same operators predict the level-1
   detail sub-bands of X from its own two-level decomposition (relation
   2->1), where the answer is known; the per-band gain
   ``rho_b = clip(<P_b, T_b> / <P_b, P_b>, 0, 1)`` scales the level-0
   prediction of band b (an image whose fine scale is not predictable from
   its coarse scale keeps the LL path); two optional corrections of the
   gains follow from Theorem 19 of docs/11 (``gains=``);
5. inverse 2D-DWT: ``Y = WZP_s(X) + sum_b A_{b_r}^T (rho_b W_b) A_{b_c}``;
6. (optional) Gaussian post-filter.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .denoise import denoise, denoise_law, post_filter
from .dwt import detail_keys, detail_synthesis, filter_bank, wzp
from .filter_learning import FilterLearningConfig, learn_filter
from .filters import FilterSpec, daub8_start
from .interscale import (InterscaleConfig, InterscaleModel, coarse_of, collect_training_data,
                         fit_detail_targets, train_interscale)
from .paths import MODELS


@dataclass
class ModelConfig:
    scale: int = 2
    degradation: str = "ideal"
    filter: FilterLearningConfig = field(default_factory=FilterLearningConfig)
    interscale: InterscaleConfig = field(default_factory=InterscaleConfig)
    details: bool = True
    self_validation: bool = True
    post_sigma: float = 0.0
    seed: int = 7

    @classmethod
    def fast(cls, scale: int = 2, degradation: str = "ideal") -> "ModelConfig":
        """Small budgets for tests and quick experiments."""
        return cls(scale=scale, degradation=degradation,
                   filter=FilterLearningConfig(sweeps_per_pair=100),
                   interscale=InterscaleConfig(n_per_relation=20000, sweeps=40, burn_in=20, keep=3))

    def release1(self) -> "ModelConfig":
        """The concentration updates of release 1.0 in both phases: reproduces the bundled models and the
        tables of chapter 5, which were measured with them (docs/11, Theorem 11 has the exact updates)."""
        self.filter.release1()
        self.interscale.exact_hyper = False
        return self


def blur_factor(q21: np.ndarray, q32: np.ndarray, s: int) -> float:
    """(r_21 / r_32)^(s^2), at most 1: the gains of the relations 2->1 and 3->2 extrapolated to 1->0 (Theorem 19 d).

    ``q``: rows (<P, T>, <P, P>) of the detail bands, see ``Model.relation``; the bands are pooled.
    """
    (a, b), (c, d) = q21.sum(0), q32.sum(0)
    return min(1.0, (a / b) / (c / d)) ** (s * s) if a > 0 and c > 0 else 1.0


class Model:
    """Learned s-band filter + inter-scale operators."""

    def __init__(self, spec: FilterSpec, c: np.ndarray, interscale: InterscaleModel | None = None,
                 post_sigma: float = 0.0, self_validation: bool = True, meta: dict | None = None,
                 gain_factor: float | None = None):
        self.spec = spec
        self.c = np.asarray(c, dtype=np.float64)
        self.interscale = interscale
        self.post_sigma = float(post_sigma)
        self.self_validation = bool(self_validation)
        self.meta = dict(meta or {})
        self.gain_factor = None if gain_factor is None else float(gain_factor)       # see ``calibrate``
        self.last_rho = None
        self.last_noise = None               # the noise removed by the last call of upscale

    # ------------------------------------------------------------------ filters
    @property
    def scale(self) -> int:
        return self.spec.scale

    @property
    def h(self) -> np.ndarray:
        return self.spec.half_to_full(self.c)

    @property
    def bank(self) -> list:
        return filter_bank(self.h, self.scale)

    # ------------------------------------------------------------------ inference
    def relation(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The operators on the relation from the LL band of X to X, where the answer is known.

        Returns the LL band and, per detail band, (<P, T>, <P, P>) of the predicted and the true coefficients.
        """
        s = self.scale
        C = coarse_of(X, self.h, s)
        T = fit_detail_targets(X - wzp(C, self.h, s), self.bank, s, 10)
        P = self.interscale.predict(C)
        return C, np.array([[float(np.sum(P[k] * T[k])), float(np.sum(P[k] * P[k]))] for k in detail_keys(s)])

    def validated_gains(self, X: np.ndarray, gains: str = "two-scales") -> np.ndarray:
        """Gain rho_b of every detail band, measured on relations inside X where the answer is known.

        ``two-scales`` (the method): the least-squares gain of the relation 2->1, clipped to [0, 1].
        ``three-scales``: an image that is blurred at full resolution looks sharper one octave lower, and its gain is
        overestimated.  If the gain grows further in the relation 3->2, it is extrapolated back to the relation 1->0
        with the factor (r_21 / r_32)^(s^2) of Theorem 19 (d), both gains pooled over the bands.
        ``calibrated``: the gains of the method times ``gain_factor``, the number that is best for the training pairs
        (Theorem 19 e); for degradations that are not the low-pass of the filter bank, such as bicubic.
        """
        s = self.scale
        if gains not in ("two-scales", "three-scales", "calibrated"):
            raise ValueError("gains is 'two-scales', 'three-scales' or 'calibrated'")
        if gains == "calibrated" and self.gain_factor is None:
            raise ValueError("this model has no gain factor: call model.calibrate(pairs) with its training pairs")
        C1, q = self.relation(X)
        g = np.divide(q[:, 0], q[:, 1], out=np.zeros(len(q)), where=q[:, 1] > 0)
        r, c = C1.shape[0] // s * s, C1.shape[1] // s * s
        if gains == "three-scales" and min(r, c) >= 8 * s:
            g = g * blur_factor(q, self.relation(C1[:r, :c])[1], s)
        g = np.clip(g, 0.0, 1.0)
        return self.gain_factor * g if gains == "calibrated" else g

    def calibrate(self, pairs) -> float:
        """Factor of the gains that minimises the squared error of the details on LR-HR pairs (Theorem 19 e)."""
        s, num, den = self.scale, 0.0, 0.0
        for X, Y in pairs:
            r, c = X.shape[0] // s * s, X.shape[1] // s * s
            X, Y = np.asarray(X[:r, :c], dtype=np.float64), np.asarray(Y[:s * r, :s * c], dtype=np.float64)
            rho, P = self.validated_gains(X), self.interscale.predict(X)
            T = fit_detail_targets(Y - wzp(X, self.h, s), self.bank, s, 20)
            for g, k in zip(rho, detail_keys(s)):
                num += g * float(np.sum(P[k] * T[k]))
                den += g * g * float(np.sum(P[k] * P[k]))
        self.gain_factor = num / den if den > 0 else 1.0
        return self.gain_factor

    def predict_details(self, X: np.ndarray, gains: str = "two-scales") -> tuple[dict, np.ndarray]:
        """Level-0 detail sub-bands of an LR image whose size is a multiple of s, and rho."""
        keys = detail_keys(self.scale)
        det = self.interscale.predict(X)
        rho = self.validated_gains(X, gains) if self.self_validation else np.ones(len(keys))
        return {k: rho[i] * det[k] for i, k in enumerate(keys)}, rho

    def clean(self, X: np.ndarray, noise) -> np.ndarray:
        """Remove compound Poisson noise from an LR image in the learned wavelet domain.

        ``noise``: ``{"a": dispersion, "sigma_r": read noise}``; a ``theory.stabilise.CompoundNoise`` (transform
        matched to the marks, exact inverse); or ``"auto"`` (dispersion and read noise estimated from the image,
        ``theory.noise``).
        """
        if isinstance(noise, str):
            if noise != "auto":
                raise ValueError("noise is a dict, a CompoundNoise or 'auto'")
            from .theory.noise import estimate_noise
            e = estimate_noise(X)
            self.last_noise = {"a": e.a, "sigma_r": e.sigma_r}
            if e.a <= 0.0 and e.sigma_r <= 0.0:                  # no noise found: the image stays as it is
                return X
            if e.a <= 0.0:                                      # read noise only: a small dispersion, large offset
                e.a = 1e-3 * max(e.sigma_r, 1e-3)
            return denoise(X, self.bank, self.scale, e.a, e.sigma_r)
        if isinstance(noise, dict):
            self.last_noise = {"a": noise.get("a", 1.0), "sigma_r": noise.get("sigma_r", 0.0)}
            return denoise(X, self.bank, self.scale, self.last_noise["a"], self.last_noise["sigma_r"])
        self.last_noise = noise
        return denoise_law(X, self.bank, self.scale, noise)

    def upscale(self, X: np.ndarray, details: bool | None = None, post_sigma: float | None = None,
                noise=None, gains: str = "two-scales") -> np.ndarray:
        """HR estimate (float, not rounded) of the LR image X; ``noise``: see ``clean``; ``gains``: see
        ``validated_gains``."""
        s = self.scale
        X = np.asarray(X, dtype=np.float64)
        R0, C0 = X.shape
        self.last_noise = None
        if noise:
            X = self.clean(X, noise)
        pr, pc = (-R0) % s, (-C0) % s
        Xp = np.pad(X, ((0, pr), (0, pc)), mode="symmetric") if (pr or pc) else X
        Y = wzp(Xp, self.h, s)
        use_details = (self.interscale is not None) if details is None else (details and self.interscale is not None)
        self.last_rho = None
        if use_details:
            det, rho = self.predict_details(Xp, gains)
            self.last_rho = rho
            Y = Y + detail_synthesis(det, self.bank, s, Y.shape)
        Y = Y[: s * R0, : s * C0]
        sig = self.post_sigma if post_sigma is None else post_sigma
        return post_filter(Y, sig)

    __call__ = upscale

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, pairs, cfg: ModelConfig, verbose: bool = False, return_parts: bool = False):
        """Learn the filter (HDP-CPP) and the inter-scale operators from LR-HR pairs."""
        rng = np.random.default_rng(cfg.seed)
        spec = FilterSpec.for_scale(cfg.scale)
        t0 = time.perf_counter()
        fl = learn_filter(pairs, spec, cfg.filter, rng, verbose=verbose)
        t1 = time.perf_counter()
        ism = None
        if cfg.details:
            h = spec.half_to_full(fl.c)
            bank = filter_bank(h, cfg.scale)
            data = collect_training_data(pairs, h, bank, cfg.scale, cfg.interscale, rng)
            ism = train_interscale(data, cfg.scale, cfg.interscale, rng, verbose=verbose)
        t2 = time.perf_counter()
        meta = {"scale": cfg.scale, "degradation": cfg.degradation, "gallery_size": len(pairs),
                "filter_seconds": t1 - t0, "interscale_seconds": t2 - t1,
                "sweeps_per_pair": cfg.filter.sweeps_per_pair, "method": cfg.filter.method,
                "duration": cfg.filter.hdp.duration, "relations": list(cfg.interscale.relations)}
        model = cls(spec, fl.c, ism, cfg.post_sigma, cfg.self_validation, meta)
        if ism is not None:
            model.calibrate(pairs)
        return (model, fl) if return_parts else model

    @classmethod
    def start(cls, scale: int = 2) -> "Model":
        """The Daub-8 start (no learning, no details)."""
        spec = FilterSpec.for_scale(scale)
        return cls(spec, daub8_start(spec), None, 0.0, False, {"scale": scale, "method": "start"})

    # ------------------------------------------------------------------ storage
    def save(self, path: str) -> None:
        d = {"scale": self.scale, "M": self.spec.M, "c": self.c, "post_sigma": self.post_sigma,
             "self_validation": int(self.self_validation), "meta": json.dumps(self.meta),
             "h": self.h, "c_start": daub8_start(self.spec)}
        if self.gain_factor is not None:
            d["gain_factor"] = self.gain_factor
        if self.interscale is not None:
            d.update(self.interscale.to_arrays())
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str) -> "Model":
        d = np.load(path, allow_pickle=False)
        spec = FilterSpec(int(d["scale"]), int(d["M"]))
        ism = InterscaleModel.from_arrays(d) if "is_pi0" in d.files else None
        return cls(spec, d["c"], ism, float(d["post_sigma"]), bool(int(d["self_validation"])),
                   json.loads(str(d["meta"])), float(d["gain_factor"]) if "gain_factor" in d.files else None)

    @classmethod
    def bundled(cls, scale: int = 2, degradation: str = "bicubic", train: str = "T91") -> "Model":
        """A trained model of the repository: ×2 or ×3, for LR images made by ``bicubic`` down-sampling (the usual
        case) or by the ``ideal`` low-pass of the article; ``train``: ``T91`` or ``synthetic`` images."""
        return cls.load(MODELS / f"hdpcpp_{'syn_' if train == 'synthetic' else ''}{degradation}_x{scale}.npz")

    def summary(self) -> dict:
        out = {"scale": self.scale, "taps": self.spec.length,
               "normalised_amplitude": np.round(self.spec.normalised(self.c), 5).tolist()}
        if self.gain_factor is not None:
            out["gain_factor"] = round(self.gain_factor, 4)
        out.update(self.meta)
        return out


def config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)
