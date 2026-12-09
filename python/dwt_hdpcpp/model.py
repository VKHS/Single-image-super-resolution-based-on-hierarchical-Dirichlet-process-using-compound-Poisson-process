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
   its coarse scale keeps the LL path);
5. inverse 2D-DWT: ``Y = WZP_s(X) + sum_b A_{b_r}^T (rho_b W_b) A_{b_c}``;
6. (optional) Gaussian post-filter.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .denoise import denoise, post_filter
from .dwt import detail_keys, detail_synthesis, filter_bank, wzp
from .filter_learning import FilterLearningConfig, learn_filter
from .filters import FilterSpec, daub8_start
from .interscale import (InterscaleConfig, InterscaleModel, coarse_of, collect_training_data,
                         fit_detail_targets, train_interscale)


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


class Model:
    """Learned s-band filter + inter-scale operators."""

    def __init__(self, spec: FilterSpec, c: np.ndarray, interscale: InterscaleModel | None = None,
                 post_sigma: float = 0.0, self_validation: bool = True, meta: dict | None = None):
        self.spec = spec
        self.c = np.asarray(c, dtype=np.float64)
        self.interscale = interscale
        self.post_sigma = float(post_sigma)
        self.self_validation = bool(self_validation)
        self.meta = dict(meta or {})
        self.last_rho = None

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
    def predict_details(self, X: np.ndarray) -> tuple[dict, np.ndarray]:
        """Level-0 detail sub-bands of an LR image whose size is a multiple of s, and rho."""
        s = self.scale
        keys = detail_keys(s)
        det = self.interscale.predict(X)
        rho = np.ones(len(keys))
        if self.self_validation:
            C1 = coarse_of(X, self.h, s)
            T1 = fit_detail_targets(X - wzp(C1, self.h, s), self.bank, s, 10)
            P1 = self.interscale.predict(C1)
            for i, k in enumerate(keys):
                den = float(np.sum(P1[k] * P1[k]))
                rho[i] = float(np.clip(np.sum(P1[k] * T1[k]) / den, 0.0, 1.0)) if den > 0 else 0.0
        return {k: rho[i] * det[k] for i, k in enumerate(keys)}, rho

    def upscale(self, X: np.ndarray, details: bool | None = None, post_sigma: float | None = None,
                noise: dict | None = None) -> np.ndarray:
        """HR estimate (float, not rounded) of the LR image X."""
        s = self.scale
        X = np.asarray(X, dtype=np.float64)
        R0, C0 = X.shape
        if noise:
            X = denoise(X, self.bank, s, noise.get("a", 1.0), noise.get("sigma_r", 0.0))
        pr, pc = (-R0) % s, (-C0) % s
        Xp = np.pad(X, ((0, pr), (0, pc)), mode="symmetric") if (pr or pc) else X
        Y = wzp(Xp, self.h, s)
        use_details = (self.interscale is not None) if details is None else (details and self.interscale is not None)
        self.last_rho = None
        if use_details:
            det, rho = self.predict_details(Xp)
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
        if self.interscale is not None:
            d.update(self.interscale.to_arrays())
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str) -> "Model":
        d = np.load(path, allow_pickle=False)
        spec = FilterSpec(int(d["scale"]), int(d["M"]))
        ism = InterscaleModel.from_arrays(d) if "is_pi0" in d.files else None
        return cls(spec, d["c"], ism, float(d["post_sigma"]), bool(int(d["self_validation"])),
                   json.loads(str(d["meta"])))

    def summary(self) -> dict:
        out = {"scale": self.scale, "taps": self.spec.length,
               "normalised_amplitude": np.round(self.spec.normalised(self.c), 5).tolist()}
        out.update(self.meta)
        return out


def config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)
