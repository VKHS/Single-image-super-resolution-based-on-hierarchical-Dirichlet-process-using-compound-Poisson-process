"""Single-image super-resolution based on the hierarchical Dirichlet process using the compound Poisson process.

Reference implementation of the HDP-CPP method:

* intra-scale phase - the frequency-domain coefficients of the 2D-DWT filter
  bank are tied to clusters whose spacing along the frequency axis is a
  compound Poisson process (HDP hidden semi-Markov model with Poisson steps),
  learned from a small LR-HR image bank by blocked Gibbs sampling;
* inter-scale phase - an HDP mixture of Gaussian operators shared by the two
  scale relations of a two-level decomposition (2->1 inside the LR image and
  1->0 to the HR image) predicts the level-0 sub-bands;
* the inverse 2D-DWT with the LR image as the LL sub-band gives the HR image;
  compound-Poisson noise is removed in the learned wavelet domain.
"""

__version__ = "1.2.0"

from .baselines import upscale as baseline_upscale
from .degradation import (bicubic_degrade, compound_poisson_noise, degrade, ideal_degrade, ideal_upsample,
                          modcrop, quantize, rgb_to_y)
from .dwt import dwt2, filter_bank, idwt2, wavedec2, waverec2, wzp
from .filter_learning import FilterLearningConfig, learn_filter, lm_fit
from .filters import FilterSpec, daub8_start, two_state_seed
from .hdpcpp import HDPCPP, HDPCPPConfig
from .imageio_utils import load_rgb, load_y, save_gray, save_rgb, upscale_color
from .interscale import InterscaleConfig, train_interscale
from .metrics import psnr, ssim
from .model import Model, ModelConfig
from .segmentation import Segmentation, segment

__all__ = [
    "Model", "ModelConfig", "FilterSpec", "FilterLearningConfig", "HDPCPP", "HDPCPPConfig",
    "InterscaleConfig", "learn_filter", "lm_fit", "train_interscale", "daub8_start", "two_state_seed",
    "dwt2", "idwt2", "wavedec2", "waverec2", "wzp", "filter_bank", "degrade", "ideal_degrade",
    "bicubic_degrade", "ideal_upsample", "compound_poisson_noise", "modcrop", "quantize", "rgb_to_y",
    "segment", "Segmentation", "psnr", "ssim", "load_rgb", "load_y", "save_gray", "save_rgb", "upscale_color", "baseline_upscale",
]
