"""Synthetic images with a known law, tagged as synthetic data (docs/12_synthetic_data.md).

fields     random fields built from Poisson processes (line and grid mosaics, dead leaves, Boolean discs, shot
           noise, clusters), their Gaussian twins with the same covariance, power-law fields, test charts
dataset    the image set data/synthetic: training gallery, test images, charts, manifest
tags       the data tags (synthetic, real, real+synthetic-noise): registry, tagged PNG files and tables

    from dwt_hdpcpp import synthetic
    synthetic.load("test")                          # [("syn_lines_01", image), ...]
    synthetic.gallery(2, "ideal")                   # 28 training pairs, a replacement for the T91 gallery
    synthetic.tag_of("data/test_images/camera.png") # "real"
"""

from .dataset import build, families, gallery, load, manifest
from .fields import CHARTS, Field, twin
from .tags import REAL, REAL_NOISE, SYNTHETIC, TAGS, is_synthetic, tag_of

__all__ = ["CHARTS", "Field", "REAL", "REAL_NOISE", "SYNTHETIC", "TAGS", "build", "families", "gallery", "is_synthetic",
           "load", "manifest", "tag_of", "twin"]
