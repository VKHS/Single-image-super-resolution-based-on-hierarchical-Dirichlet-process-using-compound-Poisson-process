"""Where the package finds its files.

* In a checkout of the repository (also after ``pip install -e .``): the folders of the repository.
* In an installed wheel: the trained models, the test images and the synthetic images are inside the package
  (``bundled/``), and the image banks that are fetched go to ``~/.cache/dwt_hdpcpp/external``.

``DWT_HDPCPP_DATA`` names another folder for the fetched image banks.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE.parents[1]
CHECKOUT = (REPO_ROOT / "data" / "TAGS.csv").is_file()
BUNDLED = PACKAGE / "bundled"

DATA = REPO_ROOT / "data" if CHECKOUT else BUNDLED
MODELS = REPO_ROOT / "models" if CHECKOUT else BUNDLED / "models"
TEST_IMAGES = DATA / "test_images"
SYNTHETIC_IMAGES = DATA / "synthetic"
EXTERNAL = Path(os.environ.get("DWT_HDPCPP_DATA") or
                (DATA / "external" if CHECKOUT else Path.home() / ".cache" / "dwt_hdpcpp" / "external"))
