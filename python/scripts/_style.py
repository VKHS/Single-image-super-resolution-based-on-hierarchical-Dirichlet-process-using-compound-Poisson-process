"""The plot style of every figure, independent of the machine.

``use`` starts from Matplotlib's own defaults (a personal ``matplotlibrc`` is ignored) and takes the fonts from
``python/scripts/fonts``: Inter (SIL Open Font License, reduced to the characters of the figures) and, for what is
missing there, DejaVu Sans, which comes with Matplotlib.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

FONTS = Path(__file__).resolve().parent / "fonts"


def use(settings: dict) -> None:
    mpl.rcdefaults()
    mpl.use("Agg")
    for f in sorted(FONTS.glob("*.otf")):
        font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update({"figure.dpi": 200, "font.family": ["Inter", "DejaVu Sans"], "text.hinting": "no_hinting", **settings})
