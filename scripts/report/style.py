# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
How a figure of the report is sized and set: at the text width of the thesis and in its
font, through matplotlib's pgf backend, so that LaTeX sets the figure like the page.
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

TEXT_WIDTH: float = 422.52347 / 72.27  # \textwidth of thesis.tex, in inches
TEXT_HEIGHT: float = 635.5 / 72.27  # \textheight, the width of a landscape page
GOLDEN: float = (1 + 5**0.5) / 2
PNG_DPI: int = 200  # of the png beside a pgf, a look without building the thesis
SMALL_SIZE: float = 10.95  # \small of the 12pt class, the caption size
FOOTNOTE_SIZE: float = 10.0

# What the text of a figure needs of thesis.tex, for the metrics pass and the preview
PREAMBLE = r"""
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{eurosym}
\DeclareFontEncoding{LGR}{}{}
\DeclareFontSubstitution{LGR}{lmr}{m}{n}
\DeclareSymbolFont{lgrupgreek}{LGR}{lmr}{m}{n}
\DeclareMathSymbol{\upvarepsilon}{\mathord}{lgrupgreek}{`e}
\usepackage{siunitx}
\DeclareSIUnit{\watthour}{Wh}
\DeclareSIUnit{\eur}{\text{\euro}}
\DeclareSIUnit{\annum}{a}
\DeclareSIUnit{\mrd}{Mrd.}
\DeclareSIQualifier{\carbondioxide}{\ce{CO2}}
\sisetup{qualifier-mode = phrase, qualifier-phrase = \,}
\usepackage[version=3]{mhchem}
"""

# A unit of the study and the prefix the report writes it in
UNITS: dict[str, tuple[float, str]] = {
    "MW": (1e3, r"\unit{\giga\watt}"),
    "MWh": (1e3, r"\unit{\giga\watthour}"),
    "EUR": (1e9, r"\unit{\mrd\eur}"),
}


def setup():
    matplotlib.use("pgf")
    plt.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": PREAMBLE,
            "font.family": "serif",
            "font.size": SMALL_SIZE,
            "axes.titlesize": SMALL_SIZE,
            "axes.labelsize": SMALL_SIZE,
            "xtick.labelsize": FOOTNOTE_SIZE,
            "ytick.labelsize": FOOTNOTE_SIZE,
            "legend.fontsize": FOOTNOTE_SIZE,
            "legend.frameon": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def subplots(width: float = 1.0, height: float | None = None, **kwargs):
    """A figure `width` text widths wide, of the golden ratio unless `height` says."""
    w = width * TEXT_WIDTH
    h = w / GOLDEN if height is None else height

    return plt.subplots(figsize=(w, h), layout="constrained", **kwargs)


def save(fig, path: Path, preview: Path | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, backend="pgf")
    fig.savefig(path.with_suffix(".png"), backend="pgf", dpi=PNG_DPI)
    if preview is not None:
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, backend="pgf")
    plt.close(fig)


def in_report_unit(unit: str | None) -> tuple[float, str]:
    """What a value is divided by and the unit it then carries, LaTeX-set."""
    return UNITS.get(unit, (1.0, unit or ""))


def axis_label(quantity: str, unit: str) -> str:
    """The label of an axis as the thesis writes it, "Quantity / unit"."""
    return f"{quantity} / {unit}"


def slack_percent(slack: str) -> str:
    return rf"\qty{{{float(slack) * 100:g}}}{{\percent}}"


def slack_tex(slack: str) -> str:
    return rf"$\upvarepsilon_\text{{DE}} = {slack_percent(slack)}$"
