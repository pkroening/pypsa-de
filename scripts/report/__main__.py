# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Write the figures, tables and values of the report off the frozen results of the study.

    pixi run --frozen -e dev python -m scripts.report [name ...]

A figure lands in the report's results folder as pgf with a png beside it, or as pdf
where it holds too many points for pgf, a table as a booktabs tabular, either with its
frame as csv beside it; a pdf preview of a figure goes under the results of the study.
A figure or table of several parts, such as one per investment period or slack, writes
each under its name and the part. A set of the values the prose states besides the
figures and tables lands as a csv alone. Without a name, everything is written.
"""

import argparse
import logging
from pathlib import Path

from pandas.io.formats.style import Styler

from scripts.report import style
from scripts.report.data import Results
from scripts.report.figures import FIGURES, PDF_FIGURES
from scripts.report.tables import TABLES
from scripts.report.values import VALUES

logger = logging.getLogger(__name__)

REPORT: Path = Path(__file__).resolve().parents[4] / "report"
OUTPUT: str = "02-data/04-results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="figures, tables and values to write")
    parser.add_argument("--list", action="store_true", help="name what can be written")
    parser.add_argument("--results", type=Path, default=Path("results/mga/perfect-V4"))
    parser.add_argument("--config", type=Path, default=Path("config/config.mga.yaml"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    if args.list:
        print("figures:", *FIGURES, sep="\n  ")
        print("tables:", *TABLES, sep="\n  ")
        print("values:", *VALUES, sep="\n  ")
        return

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    unknown = set(args.names) - set(FIGURES) - set(TABLES) - set(VALUES)
    if unknown:
        parser.error(f"unknown: {', '.join(sorted(unknown))}, see --list")

    style.setup()
    results = Results(args.results / "csvs", args.config)
    output = args.report / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    preview = None if args.no_preview else args.results / "report"

    for name, draw in FIGURES.items():
        if args.names and name not in args.names:
            continue
        logger.info(f"figure {name}")
        drawn = draw(results)
        parts = drawn if isinstance(drawn, dict) else {"": drawn}
        suffix = ".pdf" if name in PDF_FIGURES else ".pgf"
        for part, (fig, frame) in parts.items():
            stem = f"{name}_{part}" if part != "" else name
            style.save(
                fig, output / f"{stem}{suffix}", preview and preview / f"{stem}.pdf"
            )
            frame.to_csv(output / f"{stem}.csv")

    for name, build in TABLES.items():
        if args.names and name not in args.names:
            continue
        logger.info(f"table {name}")
        built = build(results)
        parts = built if isinstance(built, dict) else {"": built}
        for part, made in parts.items():
            if isinstance(made, Styler):
                made = made.to_latex(hrules=True, multicol_align="c"), made.data
            tex, data = made
            stem = f"{name}_{part}" if part != "" else name
            (output / f"{stem}.tex").write_text(tex)
            data.to_csv(output / f"{stem}.csv")

    for name, collect in VALUES.items():
        if args.names and name not in args.names:
            continue
        logger.info(f"values {name}")
        collect(results).to_csv(output / f"{name}.csv")


if __name__ == "__main__":
    main()
