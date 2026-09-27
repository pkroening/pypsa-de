# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Write the figures and tables of the report off the frozen results of the study.

    pixi run --frozen -e dev python -m scripts.report [name ...]

A figure lands in the report as pgf, its frame as csv beside it, and a pdf preview under
the results; a table lands as a booktabs tabular, its frame as csv beside it. Without a
name, every figure and table is written.
"""

import argparse
import logging
from pathlib import Path

from scripts.report import style
from scripts.report.data import Results
from scripts.report.figures import FIGURES
from scripts.report.tables import TABLES

logger = logging.getLogger(__name__)

REPORT: Path = Path(__file__).resolve().parents[4] / "report"
GRAPHICS: str = "02-graphics/04-results"
TABLE_DIR: str = "04-tables"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="figures and tables to write")
    parser.add_argument("--list", action="store_true", help="name what can be written")
    parser.add_argument("--results", type=Path, default=Path("results/mga/perfect-V4"))
    parser.add_argument("--config", type=Path, default=Path("config/config.mga.yaml"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    if args.list:
        print("figures:", *FIGURES, sep="\n  ")
        print("tables:", *TABLES, sep="\n  ")
        return

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    unknown = set(args.names) - set(FIGURES) - set(TABLES)
    if unknown:
        parser.error(f"unknown: {', '.join(sorted(unknown))}, see --list")

    style.setup()
    results = Results(args.results / "csvs", args.config)
    graphics = args.report / GRAPHICS
    tables = args.report / TABLE_DIR
    preview = None if args.no_preview else args.results / "report"

    for name, draw in FIGURES.items():
        if args.names and name not in args.names:
            continue
        logger.info(f"figure {name}")
        fig, frame = draw(results)
        style.save(fig, graphics / f"{name}.pgf", preview and preview / f"{name}.pdf")
        frame.to_csv(graphics / f"{name}.csv")

    for name, build in TABLES.items():
        if args.names and name not in args.names:
            continue
        logger.info(f"table {name}")
        styler = build(results)
        tables.mkdir(parents=True, exist_ok=True)
        (tables / f"{name}.tex").write_text(
            styler.to_latex(hrules=True, multicol_align="c")
        )
        styler.data.to_csv(tables / f"{name}.csv")


if __name__ == "__main__":
    main()
