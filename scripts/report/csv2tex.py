# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Set a csv as a booktabs tabular for the report, the csv beside a figure or any other.

    pixi run --frozen -e dev python -m scripts.report.csv2tex FILE.csv [-o FILE.tex]

The first `--index` columns become row labels and the first `--header` rows column
labels, every other cell is a number scaled by `--scale` and rounded to `--precision`
decimals. Without `-o`, the tabular lands next to the csv under the same name.
"""

import argparse
from pathlib import Path

import pandas as pd


def plain(label) -> str:
    """A label as the csv spelled it: no float padding, a blank for a missing one."""
    if isinstance(label, tuple):
        return tuple(plain(part) for part in label)
    if pd.isna(label):
        return ""

    return f"{label:g}" if isinstance(label, float) else str(label)


def to_tabular(
    frame: pd.DataFrame, scale: float = 1.0, precision: int = 1, transpose: bool = False
) -> str:
    frame = frame * scale
    frame.index = frame.index.map(plain)
    frame.columns = frame.columns.map(plain)
    if transpose:
        frame = frame.T
    styler = frame.style.format(precision=precision, na_rep="--")
    styler.format_index(escape="latex", axis="index")
    styler.format_index(escape="latex", axis="columns")

    return styler.to_latex(hrules=True, multicol_align="c")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="defaults to FILE.tex")
    parser.add_argument("--index", type=int, default=1, help="row label columns")
    parser.add_argument("--header", type=int, default=1, help="column label rows")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--precision", type=int, default=1)
    parser.add_argument("--transpose", action="store_true")
    args = parser.parse_args()

    frame = pd.read_csv(
        args.csv,
        index_col=list(range(args.index)),
        header=list(range(args.header)),
    )
    output = args.output or args.csv.with_suffix(".tex")
    output.write_text(to_tabular(frame, args.scale, args.precision, args.transpose))
    print(output)


if __name__ == "__main__":
    main()
