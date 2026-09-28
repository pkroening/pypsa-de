# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The tables of the report, one function each, returning a styler set up for `to_latex`
or the LaTeX of the table together with the frame it sets.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler

from scripts.report.data import OPTIMUM, Results, change
from scripts.report.figures import (
    CAPACITIES,
    COST_OPTIMAL,
    FEATURE_OBJECTIVES,
    FLEXIBILITY_OBJECTIVES,
)
from scripts.report.style import in_report_unit, slack_percent

TABLES: dict[str, Callable] = {}

# A cost increase this close to the slack sits at the bound of the German row
AT_BOUND: float = 5e-4
# A multiplier of a run without regularization this small limits nothing
NO_MULTIPLIER: float = 1e-9
TABLE_LEVELS: list[str] = ["objective", "slack"]
MISSING: str = "--"
DAGGER: str = r"\rlap{\textsuperscript{\dag}}"
NOTE: str = (
    r"Feature changes relative to the magnitude of the cost-optimal value; "
    r"\textsuperscript{\dag}\,near-cost-optimality constraint met with equality "
    r"without limiting the targeted feature; " + MISSING + " not solved."
)


def table(func: Callable) -> Callable:
    TABLES[func.__name__] = func
    return func


@table
def capacity_extremes(results: Results) -> Styler:
    """
    The German capacities of the final horizon: the least and the most the runs
    searching along each found, per slack, under the cost optimum.
    """
    frame = results.features("DE")
    study = results.study
    units = results.units
    final = frame.xs(max(study.x), level="horizon")
    columns = {}

    for feature, label in CAPACITIES.items():
        factor, unit = in_report_unit(units.get(feature))
        column = {(COST_OPTIMAL, ""): final.loc[OPTIMUM, feature] / factor}
        for slack in study.slacks:
            for sense in ("min", "max"):
                key = (f"{sense}-{feature}", slack)
                value = final.loc[key, feature] if key in final.index else np.nan
                column[(slack_percent(slack), sense)] = value / factor
        columns[(label, unit)] = column

    table = pd.DataFrame(columns)
    table.index.names = [r"$\upvarepsilon_\text{DE}$", ""]

    return table.style.format(precision=0, na_rep="--")


@table
def objectives_features(results: Results) -> tuple[str, pd.DataFrame]:
    """The targeted features of costs, emissions, land, inequality and imports."""
    return objective_table(results, FEATURE_OBJECTIVES)


@table
def objectives_flexibility(results: Results) -> tuple[str, pd.DataFrame]:
    """The capacities and the generation spanning the design space."""
    return objective_table(results, FLEXIBILITY_OBJECTIVES)


def objective_table(
    results: Results, objectives: dict[str, tuple[str, str]]
) -> tuple[str, pd.DataFrame]:
    """
    What every objective found at every slack, per investment period: how far it moved
    the feature it targets off the cost optimum and how much of Germany's costs it
    spent for it, with the periods marked where it spent the whole slack although the
    German row limits nothing there. A run that did not solve reads as missing.
    """
    frame = results.features("DE")
    row = results.cost_row("DE")
    study = results.study
    horizons = study.x
    slacks = sorted(study.slacks, key=float)
    cost = change(frame, "cost")

    measured = {}
    for objective, (feature, _) in objectives.items():
        moved = change(frame, feature)
        for slack in slacks:
            for horizon in horizons:
                key = (objective, slack, horizon)
                spent = cost.get(key, np.nan)
                limits = key in row.index and not (
                    np.isnan(row.loc[key, "mu_max_eur"])
                    or abs(row.loc[key, "mu_max"]) < NO_MULTIPLIER
                )
                measured[key] = {
                    "feature": moved.get(key, np.nan),
                    "cost": spent,
                    "unlimiting": spent >= float(slack) - AT_BOUND and not limits,
                }
    data = pd.DataFrame(measured).T
    data.index.names = [*TABLE_LEVELS, "horizon"]
    data = data.unstack("horizon")

    columns = len(horizons)
    lines = [
        rf"\begin{{tabularx}}{{\textwidth}}{{@{{}}Xl{'r' * 2 * columns}@{{}}}}",
        r"\toprule",
        rf" & & \multicolumn{{{columns}}}{{c}}{{Feature change in \unit{{\percent}}}}"
        rf" & \multicolumn{{{columns}}}{{c}}{{Cost increase in \unit{{\percent}}}} \\",
        rf"\cmidrule(lr){{3-{2 + columns}}} \cmidrule(l){{{3 + columns}-{2 + 2 * columns}}}",
        r"Objective & \(\upvarepsilon_\text{DE}\) & "
        + " & ".join(str(h) for h in horizons * 2)
        + r" \\",
        r"\midrule",
    ]
    for i, (objective, (_, label)) in enumerate(objectives.items()):
        if i:
            lines.append(r"\addlinespace")
        for j, slack in enumerate(slacks):
            first = rf"\multirow{{{len(slacks)}}}{{=}}{{{label}}}" if j == 0 else ""
            cells = [first, slack_percent(slack)]
            run = (
                data.loc[(objective, slack)]
                if (objective, slack) in data.index
                else None
            )
            for horizon in horizons:
                cells.append(
                    percent_change(np.nan if run is None else run[("feature", horizon)])
                )
            for horizon in horizons:
                if run is None:
                    cells.append(MISSING)
                    continue
                marked = bool(run[("unlimiting", horizon)])
                cells.append(
                    cost_increase(run[("cost", horizon)]) + (DAGGER if marked else "")
                )
            lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\par\smallskip",
        rf"{{\footnotesize\raggedright {NOTE}\par}}",
    ]

    return "\n".join(lines) + "\n", data


def percent_change(value: float) -> str:
    """A change in percent with its sign, a decimal below ten, whole numbers above."""
    if not np.isfinite(value):
        return MISSING
    percent = 100 * value
    text = f"{percent:+.{1 if abs(percent) < 9.95 else 0}f}"
    if float(text) == 0:
        text = "0.0"

    return rf"\num[retain-explicit-plus]{{{text}}}"


def cost_increase(value: float) -> str:
    """A cost increase in percent with one decimal."""
    if not np.isfinite(value):
        return MISSING
    text = f"{100 * value:.1f}"

    return rf"\num{{{'0.0' if float(text) == 0 else text}}}"
