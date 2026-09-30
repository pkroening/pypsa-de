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

from scripts.report.data import OPTIMUM, Results, change, optimum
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

BILLION_EUROS: str = r"\unit{\mrd\eur\per\annum}"
MEGATONNES: str = r"\unit{\mega\tonne\per\annum}"
TERAWATTHOURS: str = r"\unit{\tera\watthour\per\annum}"
GIGAWATTS: str = r"\unit{\giga\watt}"
GIGAWATTHOURS: str = r"\unit{\giga\watthour}"
# The features the objectives target, grouped as in chapter 3, each with its row
# label, its symbol in chapter 3 (none for the imports, which chapter 3 names without
# one), the factor a value is divided by, the unit it is then written in and the
# decimals it is written with
NO_SYMBOL: str = "---"
GINI: str = r"\(\varPhi_{\text{ineq},\text{DE},a}\)"
GENERATORS: str = r"\(\tilde{G}_{a,\text{DE}}\)"
LINKS: str = r"\(\tilde{F}_{a,\text{DE}}\)"
REFERENCE_GROUPS: dict[str, list[tuple[str, str, str, float, str, int]]] = {
    "Costs": [
        (
            "cost",
            "Total annualized costs",
            r"\(\text{TAC}_{a,\text{DE}}\)",
            1e9,
            BILLION_EUROS,
            1,
        ),
        ("capex", "Capital costs", r"\(C_{a,\text{DE}}\)", 1e9, BILLION_EUROS, 1),
        ("opex", "Operational costs", r"\(O_{a,\text{DE}}\)", 1e9, BILLION_EUROS, 1),
    ],
    "Carbon dioxide emissions": [
        (
            "co2_emissions",
            "Annual emissions",
            r"\(M_{\ce{CO2},a,\text{DE}}\)",
            1e6,
            MEGATONNES,
            0,
        ),
    ],
    "Land use": [
        (
            "land",
            "Claimed land",
            r"\(\varPhi_{\text{land},\text{DE},a}\)",
            1.0,
            r"\unit{\square\kilo\metre}",
            0,
        ),
    ],
    "Regional inequality": [
        ("inequality_investment_capita_gini", "Investments", GINI, 1.0, "---", 2),
        ("inequality_onwind_yield_gini", "Onshore wind", GINI, 1.0, "---", 2),
        ("inequality_land_yield_gini", "Land use", GINI, 1.0, "---", 2),
    ],
    "Energy imports": [
        ("imports_PE_net_carrier", "All carriers", NO_SYMBOL, 1e6, TERAWATTHOURS, 0),
        (
            "imports_PE_fossil_net_carrier",
            "Fossil carriers",
            NO_SYMBOL,
            1e6,
            TERAWATTHOURS,
            0,
        ),
        (
            "imports_PE_electricity_net_carrier",
            "Electricity",
            NO_SYMBOL,
            1e6,
            TERAWATTHOURS,
            0,
        ),
        # No objective targets them; hydrogen, methanol, and renewable gas and oil,
        # which holds biomethane besides synthetic methane
        (
            "imports_PE_synfuel_net_carrier",
            "Non-fossil fuels",
            NO_SYMBOL,
            1e6,
            TERAWATTHOURS,
            0,
        ),
    ],
    # Named as the panels of `capacity_bands`, installed in Germany
    "Capacities": [
        ("capac_pv", CAPACITIES["capac_pv"], GENERATORS, 1e3, GIGAWATTS, 0),
        ("capac_wind", CAPACITIES["capac_wind"], GENERATORS, 1e3, GIGAWATTS, 0),
        ("capac_H2_El", CAPACITIES["capac_H2_El"], LINKS, 1e3, GIGAWATTS, 0),
        ("capac_turbine", CAPACITIES["capac_turbine"], LINKS, 1e3, GIGAWATTS, 0),
        (
            "capac_battery",
            CAPACITIES["capac_battery"],
            r"\(\tilde{E}_{a,\text{DE}}\)",
            1e3,
            GIGAWATTHOURS,
            0,
        ),
    ],
}
# The column labels left of the investment periods, centered over the two header rows
LABELS: list[str] = ["Feature", "Symbol", "Unit"]
# The measure a group's dimensionless rows share, named in its title row
GROUP_MEASURES: dict[str, str] = {"Regional inequality": "Gini coefficient"}
# A period column as in the setup table of chapter 3: centered, all periods equally
# wide, so that a title spanning them sits at their middle
PERIOD_COLUMN: str = r">{\centering\arraybackslash}p{3.6em}"


def table(func: Callable) -> Callable:
    TABLES[func.__name__] = func
    return func


@table
def reference_features(results: Results) -> tuple[str, pd.DataFrame]:
    """
    Every feature a targeted objective moves, and the imports of non-fossil fuels, as
    the cost optimum holds them in each investment period: the values the changes of
    the objective tables are read against.
    """
    reference = optimum(results.features("DE")).copy()
    # A feature the postprocessing left out is measured on the networks of the optimum
    for rows in REFERENCE_GROUPS.values():
        for feature, *_ in rows:
            if feature not in reference:
                reference[feature] = [
                    results.measured_on_optimum(feature, horizon)
                    for horizon in reference.index
                ]
    horizons = results.study.x
    columns = len(horizons)
    gap = r"@{\hspace{6pt}}"
    periods = f"*{{{columns - 1}}}{{{PERIOD_COLUMN}{gap}}}{PERIOD_COLUMN}"
    labels = [r"\multirow{2}{*}[-0.55ex]{" + label + "}" for label in LABELS]
    lines = [
        r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}Xll"
        + periods
        + "@{}}",
        r"\toprule",
        " & ".join(labels)
        + rf" & \multicolumn{{{columns}}}{{c@{{}}}}{{Investment period~\(a\)}} \\",
        rf"\cmidrule(lr){{{len(LABELS) + 1}-{len(LABELS) + columns}}}",
        " & " * len(LABELS) + " & ".join(str(h) for h in horizons) + r" \\",
    ]
    rows = {}
    for group, features in REFERENCE_GROUPS.items():
        measure = GROUP_MEASURES.get(group)
        title = f"{group} ({measure})" if measure else group
        lines += [
            r"\midrule",
            rf"\multicolumn{{{len(LABELS) + columns}}}{{@{{}}l}}{{{title}}} \\",
            r"\midrule",
        ]
        for feature, label, symbol, factor, unit, decimals in features:
            values = reference.loc[horizons, feature] / factor
            rows[(group, label)] = values
            cells = [label, symbol, unit, *(fixed(value, decimals) for value in values)]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    frame = pd.DataFrame(rows).T
    frame.index.names = ["group", "feature"]

    return "\n".join(lines) + "\n", frame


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
    """The targeted features of costs, emissions, land use, inequality and imports."""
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


def fixed(value: float, decimals: int) -> str:
    """A value with a fixed number of decimals, a rounded zero without its sign."""
    if not np.isfinite(value):
        return MISSING
    text = f"{value:.{decimals}f}"
    if float(text) == 0:
        text = f"{0:.{decimals}f}"

    return rf"\num{{{text}}}"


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
