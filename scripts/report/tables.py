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
    per_slack,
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
# The note under an objective table, the marks explained only where the table sets them
NOTE: str = r"Feature changes relative to the magnitude of the cost-optimal value"
DAGGER_NOTE: str = (
    r"\textsuperscript{\dag}\,whole relative slack spent, although a larger relative "
    r"slack would not improve the targeted objective"
)
MISSING_NOTE: str = MISSING + " not solved"

BILLION_EUROS: str = r"\unit{\mrd\eur\per\annum}"
MEGATONNES: str = r"\unit{\mega\tonne\carbondioxide\per\annum}"
TERAWATTHOURS: str = r"\unit{\tera\watthour\per\annum}"
GIGAWATTS: str = r"\unit{\giga\watt}"
GIGAWATTHOURS: str = r"\unit{\giga\watthour}"
# The features the objectives target, grouped as in chapter 3 but with the emissions
# and the land use together as environmental impacts, each with its row label, its
# symbol in chapter 3, the factor a value is divided by, the unit it is then written in
# and the decimals it is written with
GINI: str = r"\(\varPhi_{\text{ineq},\text{DE},a}\)"
IMPORTS: str = r"\(\varPhi_{\text{imp},\text{DE},a}\)"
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
        ("capex", "Annualized capital costs", r"\(C_{a,\text{DE}}\)", 1e9, BILLION_EUROS, 1),
        ("opex", "Annual operational costs", r"\(O_{a,\text{DE}}\)", 1e9, BILLION_EUROS, 1),
    ],
    "Environmental impacts": [
        (
            "co2_emissions",
            "Carbon dioxide emissions",
            r"\(M_{\ce{CO2},a,\text{DE}}\)",
            1e6,
            MEGATONNES,
            0,
        ),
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
        ("imports_PE_net_carrier", "All carriers", IMPORTS, 1e6, TERAWATTHOURS, 0),
        (
            "imports_PE_fossil_net_carrier",
            "Fossil carriers",
            IMPORTS,
            1e6,
            TERAWATTHOURS,
            0,
        ),
        (
            "imports_PE_electricity_net_carrier",
            "Electricity",
            IMPORTS,
            1e6,
            TERAWATTHOURS,
            0,
        ),
        # No objective targets them; hydrogen, methanol, and renewable gas and oil,
        # which holds biomethane besides synthetic methane
        (
            "imports_PE_synfuel_net_carrier",
            "Non-fossil fuels",
            IMPORTS,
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
# The measure a group's dimensionless rows share, named in its title row, with the note
# under the table that explains it; the maximum (n - 1)/n of the seven German nodes
GROUP_MEASURES: dict[str, tuple[str, str]] = {
    "Regional inequality": (
        "Gini coefficient",
        r"Gini coefficient of the shares of the seven German nodes (\cref{eq:gini}): "
        r"\num{0} for equal shares, up to \(6/7 \approx \num{0.86}\) if a single node "
        r"has a nonzero share.",
    ),
}
# A period column as in the setup table of chapter 3: centered, all periods equally
# wide, so that a title spanning them sits at their middle, and wide enough for the
# six-digit land values in small type
PERIOD_COLUMN: str = r">{\centering\arraybackslash}p{3.25em}"
# The space between two columns, narrower than the default of two \tabcolsep
GAP: str = r"@{\hspace{6pt}}"
# The notes on the emissions row: what the model counts, and how a negative value reads
CO2_NOTE: str = (
    r"Carbon dioxide only, since PyPSA-DE models no other greenhouse gases"
    r" (\cref{f:sssec:pypsa_de})."
)
NEGATIVE_NOTE: str = (
    r"Negative value: net removal of carbon dioxide from the atmosphere by direct air"
    r" capture with storage."
)
# The note on the change column, of the first and the last period
CHANGE_NOTE: str = "Change from {first} to {last} relative to the {first} value."


def table(func: Callable) -> Callable:
    TABLES[func.__name__] = func
    return func


@table
def reference_features(results: Results) -> tuple[str, pd.DataFrame]:
    """
    Every feature a targeted objective moves, and the imports of non-fossil fuels, as
    the cost optimum holds them in each investment period: the values the changes of
    the objective tables are read against. The last column holds the change from the
    first to the last period, relative to the magnitude of the first.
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
    first, last = horizons[0], horizons[-1]
    columns = len(horizons)
    width = len(LABELS) + columns + 1
    notes = []

    def mark(note: str) -> str:
        """The tag of a note under the table, the notes lettered in reading order."""
        tag = chr(ord("a") + len(notes))
        notes.append(rf"\item[{tag}] {note}")
        return rf"\tnote{{{tag}}}"

    labels = [r"\multirow{2}{*}[-0.55ex]{" + label + "}" for label in LABELS]
    lines = [
        r"\begin{threeparttable}",
        # Small type, so that the features keep their width beside the change column
        r"\small",
        r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X"
        + f"{GAP}l{GAP}l{GAP}*{{{columns}}}{{{PERIOD_COLUMN}{GAP}}}c@{{}}}}",
        r"\toprule",
        " & ".join(labels)
        + rf" & \multicolumn{{{columns}}}{{c{GAP}}}{{Investment period~\(a\)}}"
        + " & Change"
        + mark(CHANGE_NOTE.format(first=first, last=last))
        + r" \\",
        rf"\cmidrule(lr){{{len(LABELS) + 1}-{len(LABELS) + columns}}}"
        + rf" \cmidrule(lr){{{width}-{width}}}",
        " & " * len(LABELS)
        + " & ".join(str(h) for h in horizons)
        + r" & \unit{\percent} \\",
    ]
    rows = {}
    for group, features in REFERENCE_GROUPS.items():
        title = group
        if group in GROUP_MEASURES:
            measure, note = GROUP_MEASURES[group]
            title += f" ({measure}){mark(note)}"
        title = rf"\multicolumn{{{width}}}{{@{{}}l}}{{{title}}}"
        lines += [r"\midrule", title + r" \\", r"\midrule"]
        for feature, label, symbol, factor, unit, decimals in features:
            values = reference.loc[horizons, feature] / factor
            change = (values[last] - values[first]) / abs(values[first])
            rows[(group, label)] = {**values, "change / %": 100 * change}
            if feature == "co2_emissions":
                note = CO2_NOTE
                if (values < 0).any():
                    # Read as Table 3.1 reads its negative share
                    note += " " + NEGATIVE_NOTE
                label += mark(note)
            cells = [label, symbol, unit, *(fixed(value, decimals) for value in values)]
            cells.append(percent_change(change))
            lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{tablenotes}",
        r"\footnotesize",
        *notes,
        r"\end{tablenotes}",
        r"\end{threeparttable}",
    ]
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
def objectives_features(results: Results) -> dict[str, tuple]:
    """
    The targeted features of costs, emissions, land use, inequality and imports, a
    table per slack, see `per_slack`.
    """
    return per_slack(results, objectives_features_at)


def objectives_features_at(results: Results, slack: str) -> tuple[str, pd.DataFrame]:
    """The targeted features of costs, emissions, land use, inequality and imports."""
    return objective_table(results, FEATURE_OBJECTIVES, [slack])


@table
def objectives_flexibility(results: Results) -> dict[str, tuple]:
    """
    The capacities spanning the design space, a table per slack, see `per_slack`.
    """
    return per_slack(results, objectives_flexibility_at)


def objectives_flexibility_at(results: Results, slack: str) -> tuple[str, pd.DataFrame]:
    """The capacities spanning the design space."""
    return objective_table(results, FLEXIBILITY_OBJECTIVES, [slack])


def objective_table(
    results: Results,
    objectives: dict[str, tuple[str, str]],
    slacks: list[str] | None = None,
) -> tuple[str, pd.DataFrame]:
    """
    What every objective found at `slacks`, every slack of the study unless given, per
    investment period: how far it moved the feature it targets off the cost optimum
    and how much of Germany's costs it spent for it, with the periods marked where it
    spent the whole slack although the German row limits nothing there. A run that did
    not solve reads as missing. A table of one slack leaves out the column naming it.
    """
    frame = results.features("DE")
    row = results.cost_row("DE")
    study = results.study
    horizons = study.x
    slacks = sorted(slacks or study.slacks, key=float)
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
    per_slack = len(slacks) > 1
    labels = ["Objective", r"\(\upvarepsilon_\text{DE}\)"][: 1 + per_slack]
    lead = len(labels)
    # With one row each, the objectives take the room of the slack column and the numbers
    # sit closer, as in `reference_features`, so that a name breaks without hyphens
    if per_slack:
        layout = "Xl" + "r" * 2 * columns
    else:
        layout = r">{\raggedright\arraybackslash}X" + f"*{{{2 * columns}}}{{{GAP}r}}"
    spans = (
        " &" * lead
        + rf" \multicolumn{{{columns}}}{{c}}{{Feature change / \unit{{\percent}}}}"
        + rf" & \multicolumn{{{columns}}}{{c}}{{Cost increase / \unit{{\percent}}}} \\"
    )
    lines = [
        rf"\begin{{tabularx}}{{\textwidth}}{{@{{}}{layout}@{{}}}}",
        r"\toprule",
        spans,
        rf"\cmidrule(lr){{{lead + 1}-{lead + columns}}}"
        rf" \cmidrule(l){{{lead + 1 + columns}-{lead + 2 * columns}}}",
        " & ".join(labels + [str(h) for h in horizons * 2]) + r" \\",
        r"\midrule",
    ]
    daggered = missing = False
    for i, (objective, (_, label)) in enumerate(objectives.items()):
        if i and per_slack:
            lines.append(r"\addlinespace")
        for j, slack in enumerate(slacks):
            if not per_slack:
                cells = [label]
            elif j == 0:
                cells = [
                    rf"\multirow{{{len(slacks)}}}{{=}}{{{label}}}",
                    slack_percent(slack),
                ]
            else:
                cells = ["", slack_percent(slack)]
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
                daggered |= marked
                cells.append(
                    cost_increase(run[("cost", horizon)]) + (DAGGER if marked else "")
                )
            missing |= MISSING in cells
            lines.append(" & ".join(cells) + r" \\")
    note = "; ".join(
        [NOTE]
        + ([DAGGER_NOTE] if daggered else [])
        + ([MISSING_NOTE] if missing else [])
    )
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\par\smallskip",
        rf"{{\footnotesize\raggedright {note}.\par}}",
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
