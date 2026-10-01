# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The figures of the report, one function each, returning the figure and the frame drawn.
"""

import itertools
import textwrap
from collections.abc import Callable

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib import lines as mlines

from scripts._helpers import rename_techs
from scripts.mga.hull import SLICE_LEVELS, flexibility, hull_polygon
from scripts.mga.plot import slack_style
from scripts.report.data import OPTIMUM, Results, envelope, explored, optimum
from scripts.report.style import (
    TEXT_HEIGHT,
    TEXT_WIDTH,
    axis_label,
    in_report_unit,
    slack_tex,
    subplots,
)

FIGURES: dict[str, Callable] = {}
# Figures of too many points to set as pgf, written as pdf in the thesis fonts instead
PDF_FIGURES: set[str] = set()

CAPACITIES: dict[str, str] = {
    "capac_pv": "PV",
    "capac_wind": "Wind",
    "capac_H2_El": "Electrolysis",
    "capac_turbine": "Turbines",
    "capac_battery": "Batteries",
}
# The features of Table 4.1 but the capacities, in its order, each with its panel title,
# its symbol in chapter 3, the factor a value is divided by and the unit it is then
# written in, none for the Gini coefficients
GINI: str = r"$\varPhi_{\text{ineq},\text{DE},a}$"
IMPORTS: str = r"$\varPhi_{\text{imp},\text{DE},a}$"
BILLION_EUROS: str = r"\unit{\mrd\eur\per\annum}"
TERAWATTHOURS: str = r"\unit{\tera\watthour\per\annum}"
FEATURE_PANELS: dict[str, tuple[str, str, float, str | None]] = {
    "cost": ("Total annualized costs", r"$\text{TAC}_{a,\text{DE}}$", 1e9, BILLION_EUROS),
    "capex": ("Capital costs", r"$C_{a,\text{DE}}$", 1e9, BILLION_EUROS),
    "opex": ("Operational costs", r"$O_{a,\text{DE}}$", 1e9, BILLION_EUROS),
    "co2_emissions": (
        r"Carbon dioxide emissions",
        r"$M_{\ce{CO2},a,\text{DE}}$",
        1e6,
        r"\unit{\mega\tonne\per\annum}",
    ),
    "land": (
        "Claimed land",
        r"$\varPhi_{\text{land},\text{DE},a}$",
        1e3,
        r"\qty{e3}{\square\kilo\metre}",
    ),
    "inequality_investment_capita_gini": ("Inequality of investments", GINI, 1.0, None),
    "inequality_onwind_yield_gini": ("Inequality of onshore wind", GINI, 1.0, None),
    "inequality_land_yield_gini": ("Inequality of land use", GINI, 1.0, None),
    "imports_PE_net_carrier": ("Imports of all carriers", IMPORTS, 1e6, TERAWATTHOURS),
    "imports_PE_fossil_net_carrier": ("Fossil imports", IMPORTS, 1e6, TERAWATTHOURS),
    "imports_PE_electricity_net_carrier": (
        "Electricity imports",
        IMPORTS,
        1e6,
        TERAWATTHOURS,
    ),
}
COST_OPTIMAL: str = "cost optimal"
PERIOD: str = r"Investment period $a$"  # the axis of the horizons, without a unit
READING_SLACK: str = "0.05"  # the slack chapter 4 reads the alternatives at
# The axes of the design space of chapter 3, the annualized investments in the
# technologies of the design flexibility, in its order and named as `capacity_bands`
INVESTMENTS: dict[str, str] = {
    "invest_pv": CAPACITIES["capac_pv"],
    "invest_wind": CAPACITIES["capac_wind"],
    "invest_H2_El": CAPACITIES["capac_H2_El"],
    "invest_turbine": CAPACITIES["capac_turbine"],
    "invest_battery": CAPACITIES["capac_battery"],
}
FLEXIBILITY: str = "flex_investment"  # the design flexibility of a pathway
FLEXIBILITY_MAP: str = "Blues"  # one hue, apart from the oranges of the slacks
# One colour per investment period, every pair far apart, since all periods share a
# panel: green, blue, purple and red, in the order of their hues, chosen in OKLCH apart
# from the oranges of the slacks to keep the closest pair as far apart as possible;
# every pair at least 31 apart in OKLab (x 100) under normal vision and 15 under each
# simulated colour blindness, each at least 3:1 against white
PERIOD_COLORS: list[str] = ["#799f12", "#0548ab", "#ca41fc", "#ab0c1d"]
# The objectives of a table, each with the feature it targets and its row label
FEATURE_OBJECTIVES: dict[str, tuple[str, str]] = {
    "min-capex": ("capex", r"Min.\ capital costs"),
    "min-opex": ("opex", r"Min.\ operational costs"),
    "min-co2_emissions": ("co2_emissions", r"Min.\ \ce{CO2} emissions"),
    "min-land": ("land", r"Min.\ land use"),
    "min-inequality_investment_capita_quadratic": (
        "inequality_investment_capita_gini",
        r"Min.\ inequality of investments",
    ),
    "min-inequality_onwind_yield_quadratic": (
        "inequality_onwind_yield_gini",
        r"Min.\ inequality of onshore wind",
    ),
    "min-inequality_land_yield_quadratic": (
        "inequality_land_yield_gini",
        r"Min.\ inequality of land use",
    ),
    "min-imports_PE_net_carrier": (
        "imports_PE_net_carrier",
        r"Min.\ imports of all carriers",
    ),
    "min-imports_PE_fossil_net_carrier": (
        "imports_PE_fossil_net_carrier",
        r"Min.\ fossil imports",
    ),
    "min-imports_PE_electricity_net_carrier": (
        "imports_PE_electricity_net_carrier",
        r"Min.\ electricity imports",
    ),
}
FLEXIBILITY_OBJECTIVES: dict[str, tuple[str, str]] = {
    "min-capac_pv": ("capac_pv", r"Min.\ PV capacity"),
    "max-capac_pv": ("capac_pv", r"Max.\ PV capacity"),
    "max-output_pv": ("output_pv", r"Max.\ PV generation"),
    "min-capac_wind": ("capac_wind", r"Min.\ wind capacity"),
    "max-capac_wind": ("capac_wind", r"Max.\ wind capacity"),
    "max-output_wind": ("output_wind", r"Max.\ wind generation"),
    "min-capac_H2_El": ("capac_H2_El", r"Min.\ electrolysis capacity"),
    "max-capac_H2_El": ("capac_H2_El", r"Max.\ electrolysis capacity"),
    "min-capac_turbine": ("capac_turbine", r"Min.\ turbine capacity"),
    "max-capac_turbine": ("capac_turbine", r"Max.\ turbine capacity"),
    "min-capac_battery": ("capac_battery", r"Min.\ battery capacity"),
    "max-capac_battery": ("capac_battery", r"Max.\ battery capacity"),
}

# The technologies of the cost summary, see `rename_techs`, folded into what a page
# holds, each group coloured after the carrier it names first. A stack holds them in
# this order from the bottom: the groups that grow over the pathway, those that
# decline, and synthetic fuels and carbon capture and storage on top
COST_GROUPS: dict[str, tuple[str, list[str]]] = {
    # Run-of-river, reservoirs and pumped hydro storage, see `rename_techs`; at the
    # bottom of a stack, since it stays the same over the pathway
    "hydroelectricity": ("hydroelectricity", ["hydroelectricity"]),
    # The technologies of the design-flexibility features first
    "PV": ("solar", ["solar PV", "solar rooftop", "solar-hsat"]),
    "onshore wind": ("onshore wind", ["onshore wind"]),
    "offshore wind": (
        "offshore wind",
        ["offshore wind", "offshore wind (AC)", "offshore wind (DC)"],
    ),
    "batteries": ("battery storage", ["battery storage"]),
    "electrolysis": ("H2 Electrolysis", ["H2 Electrolysis"]),
    # The technologies of the turbine feature, capac_turbine, split by fuel
    "hydrogen turbines": ("H2 OCGT", ["H2 OCGT", "H2 CCGT"]),
    "gas turbines": ("OCGT", ["OCGT", "CCGT"]),
    "hydrogen storage and pipelines": (
        "H2 Store",
        [
            "H2 Store",
            "H2 pipeline",
            "H2 pipeline (Kernnetz)",
            "H2 pipeline retrofitted",
        ],
    ),
    "fuel cells": ("H2 Fuel Cell", ["H2 Fuel Cell"]),
    "power grid": (
        "transmission lines",
        ["transmission lines", "electricity distribution grid"],
    ),
    "heat pumps": ("heat pump", ["air heat pump", "ground heat pump"]),
    # What declines over the pathway
    "CHP": ("CHP", ["CHP"]),
    "biomass": (
        "biomass",
        [
            "solid biomass",
            "biogas",
            "biomass boiler",
            "unsustainable solid biomass",
            "unsustainable bioliquids",
            "unsustainable biogas",
            "solid biomass for industry",
            "solid biomass for industry CC",
        ],
    ),
    # Coloured after the heat vents, since the gas boilers share the orange of gas
    "other heating (boilers, resistive heaters, heat storage)": (
        "heat vent",
        [
            "heat vent",
            "gas boiler",
            "oil boiler",
            "resistive heater",
            "solar thermal",
            "hot water storage",
            "water pits",
            "water pits charger",
            "water pits discharger",
        ],
    ),
    # The power plants in the capital costs, their fuel in the operational ones
    "coal and lignite": ("coal", ["coal", "lignite"]),
    # The fuels bought at German nodes, gas below oil and away from the red of carbon
    # capture; the gas and oil stores go to the rest
    "natural gas": ("gas", ["gas primary"]),
    "oil": ("oil", ["oil primary"]),
    # On top, since they grow while the groups below them decline
    "synthetic fuels": (
        "Fischer-Tropsch",
        [
            "Fischer-Tropsch",
            "methanolisation",
            "methanol",
            "methanation",
            "Haber-Bosch",
            "SMR",
            "SMR CC",
            "ammonia cracker",
            "ammonia store",
            "biomass to liquid",
            "biomass to liquid CC",
            "renewable gas",
            "renewable oil",
        ],
    ),
    "carbon capture and storage": (
        "DAC",
        [
            "DAC",
            "CO2 sequestration",
            "co2 sequestered",
            "process emissions CC",
            "gas for industry CC",
        ],
    ),
}
OTHER: str = "other"
OTHER_COLOR: str = "#999999"
# A group whose bars stay below this share of the tallest stack, about a point of the
# axis, cannot be read
THIN: float = 0.004
LEGEND_WIDTH: int = 32  # characters of a group's legend entry before it breaks
COST_GROUP: dict[str, str] = {
    technology: group
    for group, (_, technologies) in COST_GROUPS.items()
    for technology in technologies
}
# What only an energy balance holds beyond the cost groups, by the carriers of its flows;
# the vehicles take a colour of their own, the lime of the workflow being the batteries'
DEMAND: str = "electricity demand"  # every load
EXCHANGE: str = "imports and exports"
BALANCE_GROUPS: dict[str, tuple[str, list[str]]] = {
    DEMAND: ("electricity", []),
    "electric vehicles": ("#00bcd4", ["BEV charger", "V2G"]),
    EXCHANGE: ("DC", ["AC", "DC"]),  # the cross-border lines and links
}
BALANCE_GROUP: dict[str, str] = {
    carrier: group
    for group, (_, carriers) in BALANCE_GROUPS.items()
    for carrier in carriers
}
BALANCE_ORDER: list[str] = [DEMAND, "electric vehicles", *COST_GROUPS, EXCHANGE, OTHER]
# English, whatever the locale the figures are drawn in
MONTHS: list[str] = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def figure(func: Callable) -> Callable:
    FIGURES[func.__name__] = func
    return func


def pdf_figure(func: Callable) -> Callable:
    PDF_FIGURES.add(func.__name__)
    return figure(func)


def group_of(technology: str) -> str:
    return COST_GROUP.get(technology, OTHER)


def balance_group(component: str, carrier: str) -> str:
    """The group of a flow into or out of the electricity buses, see `electricity_balance`."""
    if component == "Load":
        return DEMAND

    return BALANCE_GROUP.get(carrier) or group_of(rename_techs(carrier))


def by_group(costs: pd.DataFrame) -> pd.DataFrame:
    """Costs of a column per technology folded into the groups, in their order."""
    groups = costs.columns.map(group_of)

    return costs.T.groupby(groups).sum().T.reindex(columns=[*COST_GROUPS, OTHER])


def group_color(group: str, colors: dict[str, str]) -> str:
    """
    The colour of the carrier a group names first, or the colour it names itself, grey
    for what no group holds.
    """
    groups = COST_GROUPS | BALANCE_GROUPS
    if group not in groups:
        return OTHER_COLOR
    key = groups[group][0]

    return colors.get(key, key)


@figure
def capacity_bands(results: Results):
    """
    The German capacities over the pathway: the envelope every slack spans around the
    cost optimum, one panel per capacity.
    """
    frame = results.features("DE")
    study = results.study
    units = results.units
    fig, axes = subplots(height=0.85 * TEXT_WIDTH, nrows=3, ncols=2, sharex=True)
    drawn = []

    for ax, (feature, title) in zip(axes.flat, CAPACITIES.items()):
        factor, unit = in_report_unit(units.get(feature))
        drawn += draw_bands(ax, frame, feature, factor, study)
        ax.set_title(title)
        ax.set_ylabel(axis_label("Capacity", unit))

    # The legend takes the last panel, so the one above it carries the years
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes[-1, -1].axis("off")
    axes[-1, -1].legend(handles, labels, loc="center")
    axes[-2, -1].tick_params(labelbottom=True)
    for ax in (axes[-1, 0], axes[-2, -1]):
        ax.set_xlabel(PERIOD)

    return fig, pd.concat(drawn).set_index(["feature", "slack"], append=True)


@figure
def feature_bands(results: Results):
    """
    The German features of chapter 3 over the pathway: the envelope every slack spans
    around the cost optimum, one row per feature family and one panel per feature.
    """
    frame = results.features("DE")
    study = results.study
    fig, axes = subplots(height=1.15 * TEXT_WIDTH, nrows=4, ncols=3, sharex=True)
    drawn = []

    # The panels in the rows of their families; the emissions and the land leave the
    # last panel of their row to the legend
    slots = [*axes[0], *axes[1, :2], *axes[2], *axes[3]]
    for ax, (feature, (title, symbol, factor, unit)) in zip(
        slots, FEATURE_PANELS.items()
    ):
        drawn += draw_bands(ax, frame, feature, factor, study)
        ax.set_title(title)
        ax.set_ylabel(axis_label(symbol, unit) if unit else symbol)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, -1].axis("off")
    axes[1, -1].legend(handles, labels, loc="center")
    for ax in axes[-1]:
        ax.set_xlabel(PERIOD)

    return fig, pd.concat(drawn).set_index(["feature", "slack"], append=True)


def draw_bands(ax, frame: pd.DataFrame, feature: str, factor: float, study) -> list:
    """The envelope of every slack and the cost optimum on top, divided by `factor`."""
    drawn = []
    for slack in study.slacks:
        band = envelope(frame, feature, slack) / factor
        ax.fill_between(
            band.index,
            band["min"],
            band["max"],
            label=slack_tex(slack),
            **slack_style(slack, study.slack_range),
        )
        drawn.append(band.assign(feature=feature, slack=slack))
    reference = optimum(frame)[feature] / factor
    ax.plot(
        reference.index,
        reference,
        color="black",
        marker="x",
        label=COST_OPTIMAL,
        zorder=3,
    )
    ax.set_xticks(study.x)

    return drawn


@figure
def design_space(results: Results, slack: str = READING_SLACK):
    """
    The design space of chapter 3 at `slack` projected onto every pair of its
    technologies, after Figure S7 of van Greevenbroek et al. (2025), over the
    annualized investments of each period, see `draw_design_space`.
    """
    points = explored(results.features("DE"), slack)[list(INVESTMENTS)].dropna() / 1e9
    quantity = r"Annualized investment $u_{p,a,s}$"

    return draw_design_space(points, results.study.x, quantity), points


@figure
def design_space_cumulative(results: Results) -> dict[str, tuple]:
    """`design_space_cumulative_at` at every slack of the study, see `per_slack`."""
    return per_slack(results, design_space_cumulative_at)


def design_space_cumulative_at(results: Results, slack: str):
    """
    `design_space` over the cumulative capital costs of the technologies: what a
    pathway has spent on the fleet of a technology up to and including a period, the
    annualized capital costs of every period weighted by the years it stands for, see
    `cumulative`, so that a later period lies further out than an earlier one.
    """
    capital = explored(results.capital_costs("DE"), slack)[list(INVESTMENTS)]
    points = cumulative(capital.dropna(), results.study.x) / 1e9
    quantity = "Cumulative capital costs"

    return (
        draw_design_space(points, results.study.x, quantity, r"\unit{\mrd\eur}"),
        points,
    )


def per_slack(results: Results, draw: Callable) -> dict[str, tuple]:
    """
    What `draw` makes of every slack of the study, a figure or a table, each under
    its name and the percentage of the slack, the decimal point written as an
    underscore, such as `_2_5`.
    """
    return {
        f"{float(slack) * 100:g}".replace(".", "_"): draw(results, slack)
        for slack in results.study.slacks
    }


def cumulative(frame: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """
    The annual values of every run summed over the periods up to each horizon, each
    period weighted by the years it stands for, until the next period and the last as
    long as the one before, the years weighting of chapter 2.
    """
    following = [*horizons[1:], 2 * horizons[-1] - horizons[-2]]
    years = pd.Series(np.subtract(following, horizons), horizons)
    weighted = frame.mul(years, axis=0, level="horizon").sort_index()

    return weighted.groupby(level=["objective", "slack"]).cumsum()


def draw_design_space(
    points: pd.DataFrame,
    horizons: list[int],
    quantity: str,
    unit: str = BILLION_EUROS,
):
    """
    A full grid of one panel per pair of technologies, the outline of the convex hull
    of the explored pathways in each investment period and the cost optimum of each
    period marked; the diagonal holds the range of a technology alone. A technology
    keeps one scale in its column and its row, `quantity` names what the axes measure
    in `unit`.
    """
    dims = list(INVESTMENTS)
    colors = PERIOD_COLORS[: len(horizons)]
    limits = 1.05 * points.max()

    size = len(dims)
    fig, axes = subplots(
        height=1.1 * TEXT_WIDTH, nrows=size, ncols=size, sharex="col", sharey="row"
    )
    # Both axes run through the technologies in the same order, x from the left and y
    # from the bottom as in the reference, so the diagonal rises to the right
    for row, column in np.ndindex(size, size):
        ax = axes[row, column]
        x, y = dims[column], dims[size - 1 - row]
        if x == y:
            # The range of the technology, on the line where both axes agree, an
            # earlier and mostly narrower period on top of a later one
            for i, (horizon, color) in enumerate(zip(horizons, colors)):
                at = points.xs(horizon, level="horizon")
                span = [at[x].min(), at[x].max()]
                ax.plot(span, span, color=color, linewidth=1.2, zorder=3 - 0.1 * i)
        else:
            draw_hulls(ax, points, x, y, horizons)
        ax.set_xlim(0, limits[x])
        ax.set_ylim(0, limits[y])
        # Wrapped, so that the long names keep the panels of equal size
        if row == size - 1:
            ax.set_xlabel(textwrap.fill(INVESTMENTS[x], 12))
        if column == 0:
            ax.set_ylabel(textwrap.fill(INVESTMENTS[y], 16))

    fig.supylabel(axis_label(quantity, unit), fontsize="medium")
    period_legend(fig, axes[-1, 1], horizons, axis_label(quantity, unit))

    return fig


@figure
def feature_space_cumulative(results: Results) -> dict[str, tuple]:
    """`feature_space_cumulative_at` at every slack of the study, see `per_slack`."""
    return per_slack(results, feature_space_cumulative_at)


def feature_space_cumulative_at(results: Results, slack: str):
    """
    The features of chapter 3 at `slack` against the cumulative capital costs of the
    technologies of `design_space_cumulative`: a row per feature, in the order of
    `feature_bands`, a column per technology, the outline of the convex hull of the
    explored pathways in each investment period and the cost optimum of each period
    marked. A feature keeps one scale in its row, around the values it takes.
    """
    horizons = results.study.x
    capital = explored(results.capital_costs("DE"), slack)[list(INVESTMENTS)]
    technologies = cumulative(capital.dropna(), horizons) / 1e9
    factors = pd.Series({f: factor for f, (_, _, factor, _) in FEATURE_PANELS.items()})
    features = explored(results.features("DE"), slack)[list(FEATURE_PANELS)] / factors
    points = technologies.join(features, how="inner").dropna()
    limits = 1.05 * technologies.max()

    columns, rows = list(INVESTMENTS), list(FEATURE_PANELS)
    fig, axes = subplots(
        height=0.9 * TEXT_HEIGHT,
        nrows=len(rows),
        ncols=len(columns),
        sharex="col",
        sharey="row",
    )
    for (row, y), (column, x) in itertools.product(enumerate(rows), enumerate(columns)):
        ax = axes[row, column]
        draw_hulls(ax, points, x, y, horizons)
        ax.set_xlim(0, limits[x])
        if row == len(rows) - 1:
            ax.set_xlabel(textwrap.fill(INVESTMENTS[x], 12))
        if column == 0:
            # Across, since a row is too low for its name written upward
            title, _, _, unit = FEATURE_PANELS[y]
            name = textwrap.fill(title, 16)
            ax.set_ylabel(
                name + ("\n/ " + unit if unit else ""),
                rotation=0,
                ha="right",
                va="center",
            )

    quantity = axis_label("Cumulative capital costs", r"\unit{\mrd\eur}")
    period_legend(fig, axes[-1, 0], horizons, quantity)

    return fig, points


def draw_hulls(ax, points: pd.DataFrame, x: str, y: str, horizons: list[int]):
    """
    The outline of the convex hull of the explored pathways in the plane of `x` and
    `y`, one per investment period, and the cost optimum of each period marked.
    """
    for horizon, color in zip(horizons, PERIOD_COLORS):
        at = points.xs(horizon, level="horizon")
        outline = hull_polygon(at[[x, y]])
        # Closed, unless the pathways of the period lie on a line
        closed = (
            pd.concat([outline, outline.iloc[:1]]) if len(outline) > 2 else outline
        )
        ax.plot(closed[x], closed[y], color=color, linewidth=1.2, label=str(horizon))
        ax.plot(
            at.loc[OPTIMUM, x],
            at.loc[OPTIMUM, y],
            linestyle="none",
            marker="x",
            color=color,
            zorder=3,
        )


def period_legend(fig, ax, horizons: list[int], quantity: str):
    """
    The periods, and the cost optimum of each, below the grid in place of a label of
    the x axes, which the legend would overlap; `quantity` names what the x axes
    measure.
    """
    handles, labels = ax.get_legend_handles_labels()
    marker = mlines.Line2D([], [], linestyle="none", marker="x", color="black")
    fig.legend(
        [*handles, marker],
        [*labels, COST_OPTIMAL],
        loc="outside lower center",
        ncols=len(horizons) + 1,
        title=quantity + r", investment period $a$",
        title_fontsize="medium",
    )


@figure
def design_flexibility_curves(results: Results) -> dict[str, tuple]:
    """`design_flexibility_curves_at` at every slack of the study, see `per_slack`."""
    return per_slack(results, design_flexibility_curves_at)


def design_flexibility_curves_at(results: Results, slack: str):
    """
    The design flexibility of chapter 3 with one technology fixed, after Figure 5 of
    van Greevenbroek et al. (2025): a row per investment period and a column per
    technology, the indicator over the annualized capital costs of the installed
    capacities the technology is fixed at, cut off where it reaches zero, and the cost
    optimum marked where the indicator of a pathway is read, see `cloud_flexibility`.
    """
    horizons = results.study.x
    dims = list(INVESTMENTS)
    points = explored(results.capital_costs("DE"), slack)[dims].dropna()

    fig, axes = subplots(
        height=0.85 * TEXT_WIDTH,
        nrows=len(horizons),
        ncols=len(dims),
        sharex="col",
        sharey=True,
    )
    drawn = []
    for (row, horizon), (column, dim) in itertools.product(
        enumerate(horizons), enumerate(dims)
    ):
        ax = axes[row, column]
        cloud = points.xs(horizon, level="horizon")
        curve = flexibility(cloud, dim, SLICE_LEVELS)
        curve.index = curve.index / 1e9
        spanned = cut_off(curve)
        ax.plot(spanned.index, spanned, color=PERIOD_COLORS[row])
        at = cloud.loc[OPTIMUM, dim] / 1e9
        ax.plot(
            at,
            np.interp(at, curve.index, curve),
            linestyle="none",
            marker="x",
            color="black",
            label=COST_OPTIMAL,
            zorder=3,
        )
        drawn.append(
            spanned.rename_axis("fixed")
            .rename("flexibility")
            .reset_index()
            .assign(horizon=horizon, technology=dim)
        )
        if row == 0:
            ax.set_title(INVESTMENTS[dim])
        if column == 0:
            ax.set_ylabel(str(horizon))
    axes[0, 0].set_ylim(0, 1.05)
    axes[0, 0].set_yticks([0, 0.5, 1])

    fig.supylabel(r"Design flexibility $\psi_{a,s}$", fontsize="medium")
    # The marker below the grid, titled by what the x axes measure, which a label of
    # the figure would overlap
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles[:1],
        labels[:1],
        loc="outside lower center",
        title=axis_label(r"Fixed annualized capital costs $\xi$", BILLION_EUROS),
        title_fontsize="medium",
    )

    return fig, pd.concat(drawn).set_index(["horizon", "technology", "fixed"])


def cut_off(curve: pd.Series) -> pd.Series:
    """
    The stretch of a curve the study still spans something over, ends included, the
    way `plot_flexibility` cuts it.
    """
    inside = curve[curve > 0]
    if inside.empty:
        return inside

    return curve.loc[inside.index[0] : inside.index[-1]]


@figure
def design_flexibility(results: Results) -> dict[str, tuple]:
    """`design_flexibility_at` at every slack of the study, see `per_slack`."""
    return per_slack(results, design_flexibility_at)


def design_flexibility_at(results: Results, slack: str):
    """
    The design flexibility of chapter 3 of the cost optimum and every alternative found
    at `slack`, per investment period and in the order of `cost_bars`: the indicator
    read at the investments of each pathway in the design space of that slack.
    """
    flexibility = results.features("DE")[FLEXIBILITY].unstack("horizon")
    horizons = results.study.x
    # The optimum is measured against every slack apart, see `cost_optimal_pathway`
    runs = {("", slack): COST_OPTIMAL} | {
        (objective, slack): label
        for objective, (_, label) in (
            FEATURE_OBJECTIVES | FLEXIBILITY_OBJECTIVES
        ).items()
    }
    drawn = flexibility.reindex(list(runs))[horizons]
    values = drawn.to_numpy(dtype=float)

    fig, ax = subplots(width=0.8, height=0.9 * TEXT_WIDTH)
    colors = colormaps[FLEXIBILITY_MAP]
    mesh = ax.pcolormesh(
        values, cmap=colors, vmin=0, vmax=1, edgecolors="white", linewidth=0.5
    )
    for (row, column), value in np.ndenumerate(values):
        if not np.isfinite(value):
            # A run that did not solve, marked as the tables mark it
            ax.text(column + 0.5, row + 0.5, "--", ha="center", va="center")
            continue
        red, green, blue, _ = colors(value)
        dark = 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
        ax.text(
            column + 0.5,
            row + 0.5,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if dark else "black",
        )
    ax.set_xticks(np.arange(len(horizons)) + 0.5, horizons)
    ax.set_yticks(np.arange(len(runs)) + 0.5, list(runs.values()))
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(PERIOD)
    ax.tick_params(length=0)
    ax.grid(visible=False)
    # The cost optimum, the targeted features and the capacities apart
    for boundary in (1, 1 + len(FEATURE_OBJECTIVES)):
        ax.axhline(boundary, color="white", linewidth=3)
    bar = fig.colorbar(
        mesh, ax=ax, label=r"Design flexibility $\varPsi_{p,a}$", aspect=40
    )
    # A long colorbar is rasterized, which pgf writes as an image beside the figure that
    # the thesis does not find
    bar.solids.set_rasterized(False)

    return fig, drawn


@figure
def cost_bars(results: Results, slack: str = READING_SLACK):
    """
    Germany's annual costs per investment period, stacked by technology group: the cost
    optimum over every alternative found at `slack`, one panel per period.
    """
    costs = results.costs("DE") / 1e9
    colors = results.tech_colors
    horizons = results.study.x
    runs = {OPTIMUM: COST_OPTIMAL} | {
        (objective, slack): label
        for objective, (_, label) in (
            FEATURE_OBJECTIVES | FLEXIBILITY_OBJECTIVES
        ).items()
    }
    drawn = costs[costs.index.droplevel("horizon").isin(list(runs))]
    stacked = by_group(drawn)

    fig, axes = subplots(
        height=1.1 * TEXT_WIDTH, ncols=len(horizons), sharex=True, sharey=True
    )
    y = np.arange(len(runs))
    for ax, horizon in zip(axes, horizons):
        frame = stacked.xs(horizon, level="horizon").reindex(list(runs)).fillna(0)
        left = np.zeros(len(runs))
        for group in frame.columns:
            ax.barh(
                y,
                frame[group],
                left=left,
                height=0.75,
                color=group_color(group, colors),
                label=textwrap.fill(group, LEGEND_WIDTH),
            )
            left += frame[group].to_numpy()
        ax.set_title(str(horizon))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, list(runs.values()))
    axes[0].invert_yaxis()

    # The panels, too narrow to carry the axis label each, share it as the title of the
    # legend below them, which a label of the figure would overlap
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=2,
        title=axis_label(
            r"Total annualized costs $\text{TAC}_a$", r"\unit{\mrd\eur\per\annum}"
        ),
        title_fontsize="medium",
    )

    drawn.columns = pd.MultiIndex.from_arrays(
        [drawn.columns.map(group_of), drawn.columns], names=["group", "technology"]
    )

    return fig, drawn.sort_index(axis=1)


@figure
def reference_capex(results: Results):
    """
    Germany's annual capital costs in the cost optimum per investment period, stacked
    by technology group, which sum to the capital costs of `reference_features`.
    """
    return reference_costs(results, "capital", r"Annualized capital costs $C_a$")


@figure
def reference_opex(results: Results):
    """
    Germany's annual operational costs, the marginal costs of the cost summary, in the
    cost optimum per investment period, stacked by technology group, which sum to the
    operational costs of `reference_features`.
    """
    return reference_costs(results, "marginal", r"Annual operational costs $O_a$")


def reference_costs(results: Results, kind: str, quantity: str):
    """
    The costs of `kind` in the cost optimum per investment period, stacked by group and
    named `quantity` on the axis; the frame drawn keeps every technology.
    """
    costs = optimum(results.costs("DE", kind)) / 1e9
    stacked = by_group(costs)
    # A group too thin to read joins the rest, so the legend names only what shows and
    # the stack keeps its sum; up to about two points, a slice between two others reads
    # as a line
    tallest = stacked.sum(axis="columns").max()
    thin = stacked.columns[
        (stacked.max() < 2 * THIN * tallest) & (stacked.columns != OTHER)
    ]
    stacked[OTHER] += stacked[thin].sum(axis="columns")
    stacked = stacked.drop(columns=thin)
    stacked = stacked.loc[:, (stacked != 0).any()]
    colors = results.tech_colors

    fig, ax = subplots(height=0.7 * TEXT_WIDTH)
    bottom = np.zeros(len(stacked))
    for group in stacked.columns:
        ax.bar(
            stacked.index,
            stacked[group],
            bottom=bottom,
            width=3,
            color=group_color(group, colors),
            label=textwrap.fill(group, LEGEND_WIDTH),
        )
        bottom += stacked[group].to_numpy()
    ax.set_xticks(results.study.x)
    ax.set_xlabel(PERIOD)
    ax.set_ylabel(axis_label(quantity, r"\unit{\mrd\eur\per\annum}"))
    ax.grid(axis="x", visible=False)

    # Top to bottom, as the stack reads
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside right upper")

    drawn = costs.T[(costs != 0).any()]
    drawn.index = pd.MultiIndex.from_arrays(
        [drawn.index.map(group_of), drawn.index], names=["group", "technology"]
    )

    return fig, drawn.sort_index()


@pdf_figure
def electricity_balance(results: Results) -> dict[int, tuple]:
    """
    Germany's electricity balance in the cost optimum, one figure per investment period,
    each filling a landscape page: the daily means by group, supply above zero and
    demand below, on one scale across the periods.
    """
    daily = {}
    for horizon in results.study.x:
        balance = results.electricity_balance(horizon) / 1e3
        groups = [balance_group(*flow) for flow in balance.columns]
        daily[horizon] = daily_means(balance.T.groupby(groups).sum().T)
    reach = max(
        max(frame.clip(lower=0).sum(axis=1).max(), -frame.clip(upper=0).sum(axis=1).min())
        for frame in daily.values()
    )
    limit = np.ceil(reach / 50) * 50
    colors = results.tech_colors

    drawn = {}
    for horizon, frame in daily.items():
        # A group too thin to read on the axis joins the rest, which keeps the balance
        frame = frame.copy()
        if OTHER not in frame:
            frame[OTHER] = 0.0
        thin = frame.columns[
            (frame.abs().max() < THIN * 2 * limit) & (frame.columns != OTHER)
        ]
        frame[OTHER] += frame[thin].sum(axis="columns")
        frame = frame.drop(columns=thin)
        frame = frame[[g for g in BALANCE_ORDER if g in frame and (frame[g] != 0).any()]]

        # The page's height left by a caption of one line
        fig, ax = subplots(width=TEXT_HEIGHT / TEXT_WIDTH, height=0.94 * TEXT_WIDTH)
        stack_steps(ax, frame, colors)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xlim(frame.index[0], frame.index[-1] + pd.Timedelta(days=1))
        ax.set_ylim(-limit, limit)
        ax.set_xticks(pd.date_range(frame.index[0], periods=12, freq="MS"), MONTHS)
        ax.set_ylabel(axis_label("Electricity balance", r"\unit{\giga\watt}"))
        # The period, centred in the year above what any day reaches
        ax.text(
            0.5,
            0.93 * limit,
            str(horizon),
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
        )

        # Supply and demand of a group share its entry, in the order of the stack
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        labels = [textwrap.fill(g, LEGEND_WIDTH) for g in frame.columns]
        labels = [label for label in labels if label in unique]
        fig.legend(
            [unique[label] for label in labels],
            labels,
            loc="outside lower center",
            ncols=4,
        )
        drawn[horizon] = fig, frame

    return drawn


def daily_means(frame: pd.DataFrame) -> pd.DataFrame:
    """Snapshots of uneven length turned to the mean of each day, every hour once."""
    start = frame.index[0].normalize()
    hours = pd.date_range(
        start, start + pd.DateOffset(years=1), freq="h", inclusive="left"
    )

    return frame.reindex(hours, method="ffill").resample("D").mean()


def stack_steps(ax, frame: pd.DataFrame, colors: dict[str, str]):
    """Daily values stacked as steps, each group's supply above zero, its demand below."""
    days = frame.index.append(pd.DatetimeIndex([frame.index[-1] + pd.Timedelta(days=1)]))
    for part in (frame.clip(lower=0), frame.clip(upper=0)):
        bottom = np.zeros(len(days))
        for group in part.columns:
            # The last day is held to its end
            values = np.append(part[group].to_numpy(), part[group].iloc[-1])
            if (values != 0).any():
                ax.fill_between(
                    days,
                    bottom,
                    bottom + values,
                    step="post",
                    linewidth=0,
                    color=group_color(group, colors),
                    label=textwrap.fill(group, LEGEND_WIDTH),
                )
            bottom = bottom + values
