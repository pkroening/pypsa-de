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
from matplotlib import colormaps, rcParams
from matplotlib import lines as mlines
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

from scripts._helpers import rename_techs
from scripts.mga.hull import hull_polygon
from scripts.mga.plot import slack_style
from scripts.report.data import (
    OPTIMUM,
    RUN_LEVELS,
    Results,
    envelope,
    explored,
    optimum,
)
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
# The length of a GWh of batteries against a GW on the shared scale of the capacity
# axes, see `pair_grid`: a tenth, so that the batteries span about 1.2 times the mean
# width of electrolysis and turbines at every slack, as in the design space in
# annualized capital costs
CAPACITY_SCALES: dict[str, float] = {"capac_battery": 0.1}
# The label of these axes, which name the technologies alone, as one scale needs
CAPACITY: str = axis_label(
    "Capacity", r"\unit{\giga\watt} (batteries / \unit{\giga\watthour})"
)
# The features of Table 4.1 but the capacities, in its order, each with its panel title,
# its symbol in chapter 3, the factor a value is divided by and the unit it is then
# written in, none for the Gini coefficients
GINI: str = r"$\varPhi_{\text{ineq},\text{DE},a}$"
IMPORTS: str = r"$\varPhi_{\text{imp},\text{DE},a}$"
BILLION_EUROS: str = r"\unit{\mrd\eur\per\annum}"
TERAWATTHOURS: str = r"\unit{\tera\watthour\per\annum}"
FEATURE_PANELS: dict[str, tuple[str, str, float, str | None]] = {
    "cost": ("Total annualized costs", r"$\text{TAC}_{a,\text{DE}}$", 1e9, BILLION_EUROS),
    "capex": ("Annualized capital costs", r"$C_{a,\text{DE}}$", 1e9, BILLION_EUROS),
    "opex": ("Annual operational costs", r"$O_{a,\text{DE}}$", 1e9, BILLION_EUROS),
    "co2_emissions": (
        r"Carbon dioxide emissions",
        r"$M_{\ce{CO2},a,\text{DE}}$",
        1e6,
        r"\unit{\mega\tonne\carbondioxide\per\annum}",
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
COST_OPTIMAL: str = "Cost-optimal"
PERIOD: str = r"Investment period $a$"  # the axis of the horizons, without a unit
MEAN: str = "Mean"  # the column that averages the investment periods
READING_SLACK: str = "0.05"  # the slack chapter 4 reads the alternatives at
# The axes of the design space of chapter 3, the annualized capital costs of the
# installed capacities of the technologies of the design flexibility, in its order and
# named as `capacity_bands`
INVESTMENTS: dict[str, str] = {
    "capex_pv": CAPACITIES["capac_pv"],
    "capex_wind": CAPACITIES["capac_wind"],
    "capex_H2_El": CAPACITIES["capac_H2_El"],
    "capex_turbine": CAPACITIES["capac_turbine"],
    "capex_battery": CAPACITIES["capac_battery"],
}
CAPITAL: str = axis_label(r"Annualized capital costs $u_{p,a,s}$", BILLION_EUROS)
# The technologies of the design space in the groups that substitute each other, see
# chapter 4, in the order of `INVESTMENTS`; `draw_design_space` sets them apart
SUBSTITUTES: list[list[str]] = [
    ["capex_pv", "capex_wind"],
    ["capex_H2_El", "capex_turbine", "capex_battery"],
]
GROUP_GAP: float = 0.3  # the gap between two groups, in panels, on top of the usual one
FLEXIBILITY: str = "flex_capex"  # the design flexibility of a pathway
# Undesirable red, desirable blue, white between; `design_flexibility` spans it from the
# least to the greatest design flexibility
DESIRABILITY_MAP: str = "RdBu"
# The features a pathway is better off holding more of; every other one is better low
MORE_DESIRABLE: set[str] = {FLEXIBILITY}
HEATMAP_SIZE: float = 10.0  # the type of `feature_heatmap`, four digits to a cell
# The type of `feature_pairs`, whose panels are too small for the text size
PAIR_TICK_SIZE: float = 6.0
PAIR_LABEL_SIZE: float = 7.0
# One colour per investment period, every pair far apart, since all periods share a
# panel: purple, blue, green and red, chosen in OKLCH apart from the oranges of the
# slacks to keep the closest pair as far apart as possible; every pair at least 31 apart
# in OKLab (x 100) under normal vision and 15 under each simulated colour blindness,
# each at least 3:1 against white. Green and red go to 2040 and 2045, whose hulls
# overlap most; light-to-dark ramps, which would order the periods, set neighbouring
# periods closer together and were rejected
PERIOD_COLORS: list[str] = ["#ca41fc", "#0548ab", "#799f12", "#ab0c1d"]
# The objectives of a table, each with the feature it targets and its row label
FEATURE_OBJECTIVES: dict[str, tuple[str, str]] = {
    "min-capex": ("capex", r"Min.\ annualized capital costs"),
    "min-opex": ("opex", r"Min.\ annual operational costs"),
    "min-co2_emissions": ("co2_emissions", r"Min.\ carbon dioxide emissions"),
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
        # Tied, so that `feature_heatmap` breaks the label before "all"
        r"Min.\ imports of all~carriers",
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
# Per technology, in the alphabetical order of the labels: the most capacity built by
# each horizon in turn, then the least, see `parse_horizon`; an objective without a
# horizon sums every period, up to 2045
FLEXIBILITY_OBJECTIVES: dict[str, tuple[str, str]] = {
    "max-capac_pv_2035": ("capac_pv", r"Max.\ PV capacity by 2035"),
    "max-capac_pv_2040": ("capac_pv", r"Max.\ PV capacity by 2040"),
    "max-capac_pv": ("capac_pv", r"Max.\ PV capacity by 2045"),
    "min-capac_pv": ("capac_pv", r"Min.\ PV capacity by 2045"),
    "max-capac_wind_2035": ("capac_wind", r"Max.\ wind capacity by 2035"),
    "max-capac_wind_2040": ("capac_wind", r"Max.\ wind capacity by 2040"),
    "max-capac_wind": ("capac_wind", r"Max.\ wind capacity by 2045"),
    "min-capac_wind": ("capac_wind", r"Min.\ wind capacity by 2045"),
    "max-capac_H2_El_2035": ("capac_H2_El", r"Max.\ electrolysis capacity by 2035"),
    "max-capac_H2_El_2040": ("capac_H2_El", r"Max.\ electrolysis capacity by 2040"),
    "max-capac_H2_El": ("capac_H2_El", r"Max.\ electrolysis capacity by 2045"),
    "min-capac_H2_El": ("capac_H2_El", r"Min.\ electrolysis capacity by 2045"),
    "max-capac_turbine_2035": ("capac_turbine", r"Max.\ turbine capacity by 2035"),
    "max-capac_turbine_2040": ("capac_turbine", r"Max.\ turbine capacity by 2040"),
    "max-capac_turbine": ("capac_turbine", r"Max.\ turbine capacity by 2045"),
    "min-capac_turbine": ("capac_turbine", r"Min.\ turbine capacity by 2045"),
    "max-capac_battery_2035": ("capac_battery", r"Max.\ battery capacity by 2035"),
    "max-capac_battery_2040": ("capac_battery", r"Max.\ battery capacity by 2040"),
    "max-capac_battery": ("capac_battery", r"Max.\ battery capacity by 2045"),
    "min-capac_battery": ("capac_battery", r"Min.\ battery capacity by 2045"),
}
# How `draw_pathways` marks an alternative by what its objective targets: the name in
# the legend, the objectives and the mark, a dot for a feature
TARGETS: dict[str, tuple[str, dict, dict]] = {
    "feature": (
        "Alternative targeting a feature",
        FEATURE_OBJECTIVES,
        {"marker": "o", "markersize": 3},
    ),
    "capacity": (
        "Alternative targeting a capacity",
        FLEXIBILITY_OBJECTIVES,
        {
            "marker": "o",
            "markersize": 3.5,
            "markerfacecolor": "none",
            "markeredgewidth": 0.7,
        },
    ),
}
# The spacing of `period_legend` and `target_legend`, closer than the defaults, so that
# a row fits the text width
LEGEND_SPACING: dict[str, float] = {
    "handlelength": 1.5,
    "handletextpad": 0.4,
    "columnspacing": 1.0,
}

# The heating that is neither heat pumps nor boilers, a group of its own for the
# resistive heaters of `electricity_balance`
OTHER_HEATING: str = "other heating (resistive heaters, heat storage)"
# The coal and lignite power plants, which the operational costs name by their fuel,
# see `reference_opex`
COAL_PLANTS: str = "coal and lignite power plants"
# The technologies of the cost summary, see `rename_techs`, folded into what a page
# holds, each group coloured after the carrier it names first. A stack holds them in
# this order from the bottom: the groups that grow over the pathway, those that
# decline, and fuel synthesis and carbon capture and storage on top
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
    # A dark green of their own: the green of the workflow lies close to the power grid
    # below them and, under simulated deuteranopia, to the boilers and the hydrogen
    # turbines
    "heat pumps": ("#0e5715", ["air heat pump", "ground heat pump"]),
    # What declines over the pathway
    "CHP": ("CHP", ["CHP"]),
    "biomass": (
        "biomass",
        [
            "solid biomass",
            "biogas",
            "unsustainable solid biomass",
            "unsustainable bioliquids",
            "unsustainable biogas",
            "solid biomass for industry",
            "solid biomass for industry CC",
        ],
    ),
    # Coloured after the gas boilers, the most of them
    "boilers": ("gas boiler", ["gas boiler", "oil boiler", "biomass boiler"]),
    OTHER_HEATING: (
        "heat vent",
        [
            "heat vent",
            "resistive heater",
            "solar thermal",
            "hot water storage",
            "water pits",
            "water pits charger",
            "water pits discharger",
        ],
    ),
    # The power plants in the capital costs and the electricity balance, their fuel in
    # the operational costs
    COAL_PLANTS: ("coal", ["coal", "lignite"]),
    # The fuels bought at German nodes, gas below oil and away from the red of carbon
    # capture; the gas and oil stores go to the rest. Natural gas takes a purple of its
    # own, since the orange of gas read as the boilers of the capital costs: at least 15.7
    # apart in OKLab (x 100) from every group of both cost figures under normal vision and
    # 15.8 from the groups of the operational costs under simulated protan and deutan
    "natural gas": ("#6f1fa7", ["gas primary"]),
    "oil": ("oil", ["oil primary"]),
    # On top, since they grow while the groups below them decline. Named after the
    # process, not the product: steam methane reforming and biomass to liquid belong
    # here too, and SMR is most of the group in 2030
    "fuel synthesis": (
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
    cost optimum, one panel per capacity, each from zero.
    """
    frame = results.features("DE")
    study = results.study
    units = results.units
    fig, axes = subplots(height=0.85 * TEXT_WIDTH, nrows=3, ncols=2, sharex=True)
    drawn = []

    for ax, (feature, title) in zip(axes.flat, CAPACITIES.items()):
        factor, unit = in_report_unit(units.get(feature))
        drawn += draw_bands(ax, frame, feature, factor, study)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.set_ylabel(axis_label("Capacity", unit))
        # The years under every panel: the one above the legend needs them, and its
        # row would stand apart if it alone carried them
        ax.tick_params(labelbottom=True)

    # The legend takes the last panel
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes[-1, -1].axis("off")
    axes[-1, -1].legend(handles, labels, loc="center")
    # The axis label under the last panel of each column, the one above the legend too
    axes[-1, 0].set_xlabel(PERIOD)
    axes[-2, -1].set_xlabel(PERIOD)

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
    # The layout leaves out how far a title reaches beyond its panel, so a strip at the
    # right edge keeps the longest title of the last column inside the figure
    fig.get_layout_engine().set(rect=(0, 0, 0.97, 1))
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
    # Unclipped, so that a marker on an axis from zero shows whole
    ax.plot(
        reference.index,
        reference,
        color="black",
        marker="x",
        label=COST_OPTIMAL,
        zorder=3,
        clip_on=False,
    )
    ax.set_xticks(study.x)

    return drawn


@figure
def design_space(results: Results) -> dict[str, tuple]:
    """`design_space_at` at every slack of the study, see `per_slack`."""
    return per_slack(results, design_space_at)


def design_space_at(results: Results, slack: str):
    """
    The design space of chapter 3 at `slack` projected onto every pair of its
    technologies, after Figure S7 of van Greevenbroek et al. (2025), over the
    annualized capital costs of the capacities of each technology installed in a
    period, see `draw_design_space` and `Results.capital_costs`.
    """
    points = explored(installed_capital(results), slack)

    # Low enough for the first of these figures, its caption, a section heading and a
    # three-line lead-in to share a page in the appendix (text height 635.5 pt)
    fig = draw_design_space(
        points, results.study.x, CAPITAL, proportional=True, height=1.05 * TEXT_WIDTH
    )

    return fig, points


@figure
def design_space_slacks(results: Results) -> dict[str, tuple]:
    """`design_space_slacks_in` in every investment period, see `per_period`."""
    return per_period(results, design_space_slacks_in)


def design_space_slacks_in(results: Results, horizon: int):
    """
    The design space of `design_space` in the investment period `horizon` at every slack
    of the study, layered as `capacity_bands` layers the slacks: the convex hull of the
    pathways explored at each slack filled, a tighter slack in front, and the cost
    optimum marked; the diagonal holds the range of a technology alone. The scales are
    those of `design_space` at the widest slack, the same in every period.
    """
    study = results.study
    capital = installed_capital(results)
    period = capital.xs(horizon, level="horizon", drop_level=False)
    points = pd.concat(
        {slack: explored(period, slack) for slack in study.slacks}, names=["explored"]
    )
    widest = explored(capital, max(study.slacks, key=float))
    reference = period.xs(OPTIMUM, level=RUN_LEVELS[:2]).iloc[0]

    fig, axes, panels = pair_grid(
        INVESTMENTS, None, 1.05 * widest.max(), proportional=True
    )
    for ax, x, y in panels:
        for slack in study.slacks:
            style = slack_style(slack, study.slack_range)
            at = points.loc[slack]
            if x == y:
                span = [at[x].min(), at[x].max()]
                ax.plot(span, span, linewidth=3, solid_capstyle="butt", **style)
                continue
            outline = hull_polygon(at[[x, y]])
            ax.fill(outline[x], outline[y], **style)
        if x != y:
            ax.plot(
                reference[x],
                reference[y],
                linestyle="none",
                marker="x",
                color="black",
                zorder=3,
            )

    fig.supylabel(CAPITAL, fontsize="medium")
    handles = [
        Patch(color=slack_style(s, study.slack_range)["color"]) for s in study.slacks
    ]
    marker = mlines.Line2D([], [], linestyle="none", marker="x", color="black")
    fig.legend(
        [*handles, marker],
        [*map(slack_tex, study.slacks), COST_OPTIMAL],
        loc="outside lower center",
        ncols=len(handles) + 1,
        title=CAPITAL,
        title_fontsize="medium",
    )

    return fig, points


@figure
def capacity_space(results: Results) -> dict[str, tuple]:
    """`capacity_space_at` at every slack of the study, see `per_slack`."""
    return per_slack(results, capacity_space_at)


def capacity_space_at(results: Results, slack: str):
    """
    `design_space_at` over the capacities of the technologies in place of their
    annualized capital costs, see `draw_capacity_space`.
    """
    capacities, _ = installed_capacities(results)
    points = explored(capacities, slack)
    # Low enough for the grid to be about as high as wide, so that x and y share a scale
    fig = draw_capacity_space(points, results.study.x, height=TEXT_WIDTH)

    return fig, points


@figure
def capacity_space_features(results: Results) -> dict[str, tuple]:
    """
    `capacity_space_in` at every slack of the study and in every investment period,
    the alternatives targeting a feature and those targeting a capacity marked, see
    `draw_pathways`: each under the name of its slack, see `per_slack`, and its year,
    such as `_2_5_2030`.
    """
    return {
        f"{slack_name(slack)}_{horizon}": capacity_space_in(
            results, horizon, slack, marked=("feature", "capacity")
        )
        for slack in results.study.slacks
        for horizon in results.study.x
    }


def capacity_space_in(
    results: Results, horizon: int, slack: str, marked: tuple[str, ...] = ()
):
    """
    `capacity_space_at` in the investment period `horizon` alone, in its colour, on the
    scales of every period, so that the periods compare; the alternatives whose
    objectives target what `marked` names are marked, see `TARGETS`.
    """
    capacities, _ = installed_capacities(results)
    every = explored(capacities, slack)
    points = every.xs(horizon, level="horizon", drop_level=False)
    color = PERIOD_COLORS[results.study.x.index(horizon)]
    # Low enough for the figure and a six-line caption to share a page with a section
    # heading and a two-line lead-in in the appendix (text height 635.5 pt)
    fig = draw_capacity_space(
        points,
        [horizon],
        marked=marked,
        colors=[color],
        limits=1.05 * every.max(),
        height=1.05 * TEXT_WIDTH,
    )

    return fig, points


def draw_capacity_space(points: pd.DataFrame, horizons: list[int], **kwargs):
    """
    `draw_design_space` over the capacities of `installed_capacities`, each in the unit
    of `capacity_bands`, on one scale but for the batteries, see `CAPACITY_SCALES`; the
    ticks may step by 150 too, since two labels 100 apart overlap in the narrow column
    of electrolysis.
    """
    fig = draw_design_space(
        points,
        horizons,
        CAPACITY,
        CAPACITIES,
        proportional=True,
        scales=CAPACITY_SCALES,
        **kwargs,
    )
    steps = [1, 1.5, 2, 2.5, 5, 10]
    for ax in fig.axes:
        ax.xaxis.set_major_locator(MaxNLocator("auto", steps=steps))
        ax.yaxis.set_major_locator(MaxNLocator("auto", steps=steps))

    return fig


def installed_capacities(results: Results) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    The installed capacities of the technologies of the design space in every run, each
    in the unit of `capacity_bands`, and these units.
    """
    scales = {f: in_report_unit(results.units.get(f)) for f in CAPACITIES}
    capacities = results.features("DE")[list(CAPACITIES)].dropna()
    points = capacities / pd.Series({f: factor for f, (factor, _) in scales.items()})

    return points, {f: unit for f, (_, unit) in scales.items()}


def installed_capital(results: Results) -> pd.DataFrame:
    """
    The annualized capital costs of the installed capacities of every run, the axes of
    the design space, in billion euros a year, see `Results.capital_costs`.
    """
    return results.capital_costs("DE")[list(INVESTMENTS)].dropna() / 1e9


def per_slack(results: Results, draw: Callable) -> dict[str, tuple]:
    """
    What `draw` makes of every slack of the study, a figure or a table, each under
    its name and the name of the slack, see `slack_name`.
    """
    return {slack_name(slack): draw(results, slack) for slack in results.study.slacks}


def slack_name(slack: str) -> str:
    """
    The percentage of a slack, the decimal point written as an underscore, such as
    `2_5`, which the files of the slack end in.
    """
    return f"{float(slack) * 100:g}".replace(".", "_")


def per_period(results: Results, draw: Callable) -> dict[str, tuple]:
    """What `draw` makes of every investment period of the study, each under its year."""
    return {str(horizon): draw(results, horizon) for horizon in results.study.x}


def draw_design_space(
    points: pd.DataFrame,
    horizons: list[int],
    label: str,
    names: dict[str, str] = INVESTMENTS,
    units: dict[str, str] | None = None,
    marked: tuple[str, ...] = (),
    colors: list[str] = PERIOD_COLORS,
    limits: pd.Series | None = None,
    height: float = 1.1 * TEXT_WIDTH,
    proportional: bool = False,
    scales: dict[str, float] | None = None,
):
    """
    A grid of one panel per pair of technologies, see `pair_grid`, with the outline of
    the convex hull of the explored pathways in each investment period and the cost
    optimum of each period marked, in `colors`, the alternatives whose objectives target
    what `marked` names too, see `draw_pathways`; the diagonal holds the range of a
    technology alone. `label` names what the axes measure, `names` and `units` what
    each axis measures, and `limits` where the axes end, by default just beyond the
    points.
    """
    if limits is None:
        limits = 1.05 * points.max()
    fig, axes, panels = pair_grid(names, units, limits, height, proportional, scales)
    for ax, x, y in panels:
        if x == y:
            draw_ranges(ax, points, x, horizons, colors=colors)
            continue
        draw_hulls(ax, points, x, y, horizons, colors=colors)
        if marked:
            draw_pathways(ax, points, x, y, horizons, marked, colors)

    fig.supylabel(label, fontsize="medium")
    period_legend(fig, axes[-1, 1], horizons, label, room=bool(marked))
    if marked:
        target_legend(fig, marked)

    return fig


def pair_grid(
    names: dict[str, str],
    units: dict[str, str] | None,
    limits: pd.Series,
    height: float = 1.1 * TEXT_WIDTH,
    proportional: bool = False,
    scales: dict[str, float] | None = None,
):
    """
    A full grid of one panel per pair of the technologies of `names`, `height` high, and
    the panels with the technologies of their x and y axes, the same one on the
    diagonal. Both axes run through the technologies in the order of `names`, x from the
    left and y from the bottom as in the reference of `design_space_at`, so the diagonal
    rises to the right. A technology keeps one scale in its column and its row, from zero
    to its entry of `limits`, is named on its axes, over its unit where `units` gives
    one, and the groups of `SUBSTITUTES` stand apart. With `proportional`, each column
    and row is as wide as the range of its technology, so all axes share one scale, as
    in Figure S1 of van Greevenbroek et al. (2025); this needs one unit on all axes, or
    the length of a unit against the others in `scales` for an axis of another unit.
    """
    dims = list(names)
    size = len(dims)
    scales = scales or {}
    sizes = (
        [float(limits[d]) * scales.get(d, 1.0) for d in dims] if proportional else None
    )
    fig, axes = grouped_grid([len(group) for group in SUBSTITUTES], height, sizes)
    panels = []
    for row, column in np.ndindex(size, size):
        ax = axes[row, column]
        x, y = dims[column], dims[size - 1 - row]
        ax.set_xlim(0, limits[x])
        ax.set_ylim(0, limits[y])
        # Wrapped, so that the long names keep the panels of equal size
        xlabel = grid_label(names[x], 12, units and units[x])
        ylabel = grid_label(names[y], 16, units and units[y])
        if row == size - 1 and proportional:
            # Slanted and level, as in the reference: a narrow column or a low row
            # leaves no room for a name along its axis
            ax.set_xlabel(xlabel, rotation=30, ha="right", rotation_mode="anchor")
        elif row == size - 1:
            ax.set_xlabel(xlabel)
        if column == 0 and proportional:
            ax.set_ylabel(ylabel, rotation=0, ha="right", va="center")
        elif column == 0:
            ax.set_ylabel(ylabel)
        panels.append((ax, x, y))

    return fig, axes, panels


def grid_label(name: str, width: int, unit: str | None) -> str:
    """A name wrapped at `width` characters, over its unit where given."""
    return textwrap.fill(name, width) + (f"\n/ {unit}" if unit else "")


def draw_pathways(
    ax,
    points: pd.DataFrame,
    x: str,
    y: str,
    horizons: list[int],
    marked: tuple[str, ...],
    colors: list[str] = PERIOD_COLORS,
):
    """
    The explored alternatives in the plane of `x` and `y` whose objectives target what
    `marked` names, each marked as `TARGETS` says, in the colour of its investment period.
    """
    objectives = points.index.get_level_values("objective")
    for target in marked:
        _, targeted, style = TARGETS[target]
        alternatives = points[objectives.isin(list(targeted))]
        for horizon, color in zip(horizons, colors):
            at = alternatives.xs(horizon, level="horizon")
            ax.plot(at[x], at[y], linestyle="none", color=color, zorder=2.5, **style)


def target_legend(fig, marked: tuple[str, ...]):
    """
    The cost optimum and the marks of `draw_pathways` named below the grid, in black, in
    the blank row that `period_legend` leaves under the periods.
    """
    marker = mlines.Line2D([], [], linestyle="none", marker="x", color="black")
    handles = [
        mlines.Line2D([], [], linestyle="none", color="black", **TARGETS[target][2])
        for target in marked
    ]
    names = [TARGETS[target][0] for target in marked]
    fig.legend(
        [marker, *handles],
        [COST_OPTIMAL, *names],
        loc="outside lower center",
        ncols=len(marked) + 1,
        **LEGEND_SPACING,
    )


def grouped_grid(groups: list[int], height: float, sizes: list[float] | None = None):
    """
    A full grid of panels sharing x down a column and y along a row, `height` high, its
    groups of panels, as many as `groups` counts, set apart by an empty column and an
    empty row `GROUP_GAP` panels wide; the rows run from the top, so the last group
    leads them and the diagonal rises to the right. `sizes` sets the relative width of
    each column, and the height of its mirrored row, all equal by default; the gaps are
    then `GROUP_GAP` of the narrowest panel wide.
    """
    sizes = sizes or [1.0] * sum(groups)
    gap = GROUP_GAP * min(sizes)
    widths, gaps, start = [], [], 0
    for group in groups:
        if widths:
            gaps.append(len(widths))
            widths.append(gap)
        widths += sizes[start : start + group]
        start += group
    size = len(widths)
    fig, grid = subplots(
        height=height,
        nrows=size,
        ncols=size,
        sharex="col",
        sharey="row",
        gridspec_kw={"width_ratios": widths, "height_ratios": widths[::-1]},
    )
    # The row of a gap mirrors its column
    rows = [size - 1 - gap for gap in gaps]
    for ax in {*grid[rows, :].flat, *grid[:, gaps].flat}:
        ax.remove()

    return fig, np.delete(np.delete(grid, rows, axis=0), gaps, axis=1)


@figure
def feature_space(results: Results) -> dict[str, tuple]:
    """`feature_space_at` at every slack of the study, see `per_slack`."""
    return per_slack(results, feature_space_at)


def feature_space_at(results: Results, slack: str):
    """
    The features of chapter 3 at `slack` against the annualized capital costs of the
    installed capacities, the axes of `design_space`: a row per feature, in the order of
    `feature_bands`, a column per technology, the outline of the convex hull of the
    explored pathways in each investment period and the cost optimum of each period
    marked. A feature keeps one scale in its row, around the values it takes.
    """
    horizons = results.study.x
    capital = explored(results.capital_costs("DE"), slack)[list(INVESTMENTS)]
    technologies = capital.dropna() / 1e9
    factors = pd.Series({f: factor for f, (_, _, factor, _) in FEATURE_PANELS.items()})
    features = explored(results.features("DE"), slack)[list(FEATURE_PANELS)] / factors
    points = technologies.join(features, how="inner").dropna()
    limits = 1.05 * technologies.max()

    columns, rows = list(INVESTMENTS), list(FEATURE_PANELS)
    # A page, less the room of a caption of four lines
    fig, axes = subplots(
        height=0.85 * TEXT_HEIGHT,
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
            name = textwrap.fill(title, 17)
            ax.set_ylabel(
                name + ("\n/ " + unit if unit else ""),
                rotation=0,
                ha="right",
                va="center",
            )

    quantity = axis_label(r"Annualized capital costs $u_{p,a,s}$", BILLION_EUROS)
    period_legend(fig, axes[-1, 0], horizons, quantity)

    return fig, points


@figure
def feature_pairs(results: Results) -> dict[str, tuple]:
    """`feature_pairs_at` at every slack of the study, see `per_slack`."""
    return per_slack(results, feature_pairs_at)


def feature_pairs_at(results: Results, slack: str):
    """
    The features of chapter 3 at `slack` against one another, a full grid of one panel
    per pair as `design_space` draws the technologies: the outline of the convex hull
    of the explored pathways in each investment period, the cost optimum of each period
    marked and the range of each feature on the diagonal. A feature keeps one scale in
    its column and its row, around the values it takes. Eleven features make 121
    panels, so the type, the lines and the marks are smaller than elsewhere.
    """
    horizons = results.study.x
    dims = list(FEATURE_PANELS)
    factors = pd.Series({f: factor for f, (_, _, factor, _) in FEATURE_PANELS.items()})
    points = explored(results.features("DE"), slack)[dims].dropna() / factors
    low, high = points.min(), points.max()
    margin = 0.05 * (high - low)

    size = len(dims)
    fig, axes = subplots(
        height=0.85 * TEXT_HEIGHT, nrows=size, ncols=size, sharex="col", sharey="row"
    )
    for row, column in np.ndindex(size, size):
        ax = axes[row, column]
        x, y = dims[column], dims[size - 1 - row]
        if x == y:
            draw_ranges(ax, points, x, horizons, linewidth=0.8)
        else:
            draw_hulls(ax, points, x, y, horizons, linewidth=0.8, markersize=3)
        ax.set_xlim(low[x] - margin[x], high[x] + margin[x])
        ax.set_ylim(low[y] - margin[y], high[y] + margin[y])
        ax.xaxis.set_major_locator(MaxNLocator(2))
        ax.yaxis.set_major_locator(MaxNLocator(2))
        ax.tick_params(labelsize=PAIR_TICK_SIZE, length=2, pad=1)
        if row == size - 1:
            ax.set_xlabel(feature_name(x), rotation=90, fontsize=PAIR_LABEL_SIZE)
        if column == 0:
            ax.set_ylabel(
                feature_name(y),
                rotation=0,
                ha="right",
                va="center",
                fontsize=PAIR_LABEL_SIZE,
            )

    # The first panel off the diagonal holds the periods
    period_legend(fig, axes[-1, 1], horizons, None)

    return fig, points


def feature_name(feature: str) -> str:
    """The name of a feature over its unit, wrapped for a small panel."""
    title, _, _, unit = FEATURE_PANELS[feature]
    name = textwrap.fill(title, 14)

    return name + ("\n/ " + unit if unit else "")


def draw_ranges(
    ax,
    points: pd.DataFrame,
    x: str,
    horizons: list[int],
    linewidth: float = 1.2,
    colors: list[str] = PERIOD_COLORS,
):
    """
    The range of `x` in each investment period, in `colors`, on the line where both axes
    agree, an earlier and mostly narrower period on top of a later one.
    """
    for i, (horizon, color) in enumerate(zip(horizons, colors)):
        at = points.xs(horizon, level="horizon")
        span = [at[x].min(), at[x].max()]
        ax.plot(span, span, color=color, linewidth=linewidth, zorder=3 - 0.1 * i)


def draw_hulls(
    ax,
    points: pd.DataFrame,
    x: str,
    y: str,
    horizons: list[int],
    linewidth: float = 1.2,
    markersize: float | None = None,
    colors: list[str] = PERIOD_COLORS,
):
    """
    The outline of the convex hull of the explored pathways in the plane of `x` and
    `y`, one per investment period in `colors`, and the cost optimum of each period
    marked; a single period marks its cost optimum in black, as the legend does, so that
    it stands out among the marked pathways in the colour of the period.
    """
    single = len(horizons) == 1
    for horizon, color in zip(horizons, colors):
        at = points.xs(horizon, level="horizon")
        outline = hull_polygon(at[[x, y]])
        # Closed, unless the pathways of the period lie on a line
        closed = (
            pd.concat([outline, outline.iloc[:1]]) if len(outline) > 2 else outline
        )
        ax.plot(
            closed[x], closed[y], color=color, linewidth=linewidth, label=str(horizon)
        )
        ax.plot(
            at.loc[OPTIMUM, x],
            at.loc[OPTIMUM, y],
            linestyle="none",
            marker="x",
            markersize=markersize,
            color="black" if single else color,
            zorder=3,
        )


def period_legend(
    fig, ax, horizons: list[int], quantity: str | None, room: bool = False
):
    """
    The periods, and the cost optimum of each, below the grid, titled by what the x
    axes measure, `quantity`, in place of a label of the figure, which the legend would
    overlap; the periods are named in front of their colours. With `room`, the cost
    optimum is left to `target_legend`, in a blank row under the periods, since the
    layout sets every legend at the foot of a figure in the same place and makes room
    for the highest one only.
    """
    handles, labels = ax.get_legend_handles_labels()
    name = mlines.Line2D([], [], linestyle="none")
    handles, labels = [name, *handles], [rf"{PERIOD}:", *labels]
    if room:
        # A blank entry under each, as the legend fills a column before the next
        handles = [h for handle in handles for h in (handle, name)]
        labels = [t for label in labels for t in (label, "")]
    else:
        marker = mlines.Line2D([], [], linestyle="none", marker="x", color="black")
        handles, labels = [*handles, marker], [*labels, COST_OPTIMAL]
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=len(horizons) + (1 if room else 2),
        title=quantity,
        title_fontsize="medium",
        **LEGEND_SPACING,
    )


@figure
def design_flexibility(results: Results) -> dict[str, tuple]:
    """`design_flexibility_at` at every slack of the study, see `per_slack`."""
    return per_slack(results, design_flexibility_at)


def design_flexibility_at(results: Results, slack: str):
    """
    The design flexibility of chapter 3 of the cost optimum and every alternative found
    at `slack`, per investment period and in the order of `cost_bars`: the indicator
    read at the annualized capital costs of each pathway in the design space of that
    slack, coloured as the design flexibility of `feature_heatmap`: from the least value
    of the figure in red to the greatest in blue. A last column, set apart, averages
    each pathway over the periods, as `feature_heatmap` averages every feature.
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
    # A run that did not solve keeps no mean, as it keeps no value per period
    drawn[MEAN] = drawn.mean(axis=1, skipna=False)
    values = drawn.to_numpy(dtype=float)
    periods = values[:, : len(horizons)]

    # Low enough for the figure and an eight-line caption to share a page with a section
    # heading and a two-line lead-in in the appendix (text height 635.5 pt)
    fig, ax = subplots(width=0.9, height=0.99 * TEXT_WIDTH)
    colors = colormaps[DESIRABILITY_MAP]
    mesh = ax.pcolormesh(
        values,
        cmap=colors,
        vmin=np.nanmin(periods),
        vmax=np.nanmax(periods),
        edgecolors="white",
        linewidth=0.5,
    )
    for (row, column), value in np.ndenumerate(values):
        if not np.isfinite(value):
            # A run that did not solve, marked as the tables mark it
            ax.text(column + 0.5, row + 0.5, "--", ha="center", va="center")
            continue
        red, green, blue, _ = colors(mesh.norm(value))
        dark = 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
        ax.text(
            column + 0.5,
            row + 0.5,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if dark else "black",
        )
    ax.set_xticks(np.arange(len(horizons) + 1) + 0.5, [*horizons, MEAN])
    ax.set_yticks(np.arange(len(runs)) + 0.5, list(runs.values()))
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(PERIOD)
    # Over the periods alone, not the mean beside them
    ax.xaxis.label.set_x(len(horizons) / 2 / (len(horizons) + 1))
    ax.tick_params(length=0)
    ax.grid(visible=False)
    # The cost optimum, the targeted features and the capacities apart
    for boundary in (1, 1 + len(FEATURE_OBJECTIVES)):
        ax.axhline(boundary, color="white", linewidth=3)
    # The mean apart from the periods it averages
    ax.axvline(len(horizons), color="white", linewidth=3)
    bar = fig.colorbar(
        mesh, ax=ax, label=r"Design flexibility $\varPsi_{p,a}$", aspect=40
    )
    # A long colorbar is rasterized, which pgf writes as an image beside the figure that
    # the thesis does not find; the patches of the vector colorbar take the colour of
    # their faces as edges so that no hairlines show between them
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    # On the line of the axis title, apart from the rows it heads
    table_rows(ax, "Transition pathway", ax.xaxis.label)

    return fig, drawn


@figure
def feature_heatmap(results: Results) -> dict[str, tuple]:
    """
    `feature_heatmap_at` at every slack of the study, see `per_slack`, and in the last
    investment period alone at every slack, under the name of its slack and its year,
    such as `_2_5_2045`.
    """
    last = results.study.x[-1]
    return per_slack(results, feature_heatmap_at) | {
        f"{slack_name(slack)}_{last}": feature_heatmap_at(results, slack, last)
        for slack in results.study.slacks
    }


def feature_heatmap_at(results: Results, slack: str, horizon: int | None = None):
    """
    The features of chapter 3 of the cost optimum and the alternatives of the feature
    objectives found at `slack`, each the mean over the investment periods or, where
    `horizon` names one, its value in that period, after the decision-maker heatmap of
    the study: a cell is coloured by where its value lies between the least and the
    most desirable value of its column, and the feature an alternative targets is
    framed.
    """
    columns = [*FEATURE_PANELS, FLEXIBILITY]
    features = results.features("DE")[columns]
    if horizon is None:
        shown = features.groupby(level=["objective", "slack"]).mean()
    else:
        shown = features.xs(horizon, level="horizon")
    # The optimum is measured against every slack apart, see `cost_optimal_pathway`
    shown.loc[OPTIMUM, FLEXIBILITY] = shown.loc[("", slack), FLEXIBILITY]
    runs = {OPTIMUM: COST_OPTIMAL} | {
        (objective, slack): label
        for objective, (_, label) in FEATURE_OBJECTIVES.items()
    }
    factors = {f: factor for f, (_, _, factor, _) in FEATURE_PANELS.items()}
    drawn = shown.reindex(list(runs))[columns] / pd.Series(factors | {FLEXIBILITY: 1.0})

    # Where a value lies between the least and the most desirable one of its column; a
    # column every pathway holds alike is neither
    low, high = drawn.min(), drawn.max()
    span = (high - low).where(lambda spread: spread > 0)
    desirable = (high - drawn) / span
    for column in MORE_DESIRABLE:
        desirable[column] = (drawn[column] - low[column]) / span[column]
    desirable = desirable.fillna(0.5).where(drawn.notna())

    values = desirable.to_numpy(dtype=float)
    # Rows high enough for two-line labels under the upright feature names, low enough
    # to share a page with a section heading and a two-line lead-in in the appendix, as
    # `design_flexibility`
    fig, ax = subplots(height=1.03 * TEXT_WIDTH)
    colors = colormaps[DESIRABILITY_MAP]
    mesh = ax.pcolormesh(
        values, cmap=colors, vmin=0, vmax=1, edgecolors="white", linewidth=0.5
    )
    largest = drawn.abs().max()
    for (row, column), score in np.ndenumerate(values):
        value = drawn.iat[row, column]
        if not np.isfinite(value):
            # A run that did not solve, marked as the tables mark it
            ax.text(
                column + 0.5,
                row + 0.5,
                "--",
                ha="center",
                va="center",
                fontsize=HEATMAP_SIZE,
            )
            continue
        # The shares below one with two decimals, everything else whole
        decimals = 2 if largest.iloc[column] <= 1 else 0
        text = f"{value:.{decimals}f}"
        if float(text) == 0:
            text = f"{0:.{decimals}f}"
        red, green, blue, _ = colors(score)
        dark = 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
        ax.text(
            column + 0.5,
            row + 0.5,
            # A minus sign, which pgf sets in math mode, not a hyphen, such as for the
            # negative emissions of the last period
            text.replace("-", "\N{MINUS SIGN}"),
            ha="center",
            va="center",
            fontsize=HEATMAP_SIZE,
            color="white" if dark else "black",
        )
    # The feature each alternative targets
    for row, run in enumerate(runs):
        if run[0] in FEATURE_OBJECTIVES:
            column = columns.index(FEATURE_OBJECTIVES[run[0]][0])
            ax.add_patch(
                Rectangle(
                    (column, row), 1, 1, fill=False, edgecolor="black", linewidth=1.2
                )
            )

    # Upward on one line each, so that no column reads the unit of its neighbour
    names = [
        axis_label(title, unit) if unit else title
        for title, _, _, unit in FEATURE_PANELS.values()
    ]
    names.append("Design flexibility")
    ax.set_xticks(
        np.arange(len(columns)) + 0.5, names, rotation=90, fontsize=HEATMAP_SIZE
    )
    # On two lines where long, so that the cells take the width
    ax.set_yticks(
        np.arange(len(runs)) + 0.5, [textwrap.fill(r, 20) for r in runs.values()]
    )
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(visible=False)
    # The cost optimum apart from the alternatives
    ax.axhline(1, color="white", linewidth=3)
    # Slim, its ends named along it
    bar = fig.colorbar(mesh, ax=ax, aspect=40, pad=0.02)
    bar.set_ticks([0, 1], labels=["least desirable", "most desirable"])
    for label, end in zip(bar.ax.get_yticklabels(), ["bottom", "top"]):
        label.set_rotation(90)
        label.set_verticalalignment(end)
    # A long colorbar is rasterized, which pgf writes as an image beside the figure that
    # the thesis does not find; the patches of the vector colorbar take the colour of
    # their faces as edges so that no hairlines show between them
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    table_rows(ax, "Transition\npathway", ax.get_xticklabels()[0])
    table_head(ax, "Considered feature")

    return fig, pd.concat({"value": drawn, "desirability": desirable}, axis=1)


def table_rows(ax, header: str, level: Text):
    """
    Set the rows of a heatmap as the first column of a table: the labels flush left and
    `header` above them, on the line of the text `level`, in place of an axis title. How
    wide the labels are is known once LaTeX has set them, so the figure is drawn first.
    """
    fig = ax.figure
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    labels = ax.get_yticklabels()
    widest = max(label.get_window_extent(renderer).width for label in labels)
    # The pad, in points, runs from the axis to where every label now starts
    ax.yaxis.set_tick_params(pad=rcParams["ytick.major.pad"] + widest * 72 / fig.dpi)
    for label in labels:
        label.set_horizontalalignment("left")
    # Where the labels start and on the foot of `level`, as large as the axis title it
    # replaces
    ax.annotate(
        header,
        xy=(0, 0),
        xycoords=(labels[0], level),
        ha="left",
        va="bottom",
        fontsize=rcParams["axes.labelsize"],
    )


def table_head(ax, title: str):
    """
    Rule off the head of a heatmap whose column labels stand upright, as in a table: a
    line along the top of the cells out to where the row labels start, see
    `table_rows`, and one up the left of the cells to the top of the column labels,
    `title` upright beside it on the line the column labels stand on.
    """
    fig = ax.figure
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    heads = ax.get_xticklabels()
    tallest = max(heads, key=lambda head: head.get_window_extent(renderer).height)
    rule = {"arrowstyle": "-", "linewidth": rcParams["axes.linewidth"]}
    for start in [(ax.get_yticklabels()[0], "axes fraction"), ("axes fraction", tallest)]:
        ax.annotate(
            "",
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 1),
            textcoords=start,
            arrowprops=rule | {"color": "black", "shrinkA": 0, "shrinkB": 0},
        )
    ax.annotate(
        title,
        xy=(0, 0),
        xycoords=("axes fraction", heads[0]),
        xytext=(-rcParams["xtick.major.pad"], 0),
        textcoords="offset points",
        rotation=90,
        ha="right",
        va="bottom",
        fontsize=rcParams["axes.labelsize"],
    )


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
    Biomass and other heating, hardly more than a line here, join the rest; their
    groups count in `reference_opex` and `electricity_balance`.
    """
    return reference_costs(
        results,
        "capital",
        r"Annualized capital costs $C_{a,\text{DE}}$",
        rest=("biomass", OTHER_HEATING),
    )


@figure
def reference_opex(results: Results):
    """
    Germany's annual operational costs, the marginal costs of the cost summary, in the
    cost optimum per investment period, stacked by technology group, which sum to the
    operational costs of `reference_features`. Here, the group of the coal and lignite
    power plants holds almost only the coal and lignite bought, some of it still after
    the plants retire, so it goes by the fuel, as natural gas and oil do; the legend
    names these four fuel groups after their purchases, as the thesis text does, so that
    no fuel reads as one of the technologies that burn it.
    """
    return reference_costs(
        results,
        "marginal",
        r"Annual operational costs $O_{a,\text{DE}}$",
        names={
            COAL_PLANTS: "coal and lignite purchases",
            "natural gas": "natural gas purchases",
            "oil": "oil purchases",
            "biomass": "biomass purchases",
        },
    )


def reference_costs(
    results: Results,
    kind: str,
    quantity: str,
    rest: tuple[str, ...] = (),
    names: dict[str, str] | None = None,
):
    """
    The costs of `kind` in the cost optimum per investment period, stacked by group and
    named `quantity` on the axis, the groups of `rest` folded into the rest and those of
    `names` called so; the frame drawn keeps every technology.
    """
    names = names or {}
    costs = optimum(results.costs("DE", kind)) / 1e9
    stacked = by_group(costs)
    # A group too thin to read joins the rest, as do the groups of `rest`, so the legend
    # names only what shows and the stack keeps its sum; up to about two points, a slice
    # between two others reads as a line
    tallest = stacked.sum(axis="columns").max()
    thin = stacked.columns[
        ((stacked.max() < 2 * THIN * tallest) | stacked.columns.isin(rest))
        & (stacked.columns != OTHER)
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
            label=textwrap.fill(names.get(group, group), LEGEND_WIDTH),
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
    groups = drawn.index.map(group_of)
    drawn.index = pd.MultiIndex.from_arrays(
        [groups.map(lambda group: names.get(group, group)), drawn.index],
        names=["group", "technology"],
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
