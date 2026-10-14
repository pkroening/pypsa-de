# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The numbers the results chapter states besides its figures and tables, one set per
section, each a row per value with its unit and what it measures, so that every number
of the prose comes from a generated file: values read off what a figure or table shows,
such as a ratio or a range (`DERIVED`), and values the study holds that no figure or
table shows, such as the multiplier of a constraint or the flows of a carrier (`STUDY`).
"""

from collections.abc import Callable
from functools import cache

import pandas as pd
import pypsa
import yaml

from scripts.regional.components import in_country
from scripts.report.data import (
    ELECTRICITY,
    OPTIMUM,
    RUN_LEVELS,
    Results,
    by_run,
    change,
    envelope,
    explored,
    optimum,
    run,
)
from scripts.report.figures import (
    CAPACITIES,
    FEATURE_OBJECTIVES,
    FEATURE_PANELS,
    FLEXIBILITY,
    FLEXIBILITY_OBJECTIVES,
    INVESTMENTS,
    READING_SLACK,
    installed_capacities,
    installed_capital,
    slack_name,
)

VALUES: dict[str, Callable] = {}

DERIVED: str = "derived"  # read off what a figure or table shows
STUDY: str = "study"  # held by the summaries or networks of the study alone
# Germany's area on 31 December 2024 after the Statistisches Bundesamt (2025), in km²,
# against which chapter 4 reads the claimed land
GERMANY_AREA: float = 357_683.0
HOURS: float = 8760.0  # of a year, to read an annual energy as a mean power
CO2_ROW: str = "GlobalConstraint-co2_limit-DE"
SUFFICIENCY_ROW: str = "GlobalConstraint-self_sufficiency-DE"
ONSHORE: str = "onwind"
OFFSHORE: list[str] = ["offwind-ac", "offwind-dc", "offwind-float"]
# The alternatives chapter 4 groups as replacing fossil fuels, and the two it sets
# apart from the other alternatives targeting the features in the design space
FUEL_GROUP: list[str] = [
    "min-opex",
    "min-co2_emissions",
    "min-imports_PE_net_carrier",
    "min-imports_PE_fossil_net_carrier",
]
APART: list[str] = ["min-land", "min-inequality_investment_capita_quadratic"]
INEQUALITY: list[str] = [o for o in FEATURE_OBJECTIVES if "inequality" in o]
# The nominal attribute that the annualized capital costs of a component class are paid
# on
NOMINAL: dict[str, str] = {
    "Generator": "p_nom_opt",
    "Line": "s_nom_opt",
    "Link": "p_nom_opt",
    "Store": "e_nom_opt",
    "StorageUnit": "p_nom_opt",
}
ELECTRICITY_IMPORTS: str = "imports_PE_electricity_net_carrier"
NON_FOSSIL_IMPORTS: str = "imports_PE_synfuel_net_carrier"
ALL_IMPORTS: str = "imports_PE_net_carrier"


def values(func: Callable) -> Callable:
    VALUES[func.__name__] = func
    return func


@values
def values_cost_optimal(results: Results) -> pd.DataFrame:
    """
    The cost-optimal transition pathway: the multipliers of Germany's carbon dioxide
    constraint, the land that onshore wind and solar parks claim, the growth of the
    claimed land and of the capacities of `reference_features` from the first to the
    last investment period, the claimed land against Germany's area, the share of
    electricity and non-fossil fuels in the imports of the last period, and the wind
    expansion of the last period against the nodal potentials.
    """
    reference = optimum(results.features("DE"))
    horizons = results.study.x
    first, last = horizons[0], horizons[-1]
    co2 = results.constraint(CO2_ROW).xs(OPTIMUM, level=RUN_LEVELS[:2])
    land = onshore_and_parks(results, claimed=True).xs(OPTIMUM, level=RUN_LEVELS[:2])
    rows = []

    for horizon in horizons:
        rows.append(
            entry(
                f"co2_multiplier_{horizon}",
                abs(co2.loc[horizon, "mu_max_eur"]),
                "EUR/t",
                STUDY,
                f"Multiplier of Germany's carbon dioxide constraint in {horizon}, "
                "nonzero where the constraint binds",
            )
        )
    for horizon in horizons:
        for part in land.columns:
            rows.append(
                entry(
                    f"land_{part.replace(' ', '_')}_{horizon}",
                    land.loc[horizon, part],
                    "km2",
                    STUDY,
                    f"Land claimed by {part} in {horizon}",
                )
            )
    rows += [
        entry(
            "land_growth",
            reference.loc[last, "land"] / reference.loc[first, "land"],
            "-",
            DERIVED,
            f"Claimed land in {last} over the claimed land in {first}",
        ),
        entry(
            f"land_{last}_share_of_germany",
            100 * reference.loc[last, "land"] / GERMANY_AREA,
            "%",
            DERIVED,
            f"Claimed land in {last} against Germany's area of {GERMANY_AREA:.0f} km2",
        ),
    ]
    for feature, name in CAPACITIES.items():
        rows.append(
            entry(
                f"{feature}_growth",
                reference.loc[last, feature] / reference.loc[first, feature],
                "-",
                DERIVED,
                f"Capacity of {plain(name)} in {last} over the one in {first}",
            )
        )
    # The wind expansion against the nodal potentials in the last period: the nodes
    # whose onshore wind reaches the installable potential, the nodes that get no new
    # onshore wind and whether these lie south of the others, the onshore potential left
    # unused, and how much of the offshore potential is built
    nodal = wind_per_node(results, last)
    onshore = nodal.loc["onshore"]
    offshore = nodal.loc["offshore"]
    filled = onshore.extendable >= (1 - 1e-3) * onshore.potential
    untouched = onshore.extendable < 1e-2
    unused = (onshore.potential - onshore.extendable).clip(lower=0).sum()
    rows += [
        entry(
            f"wind_onshore_nodes_{last}",
            len(onshore),
            "-",
            STUDY,
            f"German nodes with an installable potential of onshore wind in {last}",
        ),
        entry(
            f"wind_onshore_nodes_at_potential_{last}",
            filled.sum(),
            "-",
            STUDY,
            f"German nodes whose onshore wind capacity built from {first} on reaches "
            f"the installable potential in {last}",
        ),
        entry(
            f"wind_onshore_nodes_without_expansion_{last}",
            untouched.sum(),
            "-",
            STUDY,
            f"German nodes with no onshore wind capacity built from {first} on in "
            f"{last}",
        ),
        entry(
            f"wind_onshore_unexpanded_nodes_southernmost_{last}",
            onshore.latitude[untouched].max() < onshore.latitude[~untouched].min(),
            "-",
            STUDY,
            f"Whether the nodes with no onshore wind capacity built from {first} on "
            f"lie south of every other German node in {last}, one where they do",
        ),
        entry(
            f"wind_onshore_unused_potential_{last}",
            unused,
            "GW",
            STUDY,
            f"Installable potential of onshore wind in Germany left unused in {last}",
        ),
        entry(
            f"wind_onshore_unused_potential_share_{last}",
            100 * unused / onshore.potential.sum(),
            "%",
            STUDY,
            f"Installable potential of onshore wind in Germany left unused in {last} "
            "against the whole potential",
        ),
        entry(
            f"wind_offshore_potential_built_share_{last}",
            100 * offshore.extendable.sum() / offshore.potential.sum(),
            "%",
            STUDY,
            f"Offshore wind capacity built from {first} on in {last} against the "
            "installable potential",
        ),
        entry(
            f"wind_offshore_nodes_below_potential_{last}",
            (offshore.extendable < (1 - 1e-3) * offshore.potential).sum(),
            "-",
            STUDY,
            f"German nodes whose offshore wind capacity built from {first} on stays "
            f"below the installable potential in {last}",
        ),
    ]
    imports = reference.loc[last]
    rows.append(
        entry(
            f"imports_{last}_share_electricity_non_fossil",
            100
            * (imports[ELECTRICITY_IMPORTS] + imports[NON_FOSSIL_IMPORTS])
            / imports[ALL_IMPORTS],
            "%",
            DERIVED,
            f"Imports of electricity and non-fossil fuels in {last} against the "
            "imports of all carriers",
        )
    )

    return collected(rows)


@values
def values_ranges(results: Results) -> pd.DataFrame:
    """
    The capacity and feature ranges: the extremes against the cost optimum, how far the
    wind capacity maximizations reach the installable potentials and how far the
    highest wind capacity exceeds the cost optimum, what the capacity minimizations
    build and replace, when the capacity maximizations build and how
    their turbines run, how far the alternatives targeting the features lower these
    features, the emissions, the claimed land and the inequality of the
    alternatives chapter 4 names, and the highest electricity imports as a mean power.
    """
    frame = results.features("DE")
    reference = optimum(frame)
    horizons = results.study.x
    first, last = horizons[0], horizons[-1]
    widest = max(results.study.slacks, key=float)
    widest_name = slack_name(widest)
    reading = READING_SLACK
    reading_name = slack_name(reading)
    rows = []

    # The extremes of `capacity_bands` against the cost optimum
    for feature, bound, slack in [
        ("capac_pv", "max", widest),
        ("capac_wind", "min", widest),
        ("capac_H2_El", "max", reading),
        ("capac_turbine", "max", reading),
        ("capac_battery", "max", reading),
    ]:
        extreme = envelope(frame, feature, slack).loc[last, bound]
        name = CAPACITIES[feature]
        rows.append(
            entry(
                f"{feature}_{bound}_{slack_name(slack)}_{last}_over_optimum",
                extreme / reference.loc[last, feature],
                "-",
                DERIVED,
                f"{'Highest' if bound == 'max' else 'Lowest'} capacity of "
                f"{plain(name)} in {last} at {percent(slack)} over the cost-optimal one",
            )
        )

    # The wind capacity maximizations against the installable potentials, which bound
    # the sum of the extendable vintages of a node under perfect foresight, in the run
    # of the most wind capacity at the reading slack in each of the last two periods
    at_reading = frame.xs(reading, level="slack")["capac_wind"]
    for horizon in horizons[-2:]:
        objective = at_reading.xs(horizon, level="horizon").idxmax()
        wind = wind_against_potential(
            results.network(horizon, objective, reading), horizon
        )
        for part, held in wind.items():
            for measure, text in [
                ("potential", f"Installable potential of {part} wind in Germany"),
                ("extendable", f"German {part} wind capacity built from {first} on"),
                ("fleet", f"German {part} wind capacity built before {first}"),
            ]:
                rows.append(
                    entry(
                        f"wind_{part}_{measure}_{horizon}",
                        held[measure],
                        "GW",
                        STUDY,
                        f"{text} in {horizon}, in {objective} at {percent(reading)}",
                    )
                )

    # The highest wind capacity of the last period against the cost optimum: the gap
    # against the potential the optimum leaves unused, see `values_cost_optimal`
    highest = envelope(frame, "capac_wind", reading).loc[last, "max"] / 1e3
    nodal = wind_per_node(results, last)
    rows += [
        entry(
            f"wind_max_{reading_name}_{last}_over_optimum_gap",
            highest - reference.loc[last, "capac_wind"] / 1e3,
            "GW",
            DERIVED,
            f"Highest wind capacity in {last} at {percent(reading)} minus the "
            "cost-optimal one",
        ),
        entry(
            f"wind_unused_potential_{last}",
            (nodal.potential - nodal.extendable).clip(lower=0).sum(),
            "GW",
            STUDY,
            "Installable potential of onshore and offshore wind in Germany that the "
            f"cost-optimal transition pathway leaves unused in {last}",
        ),
    ]

    # What the wind capacity minimization builds after the first period
    for slack in results.study.slacks:
        minimized = run(frame, "min-capac_wind", slack)
        for feature, part in [
            ("capac_wind_on", "onshore"),
            ("capac_wind_off", "offshore"),
        ]:
            rows.append(
                entry(
                    f"wind_min_{part}_largest_growth_{slack_name(slack)}",
                    minimized[feature].diff().loc[horizons[1:]].max() / 1e3,
                    "GW",
                    STUDY,
                    f"Largest growth of the {part} wind capacity from one period to "
                    f"the next after {first} in the wind capacity minimization at "
                    f"{percent(slack)}; at or below zero where it does not grow",
                )
            )

    # What replaces electrolysis and turbines in their capacity minimizations
    electrolysis = run(frame, "min-capac_H2_El", reading)
    for horizon in horizons[1:]:
        produced = (
            electrolysis.loc[horizon, "output_H2_El"]
            - reference.loc[horizon, "output_H2_El"]
        ) / 1e6
        imported = (
            electrolysis.loc[horizon, NON_FOSSIL_IMPORTS]
            - reference.loc[horizon, NON_FOSSIL_IMPORTS]
        ) / 1e6
        rows += [
            entry(
                f"electrolysis_min_output_change_{horizon}",
                produced,
                "TWh/a",
                STUDY,
                f"Change of the hydrogen output of electrolysis in {horizon} in the "
                f"electrolysis capacity minimization at {percent(reading)}",
            ),
            entry(
                f"electrolysis_min_non_fossil_imports_change_{horizon}",
                imported,
                "TWh/a",
                STUDY,
                f"Change of the imports of non-fossil fuels in {horizon} in the "
                f"electrolysis capacity minimization at {percent(reading)}",
            ),
            entry(
                f"electrolysis_min_replaced_share_{horizon}",
                100 * imported / -produced,
                "%",
                STUDY,
                f"Growth of the imports of non-fossil fuels against the fall of the "
                f"hydrogen output of electrolysis in {horizon}",
            ),
        ]
    generated = generation(results)
    optimal = generated.xs(OPTIMUM, level=RUN_LEVELS[:2])
    turbines = generated.xs(("min-capac_turbine", reading), level=RUN_LEVELS[:2])
    for horizon in horizons[1:]:
        for part in generated.columns:
            rows.append(
                entry(
                    f"turbine_min_{part.lower()}_generation_change_{horizon}",
                    turbines.loc[horizon, part] - optimal.loc[horizon, part],
                    "TWh/a",
                    STUDY,
                    f"Change of the electricity the {part} generate in {horizon} in "
                    f"the turbine capacity minimization at {percent(reading)}",
                )
            )
    capacities = onshore_and_parks(results)
    batteries = capacities.xs(("min-capac_battery", reading), level=RUN_LEVELS[:2])
    without = capacities.xs(OPTIMUM, level=RUN_LEVELS[:2])
    for part in capacities.columns:
        rows.append(
            entry(
                f"battery_min_{part.replace(' ', '_')}_change_{last}",
                batteries.loc[last, part] - without.loc[last, part],
                "GW",
                STUDY,
                f"Change of the {part} capacity in {last} in the battery capacity "
                f"minimization at {percent(reading)}",
            )
        )

    # When the maximizations of electrolysis, turbines and batteries build, and how
    # much the turbines then run
    for feature in ["capac_H2_El", "capac_turbine", "capac_battery"]:
        built = run(frame, f"max-{feature}", reading)[feature]
        rows.append(
            entry(
                f"{feature}_max_{reading_name}_built_in_{last}",
                100 * (built[last] - built[horizons[-2]]) / built[last],
                "%",
                DERIVED,
                f"Share of the capacity of {plain(CAPACITIES[feature])} in {last} "
                f"that its capacity maximization at {percent(reading)} adds in {last}",
            )
        )
    running = generated.xs(("max-capac_turbine", reading), level=RUN_LEVELS[:2])
    rows.append(
        entry(
            f"turbine_max_{reading_name}_{last}_generation_over_optimum",
            running.loc[last, "turbines"] / optimal.loc[last, "turbines"],
            "-",
            STUDY,
            f"Electricity of the turbines in {last} in the turbine capacity "
            f"maximization at {percent(reading)} over the cost-optimal one",
        )
    )
    # How the electrolysis and the batteries of their maximizations run
    produced = run(frame, "max-capac_H2_El", reading)["output_H2_El"]
    discharged = battery_discharge(results)
    rows += [
        entry(
            f"electrolysis_max_{reading_name}_{last}_output_over_optimum",
            produced.loc[last] / reference.loc[last, "output_H2_El"],
            "-",
            STUDY,
            f"Hydrogen output of electrolysis in {last} in the electrolysis capacity "
            f"maximization at {percent(reading)} over the cost-optimal one",
        ),
        entry(
            f"battery_max_{reading_name}_{last}_discharge_over_optimum",
            discharged.loc[("max-capac_battery", reading, last)]
            / discharged.loc[(*OPTIMUM, last)],
            "-",
            STUDY,
            f"Electricity the batteries discharge in {last} in the battery capacity "
            f"maximization at {percent(reading)} over the cost-optimal one",
        ),
    ]

    # How far each alternative targeting a feature lowers this feature in its best
    # period at the reading slack, as `objectives_features` shows it: the two
    # minimizations the feature ranges set apart, and the lowest of the others
    reduced = {}
    for objective, (feature, _) in FEATURE_OBJECTIVES.items():
        found = run(frame, objective, reading)
        if found is not None:
            moved = (found[feature] - reference[feature]) / reference[feature].abs()
            reduced[objective] = -100 * moved.min()
    reduced = pd.Series(reduced)
    apart = ["min-capex", "min-co2_emissions"]
    others = reduced.drop(apart)
    rows += [
        entry(
            f"{objective}_{reading_name}_largest_reduction",
            reduced[objective],
            "%",
            DERIVED,
            f"Largest reduction of the targeted feature against the cost optimum in "
            f"any period in {objective} at {percent(reading)}",
        )
        for objective in apart
    ]
    rows.append(
        entry(
            f"feature_objectives_{reading_name}_lowest_largest_reduction",
            others.min(),
            "%",
            DERIVED,
            f"Lowest of the largest reductions of the targeted feature in any period "
            f"among the other alternatives targeting the features at "
            f"{percent(reading)}, in {others.idxmin()}",
        )
    )

    # The emissions
    minimized = run(frame, "min-co2_emissions", widest)["co2_emissions"]
    lowered = reference["co2_emissions"] - minimized
    # The cumulative emissions the carbon dioxide minimization targets, each period
    # counted for the years up to the next one and the last for as many as the one
    # before, as `prepare_perfect_foresight` weighs them
    years = pd.Series(horizons, index=horizons).diff().shift(-1).ffill()
    cumulative = run(frame, "min-co2_emissions", reading)["co2_emissions"] @ years
    rows += [
        entry(
            f"co2_min_{widest_name}_largest_reduction",
            lowered.max() / 1e6,
            "Mt/a",
            DERIVED,
            f"Largest reduction of the carbon dioxide emissions against the cost "
            f"optimum in any period in the carbon dioxide minimization at "
            f"{percent(widest)}, in {lowered.idxmax()}",
        ),
        entry(
            "co2_optimum_decrease",
            (
                reference.loc[first, "co2_emissions"]
                - reference.loc[last, "co2_emissions"]
            )
            / 1e6,
            "Mt/a",
            DERIVED,
            f"Decrease of the cost-optimal carbon dioxide emissions from {first} to "
            f"{last}",
        ),
        entry(
            f"co2_min_{reading_name}_cumulative_reduction",
            100 * (1 - cumulative / (reference["co2_emissions"] @ years)),
            "%",
            DERIVED,
            f"Reduction of the cumulative carbon dioxide emissions over the transition "
            f"pathway against the cost optimum in the carbon dioxide minimization at "
            f"{percent(reading)}",
        ),
    ]

    # The claimed land
    land = onshore_and_parks(results, claimed=True)
    unclaimed = land.xs(OPTIMUM, level=RUN_LEVELS[:2])
    for slack in results.study.slacks:
        lowest = land.xs(("min-land", slack), level=RUN_LEVELS[:2])
        for part in land.columns:
            rows.append(
                entry(
                    f"land_min_{part.replace(' ', '_')}_land_change_{last}_"
                    f"{slack_name(slack)}",
                    lowest.loc[last, part] - unclaimed.loc[last, part],
                    "km2",
                    STUDY,
                    f"Change of the land claimed by {part} in {last} in the land-use "
                    f"minimization at {percent(slack)}",
                )
            )
    rows.append(
        entry(
            f"land_max_{widest_name}_{last}_share_of_germany",
            100 * envelope(frame, "land", widest).loc[last, "max"] / GERMANY_AREA,
            "%",
            DERIVED,
            f"Highest claimed land in {last} at {percent(widest)} against Germany's "
            f"area of {GERMANY_AREA:.0f} km2",
        )
    )

    # The inequality
    gini = "inequality_land_yield_gini"
    rows.append(
        entry(
            f"land_min_{reading_name}_{last}_land_gini_over_optimum",
            run(frame, "min-land", reading).loc[last, gini] / reference.loc[last, gini],
            "-",
            DERIVED,
            f"Gini coefficient of land use in {last} in the land-use minimization at "
            f"{percent(reading)} over the cost-optimal one",
        )
    )
    equalized = frame.xs("min-inequality_onwind_yield_quadratic", level="objective")[
        "inequality_onwind_potential_gini"
    ]
    for bound in ["min", "max"]:
        rows.append(
            entry(
                f"onwind_inequality_min_potential_gini_{bound}",
                equalized.agg(bound),
                "-",
                STUDY,
                f"{'Lowest' if bound == 'min' else 'Highest'} Gini coefficient of "
                "onshore wind per installable potential in any period and at any "
                "slack in the minimization of the inequality of onshore wind",
            )
        )

    # The electricity imports
    imports = explored(frame, widest)[ELECTRICITY_IMPORTS].xs(last, level="horizon")
    objective, slack = imports.idxmax()
    rows.append(
        entry(
            f"electricity_imports_max_{last}_mean_power",
            imports.max() / HOURS / 1e3,
            "GW",
            DERIVED,
            f"Highest electricity imports in {last}, in {objective} at "
            f"{percent(slack)}, as a mean power over the {HOURS:.0f} hours of a year",
        )
    )

    return collected(rows)


@values
def values_design_space(results: Results) -> pd.DataFrame:
    """
    The explored pathways at the reading slack, mostly in the last investment period.
    In capacities, as Section 4.2.2 reads them: what the PV capacity maximization and
    minimization build of PV and wind, what the maximizations of electrolysis, turbines
    and batteries leave of the other two and of PV and wind, where the cost optimum lies
    in the ranges of PV and wind, how far the alternatives targeting the features move
    from the cost optimum but the two chapter 4 sets apart, and the land-use
    minimization, one of these two. In annualized capital costs, the design space of
    Section 4.2.3: the ranges of PV, wind and their sum, which the appendix states, and
    how far the alternatives targeting the features move there.
    """
    return collected(capacity_rows(results) + capital_rows(results))


def capacity_rows(results: Results) -> list:
    """The values of `values_design_space` in installed capacities."""
    capacities, _ = installed_capacities(results)
    every = explored(capacities, READING_SLACK)
    last = results.study.x[-1]
    reading = percent(READING_SLACK)
    built = every.xs(last, level="horizon")
    optimal = built.loc[OPTIMUM]
    widths = built.max() - built.min()
    flexible = ["capac_H2_El", "capac_turbine", "capac_battery"]
    # The technologies as the descriptions name them inside a sentence
    named = {
        "capac_pv": "PV",
        "capac_wind": "wind",
        "capac_H2_El": "electrolysis",
        "capac_turbine": "turbine",
        "capac_battery": "battery",
    }

    pv_max = built.loc[("max-capac_pv", READING_SLACK)]
    pv_min = built.loc[("min-capac_pv", READING_SLACK)]
    rows = [
        entry(
            f"pv_max_capac_pv_{last}",
            pv_max["capac_pv"],
            "GW",
            DERIVED,
            f"PV capacity in {last} in the PV capacity maximization at {reading}",
        ),
        entry(
            f"pv_max_capac_wind_change_{last}",
            100 * (pv_max["capac_wind"] / optimal["capac_wind"] - 1),
            "%",
            DERIVED,
            f"Change of the wind capacity in {last} in the PV capacity maximization "
            f"at {reading} against the cost optimum",
        ),
        entry(
            f"pv_min_capac_wind_over_highest_{last}",
            pv_min["capac_wind"] / built["capac_wind"].max(),
            "-",
            DERIVED,
            f"Wind capacity in {last} in the PV capacity minimization at {reading} "
            f"over the highest wind capacity of the explored pathways",
        ),
    ]

    batteries = built.loc[("max-capac_battery", READING_SLACK)]
    for technology in ["capac_H2_El", "capac_turbine"]:
        rows.append(
            entry(
                f"battery_max_{technology}_over_optimum_{last}",
                batteries[technology] / optimal[technology],
                "-",
                DERIVED,
                f"{named[technology].capitalize()} capacity in {last} in the battery "
                f"capacity maximization at {reading} over the cost-optimal one",
            )
        )
    # The alternative highest in one of the three technologies against the cost optimum
    # in the other two, in every period from the second on
    for horizon in results.study.x[1:]:
        period = every.xs(horizon, level="horizon")
        reference = period.loc[OPTIMUM]
        ratios = [
            period.loc[period[technology].idxmax(), other] / reference[other]
            for technology in flexible
            for other in flexible
            if other != technology
        ]
        rows.append(
            entry(
                f"flexible_max_others_over_optimum_max_{horizon}",
                max(ratios),
                "-",
                DERIVED,
                f"Largest capacity of electrolysis, turbines or batteries in {horizon} "
                f"at {reading} over the cost-optimal one, in the alternatives with the "
                f"highest capacity of one of the other two",
            )
        )
    maximized = built.loc[[(f"max-{t}", READING_SLACK) for t in flexible]]
    generators = ["capac_pv", "capac_wind"]
    shares = (maximized[generators] - optimal[generators]).abs() / widths[generators]
    rows.append(
        entry(
            f"flexible_max_pv_wind_change_max_{last}",
            shares.max().max(),
            "-",
            DERIVED,
            f"Largest change of the PV or wind capacity in {last} against the cost "
            f"optimum in the maximizations of electrolysis, turbines and batteries at "
            f"{reading}, as a share of the range of the technology",
        )
    )
    for technology in generators:
        rows.append(
            entry(
                f"optimum_{technology}_position_{last}",
                (optimal[technology] - built[technology].min()) / widths[technology],
                "-",
                DERIVED,
                f"Position of the cost-optimal {named[technology]} capacity in "
                f"{last} in the range of the explored pathways at {reading}, from 0 at "
                f"the lowest to 1 at the highest",
            )
        )

    objectives = built.index.get_level_values("objective")
    close = built[objectives.isin(list(FEATURE_OBJECTIVES)) & ~objectives.isin(APART)]
    wind = 100 * (close["capac_wind"] / optimal["capac_wind"] - 1)
    others = [t for t in CAPACITIES if t != "capac_wind"]
    moved = ((close[others] - optimal[others]).abs() / widths[others]).max(axis=1)
    land = built.loc[("min-land", READING_SLACK)]
    rows += [
        entry(
            f"feature_alternatives_capac_wind_change_max_{last}",
            wind.abs().max(),
            "%",
            DERIVED,
            f"Largest change of the wind capacity in {last} against the cost optimum "
            f"in an alternative targeting a feature, but {' and '.join(APART)}, at up "
            f"to {reading}, in {' at '.join(map(str, wind.abs().idxmax()))}",
        ),
        entry(
            f"feature_alternatives_capac_other_change_max_{last}",
            moved.max(),
            "-",
            DERIVED,
            f"Largest change of the PV, electrolysis, turbine or battery capacity in "
            f"{last} in these alternatives, as a share of the range of the technology "
            f"at {reading}",
        ),
        entry(
            f"land_min_capac_wind_change_{last}",
            100 * (land["capac_wind"] / optimal["capac_wind"] - 1),
            "%",
            DERIVED,
            f"Change of the wind capacity in {last} in the land-use minimization at "
            f"{reading} against the cost optimum",
        ),
        entry(
            f"land_min_capac_battery_change_{last}",
            100 * (land["capac_battery"] / optimal["capac_battery"] - 1),
            "%",
            DERIVED,
            f"Change of the battery capacity in {last} in the land-use minimization at "
            f"{reading} against the cost optimum",
        ),
    ]
    # The alternatives replacing fossil fuels against the cost-optimal capacities
    # rather than the ranges
    fuel = built.loc[[(objective, READING_SLACK) for objective in FUEL_GROUP]]
    for technology in ["capac_H2_El", "capac_pv"]:
        changes = 100 * (fuel[technology] / optimal[technology] - 1)
        for bound, extreme in [("min", changes.min()), ("max", changes.max())]:
            rows.append(
                entry(
                    f"fuel_group_{technology}_change_{bound}_{last}",
                    extreme,
                    "%",
                    DERIVED,
                    f"{'Smallest' if bound == 'min' else 'Largest'} change of the "
                    f"{named[technology]} capacity in {last} against the cost optimum "
                    f"in the minimizations of the annual operational costs, the "
                    f"emissions, the imports of all carriers and the fossil imports at "
                    f"{reading}",
                )
            )

    return rows


def capital_rows(results: Results) -> list:
    """The values of `values_design_space` in annualized capital costs."""
    capital = explored(installed_capital(results), READING_SLACK)
    last = results.study.x[-1]
    reading = percent(READING_SLACK)
    points = capital.xs(last, level="horizon")
    reference = points.loc[OPTIMUM]
    spans = points.max() - points.min()
    both = points["capex_pv"] + points["capex_wind"]
    rows = [
        entry(
            f"pv_capital_range_{last}",
            spans["capex_pv"],
            "bn EUR/a",
            DERIVED,
            f"Range of the annualized capital costs of PV in {last} at {reading}",
        ),
        entry(
            f"wind_capital_range_{last}",
            spans["capex_wind"],
            "bn EUR/a",
            DERIVED,
            f"Range of the annualized capital costs of wind in {last} at {reading}",
        ),
        entry(
            f"pv_and_wind_capital_range_{last}",
            both.max() - both.min(),
            "bn EUR/a",
            DERIVED,
            f"Range of the sum of the annualized capital costs of PV and wind in "
            f"{last} at {reading}",
        ),
    ]

    objectives = points.index.get_level_values("objective")
    close = points[objectives.isin(list(FEATURE_OBJECTIVES)) & ~objectives.isin(APART)]
    wind = 100 * (close["capex_wind"] / reference["capex_wind"] - 1)
    others = [t for t in INVESTMENTS if t != "capex_wind"]
    moved = ((close[others] - reference[others]).abs() / spans[others]).max(axis=1)
    rows += [
        entry(
            f"feature_alternatives_wind_change_max_{last}",
            wind.abs().max(),
            "%",
            DERIVED,
            f"Largest change of the annualized capital costs of wind in {last} "
            f"against the cost optimum in an alternative targeting a feature, but "
            f"{' and '.join(APART)}, at up to {reading}, in "
            f"{' at '.join(map(str, wind.abs().idxmax()))}",
        ),
        entry(
            f"feature_alternatives_other_change_max_{last}",
            moved.max(),
            "-",
            DERIVED,
            f"Largest change of the annualized capital costs of PV, electrolysis, "
            f"turbines or batteries in {last} in these alternatives, as a share of the "
            f"range of the technology at {reading}",
        ),
    ]

    return rows


@values
def values_flexibility(results: Results) -> pd.DataFrame:
    """
    The flexibility indicators behind the design flexibility at the reading slack:
    those of PV and wind in the last period of the PV capacity maximization, and that
    of PV against the lowest one of the other technologies in the cost optimum of every
    period. Then the means over the periods, as the last column of
    `design_flexibility` shows them: the range of the alternatives targeting the
    features and how many alternatives targeting capacities stay below the optimum.
    Last, the narrowest and the widest range of a technology in annualized capital
    costs in the last period, which weigh the technologies in the mean width of a
    slice, see `design_space`.
    """
    frame = results.features("DE")
    horizons = results.study.x
    last = horizons[-1]
    reading = percent(READING_SLACK)
    indicator = {t: f"{FLEXIBILITY}_{t.removeprefix('capex_')}" for t in INVESTMENTS}
    technology_of = {column: t for t, column in indicator.items()}
    rows = []

    maximized = run(frame, "max-capac_pv", READING_SLACK).loc[last]
    for technology in ["capex_pv", "capex_wind"]:
        name = INVESTMENTS[technology]
        rows.append(
            entry(
                f"pv_max_indicator_{technology.removeprefix('capex_')}_{last}",
                maximized[indicator[technology]],
                "-",
                STUDY,
                f"Flexibility indicator of {plain(name)} in {last} in the PV capacity "
                f"maximization at {reading}",
            )
        )
    # The optimum is measured against every slack apart, see `design_flexibility_at`
    measured = frame.xs(("", READING_SLACK), level=RUN_LEVELS[:2])
    for horizon in horizons:
        held = measured.loc[horizon, list(indicator.values())]
        others = held.drop(indicator["capex_pv"])
        lowest = plain(INVESTMENTS[technology_of[others.idxmin()]])
        rows += [
            entry(
                f"optimum_indicator_pv_{horizon}",
                held[indicator["capex_pv"]],
                "-",
                STUDY,
                f"Flexibility indicator of PV in the cost optimum in {horizon} at "
                f"{reading}",
            ),
            entry(
                f"optimum_indicator_others_min_{horizon}",
                others.min(),
                "-",
                STUDY,
                f"Lowest flexibility indicator of the other technologies in the cost "
                f"optimum in {horizon} at {reading}, of {lowest}",
            ),
        ]

    means = frame[FLEXIBILITY].unstack("horizon")[horizons].mean(axis=1)
    optimum = means.loc[("", READING_SLACK)]
    features = means.reindex([(o, READING_SLACK) for o in FEATURE_OBJECTIVES]).dropna()
    capacities = means.reindex([(o, READING_SLACK) for o in FLEXIBILITY_OBJECTIVES])
    rows += [
        entry(
            "optimum_flexibility_mean",
            optimum,
            "-",
            DERIVED,
            f"Design flexibility of the cost optimum averaged over the periods at "
            f"{reading}",
        ),
        entry(
            "feature_alternatives_flexibility_mean_min",
            features.min(),
            "-",
            DERIVED,
            f"Lowest design flexibility averaged over the periods of an alternative "
            f"targeting a feature at {reading}, in {features.idxmin()[0]}",
        ),
        entry(
            "feature_alternatives_flexibility_mean_max",
            features.max(),
            "-",
            DERIVED,
            f"Highest design flexibility averaged over the periods of an alternative "
            f"targeting a feature at {reading}, in {features.idxmax()[0]}",
        ),
        entry(
            "capacity_alternatives_below_optimum",
            int((capacities < optimum).sum()),
            f"of {capacities.notna().sum()}",
            DERIVED,
            f"Alternatives targeting capacities whose design flexibility averaged over "
            f"the periods stays below that of the cost optimum at {reading}",
        ),
    ]

    capital = explored(installed_capital(results), READING_SLACK)
    points = capital.xs(last, level="horizon")
    spans = points.max() - points.min()
    for bound, span, technology in [
        ("min", spans.min(), spans.idxmin()),
        ("max", spans.max(), spans.idxmax()),
    ]:
        rows.append(
            entry(
                f"capital_range_{bound}_{last}",
                span,
                "bn EUR/a",
                DERIVED,
                f"{'Narrowest' if bound == 'min' else 'Widest'} range of the "
                f"annualized capital costs of a technology in {last} at {reading}, of "
                f"{plain(INVESTMENTS[technology])}",
            )
        )

    return collected(rows)


@values
def values_tradeoffs(results: Results) -> pd.DataFrame:
    """
    The feature trade-offs: how far the alternatives targeting the features move the
    features off the cost optimum, as the means over the investment periods that
    `feature_heatmap` shows, relative to the magnitude of the optimum's mean; the
    electricity imports of the land-use minimization in every period; and the
    multiplier of Germany's self-sufficiency constraint in that alternative.
    """
    frame = results.features("DE")
    last = results.study.x[-1]
    means = frame.groupby(level=RUN_LEVELS[:2]).mean()
    moved = 100 * (means - means.loc[OPTIMUM]) / means.loc[OPTIMUM].abs()
    titles = {feature: title for feature, (title, *_) in FEATURE_PANELS.items()}
    rows = []

    def moving(objective: str, slack: str, feature: str) -> dict:
        """The change of the period mean of `feature` in one alternative."""
        return entry(
            f"{objective}_{slack_name(slack)}_{feature}_change",
            moved.loc[(objective, slack), feature],
            "%",
            DERIVED,
            f"Change of the mean of the {titles[feature].lower()} over the periods in "
            f"{objective} at {percent(slack)}",
        )

    for objective in FUEL_GROUP[:1] + FUEL_GROUP[2:]:
        rows.append(moving(objective, READING_SLACK, "co2_emissions"))
    for objective in FUEL_GROUP:
        rows += [
            moving(objective, READING_SLACK, "land"),
            moving(objective, READING_SLACK, "capex"),
        ]
    for feature in ["land", *[FEATURE_OBJECTIVES[o][0] for o in INEQUALITY]]:
        rows.append(moving("min-land", READING_SLACK, feature))
    rows.append(moving("min-land", READING_SLACK, ELECTRICITY_IMPORTS))
    # Per period as well, of which only the last one is drawn, see `feature_heatmap`
    imports = change(frame, ELECTRICITY_IMPORTS)
    for horizon in results.study.x:
        rows.append(
            entry(
                f"min-land_{slack_name(READING_SLACK)}_{ELECTRICITY_IMPORTS}_change_"
                f"{horizon}",
                100 * imports.loc[("min-land", READING_SLACK, horizon)],
                "%",
                DERIVED if horizon == last else STUDY,
                f"Change of the electricity imports in {horizon} in the land-use "
                f"minimization at {percent(READING_SLACK)}",
            )
        )
    sufficiency = results.constraint(SUFFICIENCY_ROW)
    for slack in results.study.slacks:
        held = sufficiency.loc[("min-land", slack, last)]
        rows += [
            entry(
                f"min-land_{slack_name(slack)}_self_sufficiency_active_{last}",
                held["active"],
                "-",
                STUDY,
                f"Whether Germany's self-sufficiency constraint binds in {last} in the "
                f"land-use minimization at {percent(slack)}, one where it does",
            ),
            entry(
                f"min-land_{slack_name(slack)}_self_sufficiency_multiplier_{last}",
                abs(held["mu_max_eur"]),
                "EUR/MWh",
                STUDY,
                f"Multiplier of Germany's self-sufficiency constraint in {last} in the "
                f"land-use minimization at {percent(slack)}",
            ),
        ]
    for objective in INEQUALITY:
        rows.append(moving(objective, READING_SLACK, "cost"))
    rows.append(
        moving("min-inequality_investment_capita_quadratic", READING_SLACK, "land")
    )
    for slack in [s for s in results.study.slacks if s != READING_SLACK]:
        for objective in FUEL_GROUP:
            rows.append(moving(objective, slack, "land"))

    return collected(rows)


@values
def values_limitations(results: Results) -> pd.DataFrame:
    """
    The limitations: how far the budget of the reading slack on the total annualized
    costs of the last investment period, which hold the capacities of the earlier
    periods as well, reaches against what that period decides itself in the cost
    optimum, the annualized capital costs of the German capacities built in it and its
    annual operational costs.
    """
    reference = optimum(results.features("DE"))
    last = results.study.x[-1]
    built = capital_built_in(results.network(last), last)
    budget = float(READING_SLACK) * reference.loc[last, "cost"] / 1e9
    decided = built + reference.loc[last, "opex"] / 1e9
    rows = [
        entry(
            f"capital_new_{last}",
            built,
            "bn EUR/a",
            STUDY,
            f"Annualized capital costs of the German capacities built in {last} in the "
            "cost optimum",
        ),
        entry(
            f"slack_budget_over_new_and_opex_{last}",
            100 * budget / decided,
            "%",
            STUDY,
            f"Budget of the relative slack of {percent(READING_SLACK)} on the total "
            f"annualized costs of {last} against the annualized capital costs of the "
            f"capacities built in {last} and the annual operational costs of {last}, "
            "in the cost optimum",
        ),
    ]

    return collected(rows)


def onshore_and_parks(results: Results, claimed: bool = False) -> pd.DataFrame:
    """
    The capacities of onshore wind and of solar parks per run and horizon in GW, the
    German generators of the carriers the land feature weighs, or the land they claim
    in km², by the weights of the land feature.
    """
    land = feature_weights(results, "land", "Generator")
    capacities = results.nodal_capacities("DE").xs("Generator", level="component")
    carriers = capacities.index.get_level_values("carrier")
    if claimed:
        capacities = capacities.mul(carriers.map(land).fillna(0.0).to_numpy(), axis=0)
    else:
        capacities = capacities / 1e3
    parts = {
        "onshore wind": capacities[carriers == ONSHORE].sum(),
        "solar parks": capacities[carriers.isin(set(land) - {ONSHORE})].sum(),
    }

    return by_run(pd.DataFrame(parts).T)


def battery_discharge(results: Results) -> pd.Series:
    """
    The electricity German batteries discharge per run and horizon, in TWh a year: what
    the dischargers of the stores the battery capacity weighs supply to the electricity
    buses.
    """
    balance = results.nodal_energy_balance("DE")
    balance = balance[balance.index.get_level_values("bus_carrier").isin(ELECTRICITY)]
    carriers = balance.index.get_level_values("carrier")
    dischargers = ["battery discharger", "home battery discharger"]
    parts = {"batteries": balance[carriers.isin(dischargers)].sum() / 1e6}

    return by_run(pd.DataFrame(parts).T)["batteries"]


def capital_built_in(network: pypsa.Network, horizon: int) -> float:
    """
    The annualized capital costs of the German capacities built in `horizon`, in
    billion euros a year, Germany holding its components the way the cost rows group
    them, see `in_country`.
    """
    total = 0.0
    for component, nominal in NOMINAL.items():
        static = network.components[component].static
        if static.empty or "build_year" not in static:
            continue
        built = in_country(network, component, "DE") & (static["build_year"] == horizon)
        total += (static["capital_cost"] * static[nominal])[built].sum()

    return total / 1e9


def generation(results: Results) -> pd.DataFrame:
    """
    The electricity German turbines and CHPs generate per run and horizon, in TWh a
    year: what the carriers of the turbine capacity and every CHP supply to the
    electricity buses.
    """
    turbines = feature_weights(results, "capac_turbine", "Link")
    balance = results.nodal_energy_balance("DE")
    balance = balance[balance.index.get_level_values("bus_carrier").isin(ELECTRICITY)]
    carriers = balance.index.get_level_values("carrier")
    parts = {
        "turbines": balance[carriers.isin(list(turbines))].sum() / 1e6,
        "CHPs": balance[carriers.str.contains("CHP")].sum() / 1e6,
    }

    return by_run(pd.DataFrame(parts).T)


@cache
def wind_per_node(results: Results, horizon: int) -> pd.DataFrame:
    """
    The German wind generators active in `horizon` in the cost optimum, per part
    (onshore, offshore) and node, in GW: the installable potential of the node, which
    every vintage carries and which bounds the sum of the extendable vintages under
    perfect foresight, what these vintages hold, the fleet that stands besides them,
    and the latitude of the node.
    """
    network = results.network(horizon)
    generators = network.generators
    german = generators[generators.bus.str.startswith("DE")]
    active = german[
        (german.build_year <= horizon) & (german.build_year + german.lifetime > horizon)
    ]
    parts = []
    for part, carriers in [("onshore", [ONSHORE]), ("offshore", OFFSHORE)]:
        wind = active[active.carrier.isin(carriers)]
        extendable = wind[wind.p_nom_extendable]
        held = pd.DataFrame(
            {
                "potential": extendable[extendable.build_year == horizon]
                .groupby("bus")
                .p_nom_max.sum(),
                "extendable": extendable.groupby("bus").p_nom_opt.sum(),
                "fleet": wind[~wind.p_nom_extendable].groupby("bus").p_nom_opt.sum(),
            }
        ).fillna(0.0)
        held /= 1e3
        held["latitude"] = network.buses.loc[held.index, "y"]
        parts.append(pd.concat({part: held}, names=["part"]))

    return pd.concat(parts)


def wind_against_potential(
    network: pypsa.Network, horizon: int
) -> dict[str, dict[str, float]]:
    """
    The German wind generators active in `horizon`, onshore and offshore, in GW: the
    installable potential, which every vintage of a node carries and which bounds the
    sum of the extendable vintages under perfect foresight, what these vintages hold,
    and the fleet that stands besides them.
    """
    generators = network.generators
    german = generators[generators.bus.str.startswith("DE")]
    active = german[
        (german.build_year <= horizon) & (german.build_year + german.lifetime > horizon)
    ]
    held = {}
    for part, carriers in [("onshore", [ONSHORE]), ("offshore", OFFSHORE)]:
        wind = active[active.carrier.isin(carriers)]
        extendable = wind[wind.p_nom_extendable]
        held[part] = {
            "potential": extendable[extendable.build_year == horizon].p_nom_max.sum()
            / 1e3,
            "extendable": extendable.p_nom_opt.sum() / 1e3,
            "fleet": wind[~wind.p_nom_extendable].p_nom_opt.sum() / 1e3,
        }

    return held


def feature_weights(results: Results, feature: str, component: str) -> dict[str, float]:
    """The weights per carrier of a static feature of the mga config."""
    with open(results.config) as file:
        features = yaml.safe_load(file)["mga"]["features"]

    return features[feature]["weights"]["static"][component]["p_nom"]


def plain(name: str) -> str:
    """A technology named as the running text names it, lowercase but an abbreviation."""
    return name if name.isupper() else name.lower()


def percent(slack: str) -> str:
    """A slack written as the prose writes it, such as `5 %`."""
    return f"{float(slack) * 100:g} %"


def entry(key: str, value: float, unit: str, kind: str, description: str) -> dict:
    """A row of a set of values."""
    return {
        "key": key,
        "value": float(value),
        "unit": unit,
        "kind": kind,
        "description": description,
    }


def collected(rows: list[dict]) -> pd.DataFrame:
    """The rows of a set of values as one frame, a row per value."""
    return pd.DataFrame(rows).set_index("key")
