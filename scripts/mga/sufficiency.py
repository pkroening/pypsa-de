# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
How much of the energy it uses a country has to produce itself.

A country may cover its demand from abroad wherever that is cheaper, which leaves its
design resting on the build-out of its neighbours. A self-sufficiency limit closes
that off: what enters a country over a year is bounded by a share of what the country
produces itself, following van Greevenbroek et al. (2025),
https://doi.org/10.1038/s41893-025-01556-2, who hold every country to

    I_C <= (1 - gamma) / gamma * L_C,

the net inflow against the home production, so that at least `gamma` of the energy the
country uses comes from inside it.

What enters is counted by the import family, see `scripts.mga.features.imports`: every
flow crossing the border, signed by the direction it crosses in and read at the
receiving bus, and whatever the model buys outside itself. Under
`regionalise_eu_buses` a country's fossil supply hangs off a bus of its own, so it is
a purchase rather than a border crossing; either way it is an import and never a home
production, which is what keeps a country from covering its demand with imported gas
and calling itself self-sufficient.

The home production is what the country's own resources yield, in the reading of van
Greevenbroek et al.:

- every generator on a bus of the country whose carrier the feature does not name as
  bought outside and whose output is not bounded at or below zero, a heat vent taking
  energy rather than giving it,
- the dispatch of a storage unit an inflow drives, the reservoir hydro power a
  country's rainfall fills; a pumped store gives back only what it took,
- the ambient heat a heat pump lifts, `efficiency - 1` of what it draws, a resource of
  the country the way the wind over it is,
- what a link the config names under `converted` delivers, `efficiency` of what it
  draws: van Greevenbroek et al. count the electricity a nuclear plant produces as the
  country's own, so neither is the uranium it splits an import nor is it a production,
  and the fuel a conversion stands for, read off the bus it draws from, is left out of
  the generators above. A fuel both bought outside and converted would be counted
  twice, which is refused.

The row is read per horizon rather than over the pathway, so that what one period
imports cannot be covered by what another produces, and it carries no right hand side:
both sides are energy of the same year and the share sits on the coefficients.
"""

import logging
import operator
from functools import reduce

import pandas as pd
import pypsa
import xarray as xr
from linopy.expressions import LinearExpression

from scripts.mga.features.imports import (
    BOUGHT_OUTSIDE,
    carries_imports,
    import_weights,
    import_weights_config,
)
from scripts.mga.periods import PERIOD, horizons_of
from scripts.regional.components import in_country

logger = logging.getLogger(__name__)


SELF_SUFFICIENCY: str = "self_sufficiency"
"""The config block the levels are read from, and the type of the rows they become."""

LEVELS: str = "levels"
"""The share every country holds, per planning horizon; a horizon without one is free."""

FEATURE: str = "feature"
"""The import feature naming what enters a country, `imports_PE` by default."""

DEFAULT_FEATURE: str = "imports_PE"

CONVERTED: str = "converted"
"""The links whose delivery is a production of the country, per carrier and weight."""

# The links whose efficiency stands for a resource rather than for a conversion: a heat
# pump lifts more heat than it draws electricity, and the difference is ambient heat of
# the country it stands in
AMBIENT: str = "heat pump"


def self_sufficiency_limit_name(country: str, period: int | None = None) -> str:
    """The name of the row holding one country to its share, in one horizon."""
    name = f"{SELF_SUFFICIENCY}-{country}"

    return name if period is None else f"{name}-{int(period)}"


def snapshots_of(n: pypsa.Network, period: int | None) -> pd.Index:
    """The snapshots of one horizon, all of them where the network spans one."""
    if period is None:
        return n.snapshots

    return n.snapshots[n.snapshots.get_level_values(PERIOD) == period]


def flow_sum(
    n: pypsa.Network, component: str, attr: str, w: pd.Series, window: pd.Index
) -> LinearExpression | None:
    """
    Sum a weighted flow over the snapshots of one horizon, every snapshot counted with
    the hours it stands for. None where the model holds a variable of none of the
    components weighted.
    """
    variable = n.model[f"{component}-{attr}"]
    w = w.reindex(variable.indexes["name"], fill_value=0.0)
    w = w[w != 0]
    if w.empty:
        return None

    hours = n.snapshot_weightings.objective.loc[window]

    return (variable.loc[window, w.index] * w * hours).sum()


def converted_fuels(n: pypsa.Network, converted: dict | None) -> set[str]:
    """
    The carriers a conversion draws, read off the bus every link of `converted` takes
    from: what a country splits or burns to produce is neither its own resource nor an
    import of its own, only what the conversion delivers counts.
    """
    links = n.links
    drawn = links.loc[links["carrier"].isin(converted or {}), "bus0"]

    return set(drawn.map(n.buses["carrier"]).dropna())


def production_weights(
    n: pypsa.Network,
    weights_config: dict,
    country: str,
    groupers: dict[str, pd.Series] | None = None,
    converted: dict | None = None,
) -> dict[tuple[str, str], pd.Series]:
    """
    Spread a weight of one over everything a country produces itself, per component
    class and the variable the weight applies to, see the module docstring. A generator
    the feature names as bought outside is an import instead, one whose carrier a
    conversion draws is counted by what that delivers, one bounded at or below zero
    takes energy rather than giving it, and a storage unit without an inflow gives back
    only what it took.
    """
    purchases = set(weights_config.get(BOUGHT_OUTSIDE) or {}) | converted_fuels(
        n, converted
    )

    weights = {}

    generators = n.generators
    own = (
        in_country(n, "Generator", country, groupers)
        & ~generators["carrier"].isin(purchases)
        & (generators["p_max_pu"] > 0)
        & generators.index.isin(n.components["Generator"].active_assets)
    )
    if own.any():
        weights[("Generator", "p")] = pd.Series(1.0, index=generators.index[own])

    units = n.storage_units
    inflow = n.storage_units_t["inflow"]
    fed = inflow.columns[inflow.sum() > 0] if not inflow.empty else units.index[:0]
    driven = (
        in_country(n, "StorageUnit", country, groupers)
        & units.index.isin(fed)
        & units.index.isin(n.components["StorageUnit"].active_assets)
    )
    if driven.any():
        weights[("StorageUnit", "p_dispatch")] = pd.Series(
            1.0, index=units.index[driven]
        )

    return weights


def _links_of(
    n: pypsa.Network,
    named: pd.Series,
    country: str,
    groupers: dict[str, pd.Series] | None = None,
) -> pd.Index:
    """The links of a country the model holds a flow of, among those named."""
    names = n.links.index[
        named
        & in_country(n, "Link", country, groupers)
        & n.links.index.isin(n.components["Link"].active_assets)
    ]

    return names.intersection(n.model["Link-p"].indexes["name"])


def _delivered(
    n: pypsa.Network, names: pd.Index, window: pd.Index, factors: pd.DataFrame
) -> LinearExpression:
    """
    Sum what the links deliver over one horizon, `factors` of what they draw per
    snapshot and component, weighted by the hours every snapshot stands for. The factor
    follows the efficiency over the snapshots rather than being taken as the one
    constant `constant_port_efficiency` would ask for, a heat pump's varying with the
    weather.
    """
    flows = n.model["Link-p"].loc[window, names]
    weights = xr.DataArray(
        factors.to_numpy(),
        coords=[flows.indexes["snapshot"], flows.indexes["name"]],
        dims=["snapshot", "name"],
    )

    return (flows * weights * n.snapshot_weightings.objective.loc[window]).sum()


def ambient_heat(
    n: pypsa.Network,
    country: str,
    window: pd.Index,
    groupers: dict[str, pd.Series] | None = None,
) -> LinearExpression | None:
    """
    The ambient heat the heat pumps of a country lift over one horizon: `efficiency -
    1` of what they draw, the part of what they deliver no bus of the model supplies.
    """
    names = _links_of(
        n, n.links["carrier"].str.contains(AMBIENT, na=False), country, groupers
    )
    if names.empty:
        return None

    lifted = n.get_switchable_as_dense("Link", "efficiency", inds=names).loc[window]

    return _delivered(n, names, window, lifted - 1.0)


def converted_production(
    n: pypsa.Network,
    converted: dict | None,
    country: str,
    window: pd.Index,
    groupers: dict[str, pd.Series] | None = None,
) -> LinearExpression | None:
    """
    What the conversions of a country deliver over one horizon, `efficiency` of what
    they draw times the weight their carrier carries: the electricity a nuclear plant
    produces is the country's own, the uranium it splits neither an import nor a
    production of it, see `converted_fuels`.
    """
    carriers = converted or {}
    names = _links_of(n, n.links["carrier"].isin(carriers), country, groupers)
    if names.empty:
        return None

    efficiency = n.get_switchable_as_dense("Link", "efficiency", inds=names).loc[window]
    weights = n.links.loc[names, "carrier"].map(carriers).astype(float)

    return _delivered(n, names, window, efficiency.mul(weights, axis="columns"))


def self_sufficiency_levels(config: dict) -> dict[int, float]:
    """
    The share every country holds in a horizon, per year, read off the config block. A
    horizon named without a level is free, and a level outside `(0, 1]` is no share.
    """
    levels = {}
    for year, level in ((config or {}).get(LEVELS) or {}).items():
        if not level:
            continue
        if not 0 < level <= 1:
            raise ValueError(
                f"A self-sufficiency level is the share of its energy a country "
                f"produces itself, in (0, 1], not {level} for {year}."
            )
        levels[int(year)] = float(level)

    return levels


def add_self_sufficiency_limits(
    n: pypsa.Network, planning_horizons: str | int | None = None
) -> None:
    """
    Hold every country to the share of its energy it produces itself, one row per
    country and horizon, see the module docstring. A no-op without a level: the config
    block names one per planning horizon, a horizon left without one is free, and a
    level holding no horizon of the study is reported and left unused. A country
    nothing enters carries no row; one that produces nothing is refused, there being no
    share of nothing to bound the inflow by.
    """
    levels = self_sufficiency_levels(n.config.get(SELF_SUFFICIENCY) or {})
    if not levels:
        return

    scheduled = {
        int(year)
        for year in ((n.config.get("scenario") or {}).get("planning_horizons") or [])
    }
    unscheduled = sorted(set(levels) - scheduled) if scheduled else []
    if unscheduled:
        # A config stacked on another keeps the levels of the horizons it drops, the
        # test case its 2045 say, so an unscheduled year is reported rather than refused
        logger.warning(
            f"The self-sufficiency levels of {unscheduled} hold no horizon of this study, which runs over {sorted(scheduled)}."
        )

    config = n.config[SELF_SUFFICIENCY]
    feature = config.get(FEATURE) or DEFAULT_FEATURE
    spec = (((n.config.get("mga") or {}).get("features") or {}) or {}).get(feature)
    if not carries_imports(spec):
        raise ValueError(
            f"A self-sufficiency limit counts what enters a country with an import "
            f"feature of the mga config, and {feature} is none."
        )
    weights_config = import_weights_config(spec)

    converted = config.get(CONVERTED) or {}
    twice = sorted(
        converted_fuels(n, converted) & set(weights_config.get(BOUGHT_OUTSIDE) or {})
    )
    if twice:
        raise ValueError(
            f"{twice} is bought outside by {feature} and converted into a production "
            "of the country, which counts it on both sides of the row. A fuel is "
            "either an import or the conversion's to deliver."
        )

    countries = sorted(set(n.buses["country"]) - {""})
    groupers: dict[str, pd.Series] = {}
    written = {}
    for period in horizons_of(n):
        year = int(period) if period is not None else planning_horizons
        if not year:
            raise ValueError(
                "A network of one unnamed horizon does not say which year its "
                "self-sufficiency level is the one of."
            )
        level = levels.get(int(year))
        if level is None:
            continue

        window = snapshots_of(n, period)
        # I <= (1 - gamma) / gamma * L, the share of what it uses a country may buy
        # from abroad against the share it produces itself
        share = (1 - level) / level

        for country in countries:
            entering = [
                flow_sum(n, component, attr, w, window)
                for (_, component, attr), w in import_weights(
                    n, weights_config, country, groupers
                ).items()
            ]
            produced = [
                flow_sum(n, component, attr, w, window)
                for (component, attr), w in production_weights(
                    n, weights_config, country, groupers, converted
                ).items()
            ]
            produced.append(ambient_heat(n, country, window, groupers))
            produced.append(
                converted_production(n, converted, country, window, groupers)
            )

            entering = [expr for expr in entering if expr is not None]
            produced = [expr for expr in produced if expr is not None]
            if not entering:
                logger.info(
                    f"Nothing enters {country} in {year}, so it keeps no "
                    "self-sufficiency row."
                )
                continue
            if not produced:
                raise ValueError(
                    f"{country} produces nothing of its own in {year}, so there is no "
                    "share of its production to bound what enters it by."
                )

            lhs = reduce(operator.add, entering) - share * reduce(
                operator.add, produced
            )
            name = self_sufficiency_limit_name(country, period)
            if name not in n.global_constraints.index:
                n.add(
                    "GlobalConstraint",
                    name=name,
                    type=SELF_SUFFICIENCY,
                    sense="<=",
                    constant=0.0,
                    investment_period=period,
                )
            n.model.add_constraints(lhs <= 0, name=f"GlobalConstraint-{name}")
            written.setdefault(int(year), []).append(country)

    for year, held in written.items():
        logger.info(
            f"Holding {len(held)} countries to a self-sufficiency of {levels[year]} "
            f"in {year}."
        )
