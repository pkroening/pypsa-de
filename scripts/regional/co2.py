# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
A CO2 budget per country, and the emissions it bounds.

The network-wide limit lets a country's savings be taken up by the rest of the
model, which a national objective could meet by shifting emissions rather than
avoiding them. One budget per country closes that at its source.
"""

import logging

import pypsa
from linopy import LinearExpression

from scripts.regional.components import country_grouper
from scripts.regional.split import group_expression_by_country

logger = logging.getLogger(__name__)


NATIONAL_CO2_LIMIT: str = "co2_atmosphere_national"


CO2_LIMIT_PREFIX: str = "CO2Limit"


def national_co2_limit_name(country: str) -> str:
    """
    Name of the CO2 budget of one country.

    Parameters
    ----------
    country : str
        Country the budget belongs to

    Returns
    -------
    str
        Name of its GlobalConstraint, e.g. "CO2Limit_DE"
    """
    return f"{CO2_LIMIT_PREFIX}_{country}"


def build_co2_expression(n: pypsa.Network) -> LinearExpression:
    """
    Build the net CO2 emissions of the network as a linear expression.

    The counterpart of `n.statistics.energy_balance` on the atmosphere bus, grouped by
    country in the same way, see `country_grouper`: what the emitting links put into the
    atmosphere, less what direct air capture and biogenic capture take back out again.
    Only links reach the bus, the store on it merely accounts for the total.

    The carrier of the bus is grouped by rather than filtered on, which the accessor
    reads off the leading dimension of the expression and so cannot combine with the
    grouping by investment period it does of its own accord.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized

    Returns
    -------
    LinearExpression
        Emissions grouped by component and country, one term per investment period
        where the network spans several
    """
    balance = n.optimize.expressions.energy_balance(
        components=["Link"], groupby=[country_grouper, "bus_carrier"]
    )
    groups = balance.indexes["group"]

    return balance.sel(group=groups[groups.get_level_values("bus_carrier") == "co2"])


def add_national_co2_limits(n: pypsa.Network) -> None:
    """
    Bound the emissions of every country by its own share of the CO2 budget.

    Replaces the network-wide limit `add_co2_atmosphere_constraint` puts on the level of
    the atmosphere store. Under a single budget abatement lands wherever it is cheapest
    and whatever one country saves frees the same amount for its neighbours; under one
    budget each it has to happen where the emissions are. The budgets are written per
    country by `add_co2limit`, so this is a no-op on a network carrying the
    network-wide limit instead.

    The atmosphere store starts empty and only links reach its bus, so the emissions
    measured here add up to exactly the store level the network-wide limit bounds.

    Under perfect foresight a budget belongs to the period it was read for, the one
    `prepare_perfect_foresight` wrote into its constraint and appended to its name, and
    bounds the emissions of that period alone. It is then the national counterpart of
    `add_carbon_constraint`, which bounds what the whole model adds to the atmosphere
    over the same period.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized, modified in place
    """
    glcs = n.global_constraints[n.global_constraints["type"] == NATIONAL_CO2_LIMIT]
    if glcs.empty:
        return

    emissions = group_expression_by_country(build_co2_expression(n))

    stranded = emissions.pop("", None)
    if stranded is not None and (stranded.coeffs != 0).any():
        raise ValueError(
            "Emissions of assets on a bus without a country escape every national CO2 "
            "budget. Set `sector: regionalise_eu_buses: true` so that every emitting "
            "asset belongs to a country."
        )

    for name, glc in glcs.iterrows():
        country = name.removeprefix(f"{CO2_LIMIT_PREFIX}_")
        period = glc["investment_period"]
        if n.has_investment_periods:
            country = country.removesuffix(f"-{int(period)}")

        if country not in emissions:
            logger.warning(f"No emitting asset in {country}, its CO2 budget is unused.")
            continue

        lhs = emissions[country]
        if n.has_investment_periods:
            lhs = lhs.sel(period=int(period))

        n.model.add_constraints(lhs <= glc["constant"], name=f"GlobalConstraint-{name}")
