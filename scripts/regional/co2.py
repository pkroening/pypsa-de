# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
A CO2 budget per country, and the emissions it bounds.

The network-wide limit lets a country's savings be taken up by the rest of the
model, which a national objective could meet by shifting emissions rather than
avoiding them. One budget per country closes that at its source. Sasse and
Trutnevyte (2023), https://doi.org/10.1016/j.energy.2023.128774, assign emissions to
the producing country and read national targets under a common one the same way.
"""

import logging

import pypsa
from linopy import LinearExpression
from pypsa.optimization.expressions import StatisticExpressionsAccessor

from scripts.regional.components import country_grouper
from scripts.regional.split import group_expression_by_country

logger = logging.getLogger(__name__)


NATIONAL_CO2_LIMIT: str = "co2_atmosphere_national"


# The name pypsa-de gives the budget it writes for Germany, so that a country
# whose budget comes from either side is read the same way downstream
CO2_LIMIT_PREFIX: str = "co2_limit"
# A budget row is handed to the solver in kt: a right-hand side in the billions is
# outside what the solver's tolerances are made for, a factor beyond a thousand pushes
# the row's coefficients below 1e-5 instead; the multiplier is scaled back after the solve
CO2_SCALE: float = 1e3


def national_co2_limit_name(country: str) -> str:
    """The name of the CO2 budget of one country, e.g. "co2_limit-DE"."""
    return f"{CO2_LIMIT_PREFIX}-{country}"


class _ExpressionsByName(StatisticExpressionsAccessor):
    """
    `n.optimize.expressions` whose `bus_carrier` filter selects by name.

    pypsa selects by position on the first dimension, which is `period` rather than
    `name` once the snapshots of a perfect foresight network are aggregated.
    """

    def _filter_bus_carrier(
        self,
        n: pypsa.Network,
        c: str,
        port: str,
        bus_carrier: str | None,
        obj: LinearExpression,
    ) -> LinearExpression:
        if bus_carrier is None:
            return obj
        buses = n.c[c].static.loc[obj.indexes["name"], f"bus{port}"]
        mask = buses.map(n.c.buses.static.carrier).eq(bus_carrier)
        return obj.sel(name=buses.index[mask])


def build_co2_expression(n: pypsa.Network) -> LinearExpression:
    """
    The net CO2 emissions of the network as a linear expression grouped by component and
    country, one term per investment period: what the links put into the atmosphere less
    what direct air and biogenic capture take out. Only the ports on a co2 bus enter the
    grouping: grouping every port pads each group to the largest one over all snapshots,
    which exhausts the memory of a full-resolution perfect foresight run.
    """
    links = n.components["Link"]
    static = links.static
    try:
        # aligns port efficiencies off the static frame and the active assets
        links.static = static[static["active"]]
        return _ExpressionsByName(n).energy_balance(
            components=["Link"],
            groupby=[country_grouper, "bus_carrier"],
            bus_carrier="co2",
        )
    finally:
        links.static = static


def add_national_co2_limits(n: pypsa.Network) -> None:
    """
    Bound the emissions of every country by its own share of the CO2 budget, in place of
    the network-wide limit of `add_co2_atmosphere_constraint`: under one budget
    abatement lands wherever it is cheapest and what a country saves frees the same for
    its neighbours, under one each it happens where the emissions are. The budgets are
    written per country by `add_co2limit`, so this is a no-op under the network-wide
    limit. Under perfect foresight a budget belongs to the period
    `prepare_perfect_foresight` appended to its name and bounds that period alone.
    """
    glcs = n.global_constraints[n.global_constraints["type"] == NATIONAL_CO2_LIMIT]
    if glcs.empty:
        return

    logger.info(f"Adding national CO2 limits for {len(glcs)} budgets")
    emissions = group_expression_by_country(build_co2_expression(n))

    stranded = emissions.pop("", None)
    if stranded is not None and (stranded.coeffs != 0).any():
        raise ValueError(
            "Emissions of assets on a bus without a country escape every national CO2 "
            "budget. Set `sector: regionalise_eu_buses: true` so that every emitting "
            "asset belongs to a country."
        )

    for name, glc in glcs.iterrows():
        country = name.removeprefix(f"{CO2_LIMIT_PREFIX}-")
        period = glc["investment_period"]
        if n.has_investment_periods:
            country = country.removesuffix(f"-{int(period)}")

        if country not in emissions:
            logger.warning(f"No emitting asset in {country}, its CO2 budget is unused.")
            continue

        lhs = emissions[country]
        if n.has_investment_periods:
            lhs = lhs.sel(period=int(period))

        n.model.add_constraints(
            lhs / CO2_SCALE <= glc["constant"] / CO2_SCALE,
            name=f"GlobalConstraint-{name}",
        )


def unscale_national_co2_duals(n: pypsa.Network) -> None:
    """Bring the multipliers of the scaled budget rows back to currency per tonne."""
    rows = n.global_constraints.index.str.startswith(f"{CO2_LIMIT_PREFIX}-")
    n.global_constraints.loc[rows, "mu"] /= CO2_SCALE
