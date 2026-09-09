# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What electricity costs in the country, read off the multipliers of a solved network.

A price is a multiplier of the mga problem and is stated in currency again by
dividing it by the rate the run trades its objective for currency at, see
`scripts.mga.nearoptimal.near_optimal_mu`. Brown and Reichenberg (2021),
https://doi.org/10.1016/j.eneco.2021.105354, for the nodal price as the multiplier of
the balance and the cost recovery it implies.
"""

import logging

import pandas as pd
import pypsa

from scripts.mga.labels import TOTAL
from scripts.mga.nearoptimal import near_optimal_country, near_optimal_mu
from scripts.regional.buses import (
    ELECTRICITY_CARRIERS,
    electricity_buses,
    electricity_carriers,
)
from scripts.regional.components import country_grouper, get_cross_border_components

logger = logging.getLogger(__name__)

UNITS: dict[str, str] = {
    "electricity_price": "EUR/MWh",
    "electricity_price_transmission": "EUR/MWh",
    "electricity_import_share": "-",
}
"""The unit every feature of the family is measured in, see `price_features`."""


def transmission_bus(n: pypsa.Network) -> pd.Series:
    """
    The bus every electricity bus is supplied from one grid layer up, per electricity
    bus: the transmission bus feeding a distribution bus, so that the same energy is
    priced at both layers, and the bus itself where no grid feeds it.
    """
    buses = electricity_buses(n)
    upstream = pd.Series(buses, index=buses)

    grid = n.links[n.links["carrier"] == "electricity distribution grid"]
    feeds = pd.Series(grid["bus0"].to_numpy(), index=grid["bus1"].to_numpy())
    upstream.update(feeds[~feeds.index.duplicated()])

    return upstream


def net_electricity_imports(n: pypsa.Network, country: str) -> pd.Series:
    """
    What a country draws over its borders in electricity per snapshot, positive into the
    country, over the lines and the links between two electricity buses alone: what a
    neighbour delivers in another carrier does not set the price of a kilowatt hour.
    """
    net = pd.Series(0.0, index=n.snapshots)
    for component, sign in get_cross_border_components(country, n).items():
        if sign.empty:
            continue
        static = n.components[component].static.loc[sign.index]
        carriers = n.buses["carrier"]
        crossing = sign.index[
            carriers.reindex(static["bus0"]).isin(ELECTRICITY_CARRIERS).to_numpy()
            & carriers.reindex(static["bus1"]).isin(ELECTRICITY_CARRIERS).to_numpy()
        ]
        if crossing.empty:
            continue
        flow = n.components[component].dynamic["p0"].reindex(columns=crossing)
        net = net.add(flow.mul(sign[crossing], axis=1).sum(axis=1), fill_value=0.0)

    return net


def price_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    What a MWh of electricity costs the consumers of a country, per feature.

    The nodal prices of an mga run are divided by `near_optimal_mu` to become prices
    again and averaged over what the loads pay, so that an hour weighs as much as is
    consumed in it. Only the country the study is about is priced this way: the prices
    of a neighbour come out scaled by the ratio of the multipliers of the two rows, see
    `set_mga_constraints`, and a national run reports no total, see
    `near_optimal_country`. The price is reported at both grid layers, see
    `transmission_bus`, the difference being the annuity of the distribution grid, and
    beside them the share of the demand consumed while the country was importing, see
    `net_electricity_imports`, which bounds what the scale of a neighbour can do to the
    price.
    """
    consumers = {
        "components": ["Load"],
        "bus_carrier": electricity_carriers(n),
        "groupby": country_grouper,
        "aggregate_across_components": True,
    }

    # A load is paid for rather than paid, which is what the sign of its revenue says
    paid = -n.statistics.revenue(**consumers)
    demand = n.statistics.withdrawal(**consumers)

    mu = near_optimal_mu(n)
    priced = near_optimal_country(n)
    price = paid.div(demand) / mu
    price[TOTAL] = float("nan") if priced else paid.sum() / demand.sum() / mu

    # The same energy, at the bus the grid it hangs off is fed from
    upstream = transmission_bus(n)
    loads = n.loads[n.loads["bus"].isin(upstream.index)]
    energy = n.loads_t.p[loads.index].mul(n.snapshot_weightings.objective, axis=0)
    prices = n.buses_t.marginal_price
    grid = (
        prices.reindex(columns=loads["bus"]).to_numpy()
        - prices.reindex(columns=upstream[loads["bus"]]).to_numpy()
    )
    by_country = country_grouper(n, "Load").reindex(loads.index)
    adder = (
        pd.Series((energy.to_numpy() * grid).sum(axis=0), index=loads.index)
        .groupby(by_country)
        .sum()
    )
    transmission = price - adder.div(demand) / mu
    transmission[TOTAL] = (
        float("nan") if priced else price[TOTAL] - adder.sum() / demand.sum() / mu
    )

    consumed = energy.T.groupby(by_country).sum().T
    importing = pd.Series(
        {
            country: float(
                consumed.loc[net_electricity_imports(n, country) > 0, country].sum()
                / consumed[country].sum()
            )
            for country in consumed.columns
        }
    )
    # Every import of a country is the export of another, so the network has none
    importing[TOTAL] = float("nan")

    return {
        "electricity_price": price,
        "electricity_price_transmission": transmission,
        "electricity_import_share": importing,
    }
