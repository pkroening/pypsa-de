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
    The bus every electricity bus is supplied from one grid layer up.

    A load hangs off a low voltage bus wherever the distribution grid is modelled, and
    the price there carries the annuity of that grid on top of the one of the
    transmission bus feeding it. Mapping the one onto the other prices the same energy
    at both layers. A bus feeding itself is what a network without the grid leaves, and
    the two prices then coincide.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    pd.Series
        Bus the energy of an electricity bus is drawn from, per electricity bus
    """
    buses = electricity_buses(n)
    upstream = pd.Series(buses, index=buses)

    grid = n.links[n.links["carrier"] == "electricity distribution grid"]
    feeds = pd.Series(grid["bus0"].to_numpy(), index=grid["bus1"].to_numpy())
    upstream.update(feeds[~feeds.index.duplicated()])

    return upstream


def net_electricity_imports(n: pypsa.Network, country: str) -> pd.Series:
    """
    What a country draws over its borders in electricity, per snapshot.

    Signed by `get_cross_border_components`, positive into the country, and restricted
    to the connectors electricity itself crosses on: every line, and the links running
    between two electricity buses. What a neighbour delivers in another carrier is
    priced on that carrier and does not set the price of a kilowatt hour.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    country : str
        Country to measure

    Returns
    -------
    pd.Series
        Net import in MW, per snapshot, negative while the country exports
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
    Measure what a MWh of electricity costs the consumers of a country.

    The nodal prices of an mga run are multipliers of its own objective and are divided
    by the multiplier of the near optimal cost row to become prices again, see
    `near_optimal_mu`: what comes out is the price of the market whose cost optimum the
    alternative is. A run whose row does not bind is left without prices.

    Averaged over what the loads on the electricity buses of a country pay, so that an
    hour weighs as much as is consumed in it.

    Only the country the study is about is priced this way. A national objective leaves
    the costs of a neighbour in the run only through the row bounding them, see
    `set_mga_constraints`, so its prices come out scaled by the ratio of the two
    multipliers rather than in currency, and are far below what a market would pay
    wherever that row is slack. `evaluate_constraints` reports the ratio.

    A total is the price over all of them and is therefore one only where they share a
    scale, see `near_optimal_country`: over the whole network of a cost optimal run, and
    of a run held near the cost optimum by a row over that whole network. Averaging the
    countries of a national run would divide what they pay in currency by what its
    neighbours pay on a scale of their own, so that run reports no total.

    The price is reported at both grid layers. A load hangs off the distribution grid
    wherever it is modelled, so what it pays carries the annuity of that grid; the same
    energy priced at the bus feeding it, see `transmission_bus`, is what a wholesale
    market would charge for it. The difference between the two is that annuity.

    How much of the demand was consumed while the country was importing is reported
    along with them, see `net_electricity_imports`. It bounds what the scale of a
    neighbour can be doing to a price: in those hours the unit setting it sits abroad
    and is priced by the row of its own country rather than by the one this run is read
    against, so the two scales differ by whatever the two multipliers do.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Price per country, per feature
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
