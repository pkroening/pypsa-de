# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The buses a country holds, and the ones standing in for a pool of the whole model.

An EU-wide bus belongs to no country and carries what every country draws from it.
`regionalise_eu_buses` gives every country one of its own instead, named here, so
that what a country buys and what it costs can be told apart from its neighbours'.
"""

import re

import pandas as pd
import pypsa

# Transmission and distribution make up one electricity pool per region: the link
# between them never crosses a border and rooftop generation is not left out. DC is
# a carrier of the links between AC buses, not of a bus, so it needs no entry here
ELECTRICITY_CARRIERS: list[str] = ["AC", "low voltage"]


def get_buses_of_country(
    n: pypsa.Network,
    country: str,
    eu_assignment: str | None = None,
) -> tuple[pd.Index, pd.Index]:
    """
    Get the buses of the country and those of the foreign ones.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    country : str
        Country the study is about
    eu_assignment : str | None
        Whether to assign the EU-wide buses to "home", to "foreign" or, if None,
        to neither

    Returns
    -------
    tuple[pd.Index, pd.Index]
        Buses of the country, buses of the foreign countries
    """
    eu = n.buses["location"] == "EU"
    home = (n.buses["country"] == country) & ~eu
    foreign = ~home & ~eu

    if eu_assignment == "home":
        home |= eu
    elif eu_assignment == "foreign":
        foreign |= eu

    return n.buses.index[home], n.buses.index[foreign]


def national_name(name: str, country: str) -> str:
    """
    Name of the national copy of an EU-wide bus or asset.

    Every EU-wide name a name is built from is replaced, so that a link named after the
    two buses it connects comes out naming both copies rather than only the first one.

    Parameters
    ----------
    name : str
        Name of the EU-wide component, e.g. "EU renewable oil -> EU oil"
    country : str
        Country the copy belongs to

    Returns
    -------
    str
        Name of the copy, e.g. "DE renewable oil -> DE oil"
    """
    return re.sub(r"\bEU ", f"{country} ", name)


def national_buses(n: pypsa.Network, bus: str, nodes: pd.Index) -> pd.Series:
    """
    Resolve an EU-wide commodity bus to the national copy each node draws from.

    Nodes keep the EU-wide bus where its carrier was not nationalised at all. Once
    it was, every node has to resolve: a node falling back would draw on a pool that
    is either gone or belongs to no country, and pypsa-eur silently recreates a bare
    bus for the first case.

    Parameters
    ----------
    n : pypsa.Network
        Network the buses belong to
    bus : str
        Name of the EU-wide commodity bus, e.g. "EU coal"
    nodes : pd.Index
        Nodes of the assets drawing from the bus

    Returns
    -------
    pd.Series
        Bus to draw from, per node
    """
    national = (
        nodes.to_series()
        .map(n.buses["country"])
        .map(lambda country: national_name(bus, country))
    )
    resolved = national.isin(n.buses.index)

    if resolved.any() and not resolved.all():
        raise ValueError(
            f"{bus} is nationalised, but there is no copy of it for "
            f"{sorted(national[~resolved].unique())}"
        )

    return national.where(resolved, bus)


def electricity_carriers(n: pypsa.Network) -> list[str]:
    """
    The carriers of `ELECTRICITY_CARRIERS` the network holds a bus of, what a
    statistic is asked for by `bus_carrier`: pypsa refuses a carrier no bus carries,
    and a network without a distribution grid carries no low voltage.
    """
    return [c for c in ELECTRICITY_CARRIERS if c in n.buses["carrier"].values]


def electricity_buses(n: pypsa.Network) -> pd.Index:
    """
    Get the buses making up the national electricity pools.

    Transmission and distribution are taken as one pool per country: the link between
    them never crosses a border, so which of the two an asset hangs on does not matter
    for the trade between countries, and rooftop generation is not left out.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    pd.Index
        Names of the electricity buses
    """
    return n.buses.index[n.buses["carrier"].isin(ELECTRICITY_CARRIERS)]
