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
    The buses of the country and those of the foreign ones, the EU-wide buses assigned
    to "home", to "foreign" or, under None, to neither.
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
    The name of the national copy of an EU-wide bus or asset, every `EU ` in it
    replaced, so that a link named after two buses comes out naming both copies: `EU
    renewable oil -> EU oil` becomes `DE renewable oil -> DE oil`.
    """
    return re.sub(r"\bEU ", f"{country} ", name)


def national_buses(n: pypsa.Network, bus: str, nodes: pd.Index) -> pd.Series:
    """
    The national copy of an EU-wide commodity bus every node draws from, per node; the
    bus itself where its carrier was not nationalised, and refused where some copies
    exist and others do not, pypsa-eur silently recreating a bare bus for a node falling
    back.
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
    The buses making up the national electricity pools: transmission and distribution
    are taken as one pool per country, the link between them never crossing a border, so
    that rooftop generation is not left out.
    """
    return n.buses.index[n.buses["carrier"].isin(ELECTRICITY_CARRIERS)]
