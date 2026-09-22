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
