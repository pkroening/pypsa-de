# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Which country and which region a component belongs to.

A component is attributed like its costs are: it belongs to the country of the bus
it hangs off. One hanging off buses in two countries is a connector between them; it
belongs to the country the study is about where it touches it, so that the cost row
and the fix of the foreign countries take both ends of the border alike, and to the
country of its first port elsewhere.
"""

import pandas as pd
import pypsa

from scripts.regional.buses import get_buses_of_country


def _grouper(n: pypsa.Network, c: str, attr: str) -> pd.Series:
    """
    Group components by an attribute of their first port that carries one, a port in
    the country the study is about taken first.

    Reading the ports in order lets a component anchored on a bus without the attribute
    fall through to the next one, which is what a single port would leave ungrouped.
    The study country is `focus_country` of the config the network carries in `n.meta`;
    without one, a connector goes with `bus0`.

    The two halves of a lossy bidirectional link are one asset sharing one capacity, so
    the reversed copy is grouped with its forward link rather than with whatever its
    swapped `bus0` points at.

    A class the network holds none of is returned empty rather than read for names: a
    perfect foresight run carries no `Line`, its expandable ones converted to links that
    can be vintaged, and an empty index is of no dtype the names could be read off.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    c : str
        Name of the component class
    attr : str
        Column of `n.buses` the group is read off

    Returns
    -------
    pd.Series
        Group per component, empty where no port carries the attribute
    """
    comp = n.components[c]
    static = comp.static
    group = pd.Series("", index=static.index, dtype=object)
    if static.empty:
        return group.rename(attr)

    country = n.meta.get("focus_country")
    home = [n.buses[attr].where(n.buses["country"] == country)] if country else []
    for values in home + [n.buses[attr]]:
        for bus in sorted(f"bus{p}" for p in comp.ports):
            group = group.where(group != "", static[bus].map(values).fillna(""))

    backwards = static.index[static.index.str.contains("-reversed")]
    forwards = backwards.str.replace("-reversed", "")
    paired = forwards.isin(static.index)
    group[backwards[paired]] = group[forwards[paired]].to_numpy()

    return group.rename(attr)


def country_grouper(
    n: pypsa.Network,
    c: str,
    port: str = "",
    nice_names: bool = False,
) -> pd.Series:
    """
    Group components by the country of their first port that has one, see `_grouper`.

    Drop-in replacement for `pypsa.statistics.groupers.country`, usable as the
    `groupby` argument of both `n.statistics` and `n.optimize.expressions`. The pypsa
    grouper reads a single port, which leaves everything anchored on an EU-wide
    commodity bus outside every country.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    c : str
        Name of the component class
    port : str
        Unused. Kept for the signature the pypsa statistics accessors call with
    nice_names : bool
        Unused. Kept for the signature the pypsa statistics accessors call with

    Returns
    -------
    pd.Series
        Country per component
    """
    return _grouper(n, c, "country")


def location_grouper(
    n: pypsa.Network,
    c: str,
    port: str = "",
    nice_names: bool = False,
) -> pd.Series:
    """
    Group components by the location of their first port that has one.

    The regional counterpart of `country_grouper`, one level finer: the node an asset
    sits at rather than the country it belongs to, see `_grouper`. The nationalised
    commodity pools, see `national_buses`, are located at their country rather than at
    a node, so whatever hangs off them is grouped under the country and is not part of
    any region.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    c : str
        Name of the component class
    port : str
        Unused. Kept for the signature the pypsa statistics accessors call with
    nice_names : bool
        Unused. Kept for the signature the pypsa statistics accessors call with

    Returns
    -------
    pd.Series
        Location per component
    """
    return _grouper(n, c, "location")


def in_country(
    n: pypsa.Network,
    component: str,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
) -> pd.Series:
    """
    Mask of the components that sit in the country.

    Grouped the same way the costs are, see `country_grouper`. That grouping is the
    expensive part of measuring a feature and is the same for every country, so a caller
    walking over more than one hands in a dictionary to keep it in.

    Parameters
    ----------
    n : pypsa.Network
        Network to be measured
    component : str
        Name of the component class
    country : str | None
        Country the study is about, or None for a study without one
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    Returns
    -------
    pd.Series
        Whether the component belongs to the country, all True if there is none
    """
    if not country:
        return pd.Series(True, index=n.components[component].static.index)

    if groupers is None:
        groupers = {}

    return groupers.setdefault(component, country_grouper(n, component)) == country


def get_cross_border_components(
    country: str,
    n: pypsa.Network,
    ignore_co2: bool = True,
) -> dict[str, pd.Series]:
    """
    Sign the connectors crossing the border: +1 into, -1 out of the country.

    The sign is relative to `bus0`, so that multiplying it with the flow variable
    yields a positive value for an import and a negative one for an export.

    A connector that is switched off is left at zero, like one that crosses no border:
    it carries nothing, and the model holds no flow variable of its own for it, see
    `define_operational_variables`.

    Parameters
    ----------
    country : str
        Country the study is about
    n : pypsa.Network
        Network to be optimized
    ignore_co2 : bool
        Treat co2 and atmosphere buses as being inside the country, so that
        emissions are not counted as a traded commodity

    Returns
    -------
    dict[str, pd.Series]
        Sign per component, for "Line" and "Link"
    """
    if not n.transformers.empty:
        raise NotImplementedError("Cross-border transformers are not accounted for.")

    buses_home, buses_foreign = get_buses_of_country(
        n=n, country=country, eu_assignment="foreign"
    )
    if ignore_co2:
        buses_home = buses_home.union(
            n.buses.index[n.buses.index.str.contains("co2|atmosphere")]
        )

    cross_border = {}
    for c in ("Line", "Link"):
        comp = n.components[c]
        static = comp.static
        bus_cols = [f"bus{port}" for port in comp.ports]
        inside = static[bus_cols].isin(buses_home)
        outside = static[bus_cols].isin(buses_foreign)

        # Unused ports fall in neither set, co2 buses in both; skip both cases
        crossing = inside ^ outside
        into = (inside.gt(inside["bus0"], axis=0) & crossing).any(axis="columns")
        out_of = (inside.lt(inside["bus0"], axis=0) & crossing).any(axis="columns")

        cross_border[c] = (
            pd.Series(0, index=static.index)
            .mask(into, 1)
            .mask(out_of, -1)
            .where(static.index.isin(comp.active_assets), 0)
        )

    return cross_border
