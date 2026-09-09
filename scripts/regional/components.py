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
    Group components by an attribute of `n.buses` at their first port carrying one, a
    port in the country the study is about taken first: the study country is
    `focus_country` of the config in `n.meta`, without which a connector goes with
    `bus0`. The reversed copy of a lossy bidirectional link is grouped with its forward
    link, one asset sharing one capacity. A class the network holds none of comes back
    empty rather than read for names, a perfect foresight run carrying no `Line`.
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
    Group components by country, see `_grouper`: a drop-in replacement for
    `pypsa.statistics.groupers.country`, usable as `groupby` of `n.statistics` and
    `n.optimize.expressions`, where the pypsa grouper reads a single port and leaves
    everything anchored on an EU-wide commodity bus outside every country. `port` and
    `nice_names` are the signature pypsa calls with.
    """
    return _grouper(n, c, "country")


def location_grouper(
    n: pypsa.Network,
    c: str,
    port: str = "",
    nice_names: bool = False,
) -> pd.Series:
    """
    Group components by the location of their first port carrying one, see `_grouper`,
    one level finer than `country_grouper`; the nationalised pools, see
    `national_buses`, are located at their country, so what hangs off them belongs to no
    region.
    """
    return _grouper(n, c, "location")


def in_country(
    n: pypsa.Network,
    component: str,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
) -> pd.Series:
    """
    Whether a component sits in the country, grouped the way the costs are, see
    `country_grouper`; all True without a country. The grouping is the expensive part of
    measuring a feature and the same for every country, so `groupers` keeps it per
    class, extended in place.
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
    Sign the connectors crossing the border of the country, per Line and Link: +1 into
    and -1 out of it, relative to `bus0`, so that the sign times the flow variable is
    positive for an import. A connector switched off, or crossing no border, is left at
    zero, the model holding no flow variable of it; co2 and atmosphere buses count as
    inside under `ignore_co2`, so that emissions are no traded commodity.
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
