# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Replaces the EU-wide commodity pools by one supply chain per country.
"""

import logging

import numpy as np
import pandas as pd
import pypsa

from scripts._helpers import (
    configure_logging,
    sanitize_custom_columns,
    set_scenario_config,
    update_config_from_wildcards,
)
from scripts.regional.buses import national_name
from scripts.regional.components import country_grouper

logger = logging.getLogger(__name__)


def bus_attrs(n: pypsa.Network, bus: str) -> dict:
    """
    Read the attributes a national copy of a bus inherits.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    bus : str
        Name of the bus to copy from

    Returns
    -------
    dict
        Carrier, unit and coordinates of the bus
    """
    source = n.buses.loc[bus]

    return {attr: source[attr] for attr in ("carrier", "unit", "x", "y")}


def copy_to_country(
    n: pypsa.Network,
    component: str,
    names: pd.Index,
    country: str,
    bus_map: dict[str, str],
    overrides: dict | None = None,
) -> None:
    """
    Copy EU-wide components to a country, pointing them at its own buses.

    Parameters
    ----------
    n : pypsa.Network
        Network to be regionalised, modified in place
    component : str
        Name of the component class
    names : pd.Index
        Components to copy
    country : str
        Country to copy them to
    bus_map : dict[str, str]
        Where each EU-wide bus of the chain sits in that country
    overrides : dict | None
        Attributes to set on the copies
    """
    comp = n.components[component]
    static = comp.static.reindex(names)
    if static.empty:
        return

    copies = static.copy()
    for col in [f"bus{port}" for port in comp.ports]:
        copies[col] = copies[col].map(bus_map).fillna(copies[col])
    for col, value in (overrides or {}).items():
        copies[col] = value

    copies.index = pd.Index([national_name(name, country) for name in copies.index])

    n.add(component, copies.index, **copies)


def add_producer_layer(
    n: pypsa.Network,
    eu_bus: str,
    producers: pd.Index,
    out_ports: list[str],
    p_nom: float,
) -> tuple[str, str]:
    """
    Split what the countries produce off the pool they draw on.

    A country buys the supply of a commodity for itself, so what it delivers into the
    pool has to be told apart from what it takes out again. Traded off the bus it
    consumes from, a country could sell on the supply it just bought and hand the
    emissions of refining it to whichever neighbour has the cheapest budget left.

    Parameters
    ----------
    n : pypsa.Network
        Network to be regionalised, modified in place
    eu_bus : str
        Name of the bus the pool hangs off
    producers : pd.Index
        Links delivering a country's own production into the pool
    out_ports : list[str]
        Bus columns a link delivers out of
    p_nom : float
        Headroom of the link carrying the production into the pool

    Returns
    -------
    tuple[str, str]
        Name of the bus the production is delivered to, name of that link
    """
    carrier = f"renewable {n.buses.at[eu_bus, 'carrier']}"
    layer = f"EU {carrier}"
    link = f"{layer} -> {eu_bus}"

    if carrier not in n.carriers.index:
        n.add("Carrier", carrier)

    n.add(
        "Bus",
        layer,
        country="",
        location="EU",
        **bus_attrs(n, eu_bus) | {"carrier": carrier},
    )

    ports = n.links.loc[producers, out_ports]
    n.links.loc[producers, out_ports] = ports.mask(ports == eu_bus, layer)

    n.add(
        "Link",
        link,
        bus0=layer,
        bus1=eu_bus,
        carrier=carrier,
        p_nom=p_nom,
        p_min_pu=0,
        lifetime=np.inf,
    )

    return layer, link


def eu_pool_buses(n: pypsa.Network) -> list[str]:
    """
    Find the EU-wide buses that a commodity pool hangs off.

    Parameters
    ----------
    n : pypsa.Network
        Network to be regionalised

    Returns
    -------
    list[str]
        Names of the buses to nationalise
    """
    attached = set()
    for c in n.components:
        for port in c.ports:
            attached |= set(c.static[f"bus{port}"].dropna().unique())

    eu_buses = eu_commodity_buses(n)
    feeding = n.links["bus0"].isin(eu_buses) & n.links["bus1"].isin(eu_buses)

    return [
        bus
        for bus in eu_buses.difference(n.links.loc[feeding, "bus0"])
        if bus in attached
    ]


def eu_commodity_buses(n: pypsa.Network) -> pd.Index:
    """
    Find the EU-wide buses that carry a commodity.

    Parameters
    ----------
    n : pypsa.Network
        Network to be regionalised

    Returns
    -------
    pd.Index
        Names of the EU-wide buses, without the ones accounting for co2
    """
    return n.buses.index[
        (n.buses["location"] == "EU") & ~n.buses.index.str.contains("co2|atmosphere")
    ]


def regionalise_eu_buses(n: pypsa.Network, unsplit: list[str] | None = None) -> None:
    """
    Give every country its own copy of the EU-wide commodity chains.

    A country that already holds the pool's bus keeps the chain it has, along with
    whatever already wires it to the pool.


    PyPSA-Eur pools commodities on a single EU-wide bus that every consumer draws from
    directly, and buys the primary energy there on behalf of the whole model. Its cost
    then belongs to no country.
    Therefore, each country gets its own supply chain: the primary energy generator,
    the conversion links above it and the commodity store, all pointing at a national
    commodity bus.

    The EU-wide bus is kept as a trade hub for the commodities that some country
    produces, the supply it buys for itself stays home.

    Parameters
    ----------
    n : pypsa.Network
        Network to be regionalised, modified in place
    unsplit : list[str] | None
        Carriers traded off the national bus itself rather than off a layer of the
        country's own production
    """
    unsplit = unsplit or []
    eu_buses = eu_commodity_buses(n)
    bus_cols = [f"bus{port}" for port in n.components["Link"].ports]
    countries = sorted(c for c in n.buses["country"].dropna().unique() if c)

    orphaned_buses = n.buses["country"].isna() | (n.buses["country"] == "")
    adopted = orphaned_buses & n.buses["location"].isin(countries)
    if adopted.any():
        logger.info(
            f"Reading the country of {n.buses.index[adopted].to_list()} off their location."
        )
        n.buses.loc[adopted, "country"] = n.buses.loc[adopted, "location"]

    # Headroom of the trade links:
    #   - far above any national commodity flow
    #   - small enough to keep the constraint matrix well scaled
    TRADE_P_NOM = 1e6
    # Whisper of a cost keeps a commodity from being shuffled over the hub for free
    TRADE_MARGINAL_COST = 0.01

    for eu_bus in eu_pool_buses(n):
        # Walk up the chain feeding the pool, the primary energy of a commodity and
        # whatever converts it, until nothing EU-wide delivers into it any more
        pool_buses = [eu_bus]
        frontier = [eu_bus]
        while frontier:
            feeding = n.links[
                n.links["bus1"].isin(frontier) & n.links["bus0"].isin(eu_buses)
            ]
            frontier = [b for b in feeding["bus0"].unique() if b not in pool_buses]
            pool_buses += frontier

        pool_links = n.links.index[
            n.links["bus0"].isin(pool_buses) & n.links["bus1"].isin(pool_buses)
        ]

        # Links on any bus of the pool, excluding its own supply chain
        touching = n.links[bus_cols].isin(pool_buses).any(axis="columns")
        connected = n.links.index[touching].difference(pool_links)
        country = country_grouper(n, "Link")[connected]

        # Keep the pool as a trade hub only where a country delivers into it
        out_ports = [col for col in bus_cols if col != "bus0"]
        delivers = (
            n.links.loc[connected, out_ports].isin(pool_buses).any(axis="columns")
        )
        traded = bool((delivers & (country != "")).any())

        country = country[country != ""]
        orphaned = connected.difference(country.index)

        # The layer of the pool the countries deliver their own production into. What
        # crosses a border is what a country makes, so the pool is split into one where
        # it holds no such layer yet, unless the carrier is traded whole by config
        produced_into = set(n.links.loc[country.index, out_ports].to_numpy().ravel())
        hub = next((bus for bus in pool_buses[1:] if bus in produced_into), eu_bus)

        if traded and hub == eu_bus and n.buses.at[eu_bus, "carrier"] not in unsplit:
            producers = country.index[delivers.reindex(country.index).to_numpy()]
            hub, own_use = add_producer_layer(
                n, eu_bus, producers, out_ports, TRADE_P_NOM
            )
            pool_buses.append(hub)
            pool_links = pool_links.union([own_use])

        traded_carrier = n.buses.at[hub, "carrier"]

        if traded and traded_carrier not in n.carriers.index:
            n.add("Carrier", traded_carrier)

        # A link delivering into the pool from no country of its own comes from outside
        # the model, like an import.
        supply = orphaned[delivers.reindex(orphaned).to_numpy()]
        pool_links = pool_links.union(supply)

        stranded = orphaned.difference(supply)
        if not traded and not stranded.empty:
            raise ValueError(
                f"Links on {eu_bus} without a country of their own would be left on "
                f"the dropped pool: {stranded.to_list()}"
            )

        groups = country.groupby(country).groups

        # A stock that is filled from outside the model, an import quota for instance,
        # is one pool for all of Europe: split it rather than handing it out whole
        overrides = {}
        stores = n.stores.loc[n.stores["bus"].isin(pool_buses)]
        capped = ~stores["e_nom_extendable"] & (stores["e_nom"] > 0)
        if capped.any():
            overrides["Store"] = {
                attr: stores[attr].mask(capped, stores[attr] / len(countries))
                for attr in ("e_nom", "e_initial")
            }
            logger.warning(
                f"Fixed stock of {stores.index[capped].to_list()} split evenly over "
                f"{len(countries)} countries."
            )

        for name in countries:
            national_bus = national_name(eu_bus, name)

            # A country that was given a chain of its own further up the workflow keeps
            # it, along with whatever it is already wired to the pool by.
            if national_bus in n.buses.index:
                logger.info(f"{eu_bus}: {name} keeps the chain it already holds.")
                continue

            group = groups.get(name, pd.Index([]))
            n.add(
                "Bus",
                national_bus,
                country=name,
                location=name,
                **bus_attrs(n, eu_bus),
            )

            bus_map = {b: national_name(b, name) for b in pool_buses}

            # Move every port on the pool onto the country's own copy of that bus
            ports = n.links.loc[group, bus_cols]
            n.links.loc[group, bus_cols] = ports.replace(bus_map)

            # Give the country the supply chain that used to serve the whole model
            copy_to_country(
                n,
                "Bus",
                pd.Index(pool_buses[1:]),
                name,
                bus_map,
                overrides={"country": name, "location": name},
            )
            for c in ("Generator", "Store"):
                static = n.components[c].static
                copy_to_country(
                    n,
                    c,
                    static.index[static["bus"].isin(pool_buses)],
                    name,
                    bus_map,
                    overrides.get(c),
                )
            copy_to_country(n, "Link", pool_links, name, bus_map)

            # One link each way between the country and the hub, named after the buses
            # they run between so that a constraint can pick out a single crossing
            if traded:
                exported = bus_map[hub]
                n.add(
                    "Link",
                    [f"{hub} -> {national_bus}", f"{exported} -> {eu_bus}"],
                    bus0=[hub, exported],
                    bus1=[national_bus, eu_bus],
                    carrier=traded_carrier,
                    p_nom=TRADE_P_NOM,
                    p_min_pu=0,
                    marginal_cost=TRADE_MARGINAL_COST,
                    lifetime=np.inf,
                )

        # What a country exports lands on the pool's own bus and what it imports is
        # drawn from the layer above, so the two are joined where they differ
        if traded and hub != eu_bus:
            n.add(
                "Link",
                f"{eu_bus} -> {hub}",
                bus0=eu_bus,
                bus1=hub,
                carrier=traded_carrier,
                p_nom=TRADE_P_NOM,
                p_min_pu=0,
                lifetime=np.inf,
            )

        # Drop the pooled supply now that every country has its own
        n.remove("Link", pool_links)
        for c in ("Generator", "Store"):
            static = n.components[c].static
            n.remove(c, static.index[static["bus"].isin(pool_buses)])
        kept = {eu_bus, hub} if traded else set()
        n.remove("Bus", [bus for bus in pool_buses if bus not in kept])

        logger.info(
            f"{eu_bus}: nationalised over {len(countries)} countries, "
            f"{'kept as trade hub' if traded else 'pool dropped'}."
        )

    # The trade links leave pypsa-eur's own link columns unset, and `reversed`
    # is used as a boolean mask in add_lossy_bidirectional_link_constraints
    sanitize_custom_columns(n)

    # Stranded costs
    stranded = []
    for c in ("Generator", "Link", "Store", "StorageUnit"):
        static = n.components[c].static
        if static.empty:
            continue
        costly = (static["capital_cost"] != 0) | (static["marginal_cost"] != 0)
        stranded += static.index[(country_grouper(n, c) == "") & costly].to_list()

    if stranded:
        raise ValueError(
            f"Cost-bearing assets on a bus without a country, their cost falls "
            f"outside every country of the mga split: {stranded}"
        )


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "prepare_sector_network_regional",
            clusters="5",
            opts="",
            sector_opts="",
            planning_horizons=2030,
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    update_config_from_wildcards(snakemake.config, snakemake.wildcards)

    n = pypsa.Network(snakemake.input.network)

    if snakemake.params.regionalise:
        regionalise_eu_buses(n, snakemake.params.unsplit)

    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))
    n.export_to_netcdf(snakemake.output.network)
