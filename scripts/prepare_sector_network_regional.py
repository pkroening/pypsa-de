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

# Headroom of the trade links: far above any national commodity flow, small enough to
# keep the constraint matrix well scaled
TRADE_P_NOM: float = 1e6
# Whisper of a cost keeps a commodity from being shuffled over the hub for free
TRADE_MARGINAL_COST: float = 0.01


def bus_attrs(n: pypsa.Network, bus: str) -> dict:
    """The carrier, unit and coordinates a national copy of a bus inherits."""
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
    Copy EU-wide components to a country, their ports pointed at its own buses by
    `bus_map` and `overrides` set on the copies.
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
    Split what the countries produce off the pool they draw on: a country buys the
    supply of a commodity for itself, so what it delivers into the pool has to be told
    apart from what it takes out again, or it could sell on what it just bought and hand
    the emissions of refining it to whichever neighbour has the cheapest budget left.
    The producers are moved onto a layer of their own, joined to the pool by one link of
    `p_nom` headroom. Returns the layer and that link.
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
    The EU-wide buses a commodity pool hangs off: the ones something is attached to and
    nothing EU-wide feeds into.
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
    """The EU-wide buses carrying a commodity, the ones accounting for co2 left out."""
    return n.buses.index[
        (n.buses["location"] == "EU") & ~n.buses.index.str.contains("co2|atmosphere")
    ]


def pool_chain(
    n: pypsa.Network, eu_bus: str, eu_buses: pd.Index
) -> tuple[list[str], pd.Index]:
    """
    The buses of a pool and the links between them: the chain feeding `eu_bus`, the
    primary energy of the commodity and whatever converts it, walked up until nothing
    EU-wide delivers into it any more.
    """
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

    return pool_buses, pool_links


def split_fixed_stocks(
    n: pypsa.Network, pool_buses: list[str], countries: list[str]
) -> dict[str, dict[str, pd.Series]]:
    """
    A stock filled from outside the model, an import quota for instance, is one pool
    for all of Europe: what every country's copy of it holds, split evenly, as the
    overrides of `copy_to_country` per class.
    """
    stores = n.stores.loc[n.stores["bus"].isin(pool_buses)]
    capped = ~stores["e_nom_extendable"] & (stores["e_nom"] > 0)
    if not capped.any():
        return {}

    logger.warning(
        f"Fixed stock of {stores.index[capped].to_list()} split evenly over "
        f"{len(countries)} countries."
    )

    return {
        "Store": {
            attr: stores[attr].mask(capped, stores[attr] / len(countries))
            for attr in ("e_nom", "e_initial")
        }
    }


def nationalise_pool(
    n: pypsa.Network,
    eu_bus: str,
    eu_buses: pd.Index,
    countries: list[str],
    unsplit: list[str],
) -> None:
    """
    Give every country its own copy of one pool, see `regionalise_eu_buses`: the chain
    of `eu_bus` copied per country and the consumers on it moved over, the pool kept as
    a trade hub where a country delivers into it and dropped otherwise.
    """
    bus_cols = [f"bus{port}" for port in n.components["Link"].ports]
    pool_buses, pool_links = pool_chain(n, eu_bus, eu_buses)

    # Links on any bus of the pool, excluding its own supply chain
    touching = n.links[bus_cols].isin(pool_buses).any(axis="columns")
    connected = n.links.index[touching].difference(pool_links)
    country = country_grouper(n, "Link")[connected]

    # Keep the pool as a trade hub only where a country delivers into it
    out_ports = [col for col in bus_cols if col != "bus0"]
    delivers = n.links.loc[connected, out_ports].isin(pool_buses).any(axis="columns")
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
        hub, own_use = add_producer_layer(n, eu_bus, producers, out_ports, TRADE_P_NOM)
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
    overrides = split_fixed_stocks(n, pool_buses, countries)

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


def check_stranded_costs(n: pypsa.Network) -> None:
    """
    Refuse a cost-bearing asset on a bus without a country, whose cost would fall
    outside every country of the mga split.
    """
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


def regionalise_eu_buses(n: pypsa.Network, unsplit: list[str] | None = None) -> None:
    """
    Give every country its own copy of the EU-wide commodity chains.

    PyPSA-Eur pools a commodity on one EU-wide bus every consumer draws from and buys
    the primary energy there on behalf of the whole model, so its cost belongs to no
    country. Every country gets the chain instead, the primary energy generator, the
    conversion links above it and the store, pointing at a national commodity bus; a
    country holding the pool's bus already keeps the chain it has. The EU-wide bus stays
    as a trade hub for a commodity some country produces, behind a layer of the
    countries' own production, see `add_producer_layer`, unless the carrier is in
    `unsplit`; the supply a country buys for itself stays home, and a link delivering
    into the pool from no country of its own comes from outside the model. A fixed
    stock, an import quota, is split evenly over the countries. Refused where a cost-
    bearing asset would be left on a bus without a country.
    """
    unsplit = unsplit or []
    eu_buses = eu_commodity_buses(n)
    countries = sorted(c for c in n.buses["country"].dropna().unique() if c)

    orphaned_buses = n.buses["country"].isna() | (n.buses["country"] == "")
    adopted = orphaned_buses & n.buses["location"].isin(countries)
    if adopted.any():
        logger.info(
            f"Reading the country of {n.buses.index[adopted].to_list()} off their location."
        )
        n.buses.loc[adopted, "country"] = n.buses.loc[adopted, "location"]

    for eu_bus in eu_pool_buses(n):
        nationalise_pool(n, eu_bus, eu_buses, countries, unsplit)

    # The trade links leave pypsa-eur's own link columns unset, and `reversed`
    # is used as a boolean mask in add_lossy_bidirectional_link_constraints
    sanitize_custom_columns(n)
    check_stranded_costs(n)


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
