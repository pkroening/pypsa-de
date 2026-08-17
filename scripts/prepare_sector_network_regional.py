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
from scripts._regional import country_grouper, national_name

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
    static = n.components[component].static.reindex(names)
    if static.empty:
        return

    copies = static.copy()
    for col in [c for c in copies.columns if c.startswith("bus")]:
        copies[col] = copies[col].map(bus_map).fillna(copies[col])
    for col, value in (overrides or {}).items():
        copies[col] = value

    copies.index = pd.Index([national_name(name, country) for name in copies.index])

    n.add(component, copies.index, **copies)


def eu_pool_buses(n: pypsa.Network) -> list[str]:
    """
    Find the EU-wide buses that a commodity pool hangs off.

    Everything the model pools Europe-wide rather than resolving per node sits at the
    "EU" location. Three of those are no pool: co2 is accounted for globally, the bus
    standing in for the location itself carries nothing, and a bus feeding another
    EU-wide bus is part of the pool below it, like the primary energy of a commodity.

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
        for col in [col for col in c.static.columns if col.startswith("bus")]:
            attached |= set(c.static[col].dropna().unique())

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


def regionalise_eu_buses(n: pypsa.Network) -> None:
    """
    Give every country its own copy of the EU-wide commodity chains.

    PyPSA-Eur pools commodities like oil or coal on a single EU-wide bus that every
    consumer draws from directly, and buys the primary energy there on behalf of the
    whole model. Its cost then belongs to no country, which leaves it outside every
    country of the mga cost split.

    Each country therefore gets its own supply chain: the primary energy generator,
    the conversion links above it and the commodity store, all pointing at a national
    commodity bus. Supply is unlimited at a fixed price and carries no capital cost,
    so replicating it changes no cost; it only moves each euro to the country that
    spends it, where `country_grouper` can find it.

    The EU-wide bus is kept as a pure trade hub, reached over one free bidirectional
    interface link per country, for the commodities that some country produces:
    synthetic oil, methanol and ammonia have to be able to cross a border. For the
    rest, coal, lignite and uranium, the only source is the supply every country now
    has, so the pool is dropped rather than left as a way to obscure an import.

    Runs on the network as prepared, before existing capacities are added. Every
    country therefore gets a chain, whether or not it consumes the commodity yet:
    the plants that draw on lignite or uranium only arrive with those capacities.

    Supply reaching the pool from outside the model, the import options among it, is
    part of that chain: each country buys its own, so the cost of an import belongs
    to the country making it rather than to the pool it used to arrive on.

    Cost left on an asset without a country afterwards is an error: the mga cost split
    has no row to catch it, see `set_mga_constraint`. Checked here rather than there
    because `noisy_costs` perturbs every marginal cost before the split is built, which
    leaves a bare accounting asset indistinguishable from a cost-bearing one.

    Parameters
    ----------
    n : pypsa.Network
        Network to be regionalised, modified in place
    """
    eu_buses = eu_commodity_buses(n)
    bus_cols = [col for col in n.links.columns if col.startswith("bus")]
    countries = sorted(c for c in n.buses["country"].unique() if c)

    # Headroom of the interface links, far above any national commodity flow but
    # small enough to keep the constraint matrix well scaled
    INTERFACE_P_NOM = 1e7

    for eu_bus in eu_pool_buses(n):
        # Get pool buses
        max_depth = 3
        pool_buses = [eu_bus]
        frontier = [eu_bus]
        for _ in range(max_depth):
            feeding = n.links[
                n.links["bus1"].isin(frontier) & n.links["bus0"].isin(eu_buses)
            ]
            upstream = [b for b in feeding["bus0"].unique() if b not in pool_buses]
            if not upstream:
                break
            pool_buses += upstream
            frontier = upstream

        pool_links = n.links.index[
            n.links["bus0"].isin(pool_buses) & n.links["bus1"].isin(pool_buses)
        ]

        # Links on the pool, excluding its own supply chain
        on_pool = n.links[bus_cols].isin([eu_bus]).any(axis="columns")
        connected = n.links.index[on_pool].difference(pool_links)
        country = country_grouper(n, "Link")[connected]

        # Keep the pool as a trade hub only where a country delivers into it
        out_ports = [col for col in bus_cols if col != "bus0"]
        delivers = n.links.loc[connected, out_ports].isin([eu_bus]).any(axis="columns")
        traded = bool((delivers & (country != "")).any())

        interface = f"{n.buses.at[eu_bus, 'carrier']} interface"
        if traded and interface not in n.carriers.index:
            n.add("Carrier", interface, nice_name=interface)

        country = country[country != ""]
        orphaned = connected.difference(country.index)

        # A link delivering into the pool from no country of its own comes from outside
        # the model, like an import: that is supply, so every country gets its own
        supply = orphaned[delivers.reindex(orphaned).to_numpy()]
        pool_links = pool_links.union(supply)

        stranded = orphaned.difference(supply)
        if not traded and not stranded.empty:
            raise ValueError(
                f"Links on {eu_bus} without a country of their own would be left on "
                f"the dropped pool: {stranded.to_list()}"
            )

        groups = dict(list(country.groupby(country)))

        # A stock that is filled from outside the model, an import quota for instance,
        # is one pool for all of Europe: split it rather than handing it out whole
        overrides = {}
        stores = n.stores.index[n.stores["bus"].isin(pool_buses)]
        capped = ~n.stores.loc[stores, "e_nom_extendable"] & (
            n.stores.loc[stores, "e_nom"] > 0
        )
        if capped.any():
            overrides["Store"] = {
                attr: n.stores.loc[stores, attr].where(
                    ~capped, n.stores.loc[stores, attr] / len(countries)
                )
                for attr in ("e_nom", "e_initial")
            }
            logger.warning(
                f"Fixed stock of {stores[capped].to_list()} split evenly over "
                f"{len(countries)} countries."
            )

        for name in countries:
            group = groups.get(name, pd.Series(dtype=object))
            national_bus = national_name(eu_bus, name)
            n.add(
                "Bus",
                national_bus,
                country=name,
                location=name,
                **bus_attrs(n, eu_bus),
            )

            if traded:
                n.add(
                    "Link",
                    f"{national_bus} interface",
                    bus0=eu_bus,
                    bus1=national_bus,
                    carrier=interface,
                    p_nom=INTERFACE_P_NOM,
                    p_min_pu=-1,
                    lifetime=np.inf,
                )

            # Move the national side of every connected link onto the national bus
            ports = n.links.loc[group.index, bus_cols]
            n.links.loc[group.index, bus_cols] = ports.mask(
                ports == eu_bus, national_bus
            )

            # Give the country the supply chain that used to serve the whole model
            bus_map = {b: national_name(b, name) for b in pool_buses}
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
                on_pool = static.index[static["bus"].isin(pool_buses)]
                copy_to_country(n, c, on_pool, name, bus_map, overrides.get(c))
            copy_to_country(n, "Link", pool_links, name, bus_map)

        # Drop the pooled supply now that every country has its own
        n.remove("Link", pool_links)
        for c in ("Generator", "Store"):
            static = n.components[c].static
            n.remove(c, static.index[static["bus"].isin(pool_buses)])
        n.remove("Bus", pool_buses[1:] if traded else pool_buses)

        logger.info(
            f"{eu_bus}: nationalised over {len(countries)} countries, "
            f"{'kept as trade hub' if traded else 'pool dropped'}."
        )

    # The interface links leave pypsa-eur's own link columns unset, and `reversed`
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
        regionalise_eu_buses(n)

    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))
    n.export_to_netcdf(snakemake.output.network)
