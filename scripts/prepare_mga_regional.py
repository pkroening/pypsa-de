# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
import logging

import pypsa

from scripts._regional import (
    country_grouper,
    get_buses_of_country,
)

logger = logging.getLogger(__name__)


def prepare_mga_regional(
    n: pypsa.Network,
    snakemake,
) -> None:
    """
    Replace every foreign country by the cost-optimal network.

    Only the country the study is about is free to deviate from the cost optimum;
    in the foreign ones the cost-optimal capacities are fixed and may merely be
    redispatched.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized, modified in place
    snakemake
    """
    country = snakemake.params.mga["country"]
    buses_home, buses_foreign = get_buses_of_country(
        n=n, country=country, eu_assignment="home"
    )

    n_opt = pypsa.Network(snakemake.input.network_opt)
    if set(n.buses.index) != set(n_opt.buses.index):
        raise IndexError(
            "The buses of the cost optimized network and the network for mga differ: "
            f"{sorted(set(n.buses.index) ^ set(n_opt.buses.index))}"
        )

    # Carriers and global constraints are network-wide, so keep the ones of `n`;
    # sub networks are rebuilt from the topology anyway
    components_to_skip = set(n.standard_type_components) | {
        "Carrier",
        "GlobalConstraint",
        "SubNetwork",
    }

    # Components are attributed like their costs are, so that the part of the network
    # taken from `n_opt` matches the part of the cost bound taken from it. Assets on an
    # EU-wide bus belong to no country and are shared, so they stay with `n`. Buses have
    # no country of their own and are split directly. Assigned up front because the
    # removals below drop the buses the country of a component is read from.
    names = [c.name for c in n.components if c.name not in components_to_skip]
    partition = {}
    for name in names:
        if name == "Bus":
            partition[name] = (buses_foreign, buses_home)
            continue
        countries = country_grouper(n, name)
        countries_opt = country_grouper(n_opt, name)
        partition[name] = (
            n.components[name].static.index[(countries != country) & (countries != "")],
            n_opt.components[name].static.index[
                (countries_opt == country) | (countries_opt == "")
            ],
        )

    for name in names:
        comp_opt = n_opt.components[name]

        # Disable extension and fix optimal value
        attrs = [
            col.removesuffix("_extendable")
            for col in comp_opt.static.columns
            if col.endswith("_nom_extendable")
        ]
        comp_opt.static[attrs] = comp_opt.static[[f"{attr}_opt" for attr in attrs]]
        comp_opt.static[[f"{attr}_extendable" for attr in attrs]] = False

        foreign, home_opt = partition[name]
        overlap = foreign.intersection(home_opt)
        if not overlap.empty:
            raise RuntimeError(
                f"There are {name}s both in {country} and abroad: {overlap.to_list()}"
            )

        n.remove(name, foreign)
        n_opt.remove(name, home_opt)

    n.merge(n_opt, components_to_skip=components_to_skip, inplace=True)
