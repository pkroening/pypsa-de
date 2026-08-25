# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
import logging

import pypsa
from pypsa.descriptors import nominal_attrs

from scripts._regional import (
    country_grouper,
    get_buses_of_country,
)

logger = logging.getLogger(__name__)


def fix_capacities_with_headroom(
    n: pypsa.Network,
    atol: float = 1e-2,
) -> None:
    """
    Fix the capacities of a solved network to its optimum, with the room it was solved
    with.

    A solved network is feasible only up to the tolerance of the solver it came out of,
    so an asset may dispatch a little above the capacity it came out optimal at: while
    the capacity is free the limit is a row over two variables, and a row is met to a
    tolerance rather than exactly. Writing the capacity back as a constant, see
    `fix_optimal_capacities`, leaves the cost-optimal dispatch above its own limit, and
    on a bus whose demand is fixed and whose every supply is capped there is no other
    dispatch to fall back on.

    Every capacity taken from the solution is therefore granted a little room. What the
    room has to cover is the slack left on the limit divided by the availability of the
    hour it binds at, a quantity of its own rather than a share of the capacity: the
    assets asking for the most of it are the ones running at a fraction of a unit. The
    headroom is an amount, accordingly, and not a factor.

    Whatever was not extendable keeps the capacity it was given. That is no result of
    the optimization and carries the same limit here as in the run it is taken from.
    An asset the cost optimum did not build keeps its zero as well, so that no room is
    made for a technology the optimum turned down.

    Parameters
    ----------
    n : pypsa.Network
        Solved network, modified in place
    atol : float
        Amount granted on top of a capacity, in the unit the capacity is given in. It
        has to cover the feasibility tolerance of the solver divided by the smallest
        availability a capacity binds at.
    """
    fixed = {}
    for component, attr in nominal_attrs.items():
        comp = n.components[component]
        fixed[component] = attr, comp.extendables.intersection(comp.active_assets)

    n.optimize.fix_optimal_capacities()

    for component, (attr, assets) in fixed.items():
        if assets.empty:
            continue
        static = n.components[component].static
        capacity = static.loc[assets, attr]
        static.loc[assets, attr] = capacity.where(capacity == 0, capacity + atol)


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
    country = snakemake.params.country
    buses_home, buses_foreign = get_buses_of_country(
        n=n, country=country, eu_assignment="home"
    )

    n_opt = pypsa.Network(snakemake.input.network_opt)
    fix_capacities_with_headroom(n_opt)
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
        foreign, home_opt = partition[name]
        overlap = foreign.intersection(home_opt)
        if not overlap.empty:
            raise RuntimeError(
                f"There are {name}s both in {country} and abroad: {overlap.to_list()}"
            )

        n.remove(name, foreign)
        n_opt.remove(name, home_opt)

    n.merge(n_opt, components_to_skip=components_to_skip, inplace=True)
