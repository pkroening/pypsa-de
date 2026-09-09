# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Holding the foreign countries at their cost optimum.

Only the country the study is about is free to deviate: abroad the cost-optimal
capacities are fixed and may merely be redispatched, within the room
`scripts.mga.nearoptimal` gives a neighbour to serve what the country shifts across
the border.
"""

import logging

import pandas as pd
import pypsa
from pypsa.descriptors import nominal_attrs
from pypsa.optimization.optimize import lookup

from scripts.regional.buses import get_buses_of_country
from scripts.regional.components import country_grouper

logger = logging.getLogger(__name__)

# The variables a class dispatches against its nominal capacity, see `lookup`
OPERATIONAL: str = "not nominal and not handle_separately"


def minimal_capacities(
    n: pypsa.Network, assets: dict[str, pd.Index]
) -> dict[str, pd.Series]:
    """
    The smallest capacity the dispatch of a solved network fits under, per asset and
    component class, what `fix_capacities_with_headroom` fixes an asset to. A limit `p
    <= p_nom * p_max_pu` is met to the tolerance of the solver, so the dispatch may lie
    a little outside the capacity it came out optimal at; `p / p_max_pu` of the hour the
    limit binds is the capacity it does fit under. Every operational variable is
    measured against both of its limits, a lower one below zero holding an asset running
    backwards and dividing the same way; one above zero is covered by `relax_floors`.
    """
    minimal = {}
    for component, names in assets.items():
        c = n.components[component]
        needed = []
        for attr in lookup.loc[component].query(OPERATIONAL).index:
            # A passive branch reports its flow as p0
            dispatch = c.dynamic[attr if attr in c.dynamic else "p0"]
            dispatch = dispatch.reindex(columns=names)
            lower, upper = (
                b.sel(name=names).to_pandas() for b in c.get_bounds_pu(attr)
            )
            needed.append(dispatch / upper.where(upper > 0))
            needed.append(dispatch / lower.where(lower < 0))
        minimal[component] = pd.concat(needed).max().fillna(0.0).clip(lower=0.0)

    return minimal


def relax_floors(n: pypsa.Network, assets: dict[str, pd.Index]) -> pd.Series:
    """
    Lower a floor above zero to what the dispatch of a solved network covers, per asset,
    the counterpart of `minimal_capacities` for a limit holding a dispatch up: `p >=
    p_nom * p_min_pu` rises with the capacity, so a dispatch that sat at the floor of
    the run, or a tolerance below it, is left outside. The share is brought down to what
    the fixed capacity and the dispatch cover, in the hours the asset is active and
    short, and no lower than zero, so that a limit meant as a floor stays one. Returns
    what every floor gave, per unit of capacity, for the assets whose floor gave.
    """
    given = {}
    for component, names in assets.items():
        c = n.components[component]
        attr = nominal_attrs[component]
        capacity = c.static.loc[names, attr]
        capacity = capacity[capacity > 0]
        if capacity.empty:
            continue
        active = c.get_activity_mask(n.snapshots, capacity.index)
        for var in lookup.loc[component].query(OPERATIONAL).index:
            lower = c.get_bounds_pu(var)[0].sel(name=capacity.index).to_pandas()
            if not (lower > 0).to_numpy().any():
                continue
            dispatch = c.dynamic[var if var in c.dynamic else "p0"]
            dispatch = dispatch.reindex(columns=capacity.index)
            short = active & (lower > 0) & (lower.mul(capacity, axis=1) > dispatch)
            relaxed = lower.where(
                ~short, dispatch.div(capacity, axis=1).clip(lower=0.0)
            )
            gave = (lower - relaxed).max()
            changed = gave.index[gave > 0]
            if changed.empty:
                continue
            key = f"{attr.removesuffix('_nom')}_min_pu"
            c.dynamic[key] = pd.concat(
                [
                    c.dynamic[key].drop(columns=changed, errors="ignore"),
                    relaxed[changed],
                ],
                axis="columns",
            )
            given[component] = gave[changed]

    return pd.concat(given) if given else pd.Series(dtype=float)


def fix_capacities_with_headroom(
    n: pypsa.Network,
    atol: float = 1e-6,
    warn_above: float = 1.0,
) -> None:
    """
    Fix the capacities of a solved network to its optimum, with the room it was solved
    with. Writing a capacity back as a constant, `fix_optimal_capacities`, leaves the
    cost optimal dispatch outside its own limit wherever the solver met that limit to a
    tolerance, and on a bus whose every supply is capped there is nothing to fall back
    on; so every capacity is raised to what its own dispatch asks for, see
    `minimal_capacities`, plus `atol` for the rounding, a room above `warn_above`
    reported as a capacity built rather than a tolerance covered. What was not
    extendable, and what the optimum did not build, keeps its capacity. A floor above
    zero is brought down to what the dispatch covers instead, see `relax_floors`.
    """
    extendables = {}
    for component in nominal_attrs:
        c = n.components[component]
        assets = c.extendables.intersection(c.active_assets)
        if not assets.empty:
            extendables[component] = assets
    if not extendables:
        return

    n.optimize.fix_optimal_capacities()

    minimal = minimal_capacities(n, extendables)

    granted = {}
    for component, assets in extendables.items():
        static = n.components[component].static
        attr = nominal_attrs[component]
        capacity = static.loc[assets, attr]
        room = (minimal[component] - capacity).clip(lower=0.0) + atol
        room = room.where(capacity != 0, 0.0)
        static.loc[assets, attr] = capacity + room
        granted[component] = room

    room = pd.concat(granted)
    largest = float(room.max())
    message = (
        f"The capacities are fixed with the room their dispatch asks for, at most "
        f"{largest:.3e} on {room.idxmax()[1]}, more than the floor of {atol:.3e} on "
        f"{int((room > atol).sum())} of {len(room)} of them."
    )
    if largest > warn_above:
        logger.warning(f"{message} That is a capacity built, not a tolerance covered.")
    else:
        logger.info(message)

    floors = relax_floors(n, extendables)
    if not floors.empty:
        logger.info(
            f"The floors of {len(floors)} assets are lowered to what their dispatch "
            f"covers under the fixed capacity, by at most {floors.max():.3e} per unit "
            f"on {floors.idxmax()[1]}."
        )


def fix_foreign_countries(
    n: pypsa.Network,
    network_opt: str,
    country: str,
) -> None:
    """
    Replace every foreign country by the cost optimal network of `network_opt`, opened
    once more by `set_mga_constraints`: only `country` is free to deviate, abroad the
    cost optimal capacities are fixed with their headroom and may merely be
    redispatched. Components are attributed like their costs are, see `country_grouper`,
    the connectors touching the country included, so that the part taken from the
    optimum matches the part of the cost bound taken from it; assets belonging to no
    country stay with `n`.
    """
    buses_home, buses_foreign = get_buses_of_country(
        n=n, country=country, eu_assignment="home"
    )

    n_opt = pypsa.Network(network_opt)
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

    # Components are attributed like their costs are, the connectors touching the
    # country included, so that the part of the network taken from `n_opt` matches
    # the part of the cost bound taken from it. Assets on an EU-wide bus belong to no
    # country and are shared, so they stay with `n`. Buses have no country of their
    # own and are split directly. Assigned up front because the removals below drop
    # the buses the country of a component is read from.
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
