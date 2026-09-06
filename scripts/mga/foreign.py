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

from scripts.regional.buses import get_buses_of_country
from scripts.regional.components import country_grouper

logger = logging.getLogger(__name__)


def minimal_capacities(
    n: pypsa.Network, assets: dict[str, pd.Index]
) -> dict[str, pd.Series]:
    """
    The smallest capacity the dispatch of a solved network fits under, per asset.

    What `fix_capacities_with_headroom` fixes an asset to. While the capacity is free
    the limit `p <= p_nom * p_max_pu` is a row over two variables, and a row is met to
    the tolerance of the solver rather than exactly, so the dispatch of a solution may
    lie a little outside the capacity it came out optimal at. `p / p_max_pu` of the hour
    the limit binds at is the capacity that dispatch does fit under, read off the
    solution itself rather than guessed from a tolerance.

    Both limits are measured. An asset running backwards, a bidirectional link or a
    storage unit charging, is held by `p_min_pu`, which is negative and divides the same
    way. A `p_min_pu` above zero holds a dispatch up rather than down, and no capacity
    covers it, so it is left alone.

    Only the classes dispatching against a nominal capacity are measured. Whatever is
    limited by an energy rather than by a power is left out, no case of one having
    turned up.

    Parameters
    ----------
    n : pypsa.Network
        Solved network, its capacities already fixed
    assets : dict[str, pd.Index]
        Components to measure, per component class

    Returns
    -------
    dict[str, pd.Series]
        Capacity the dispatch of an asset asks for, per component class
    """
    minimal = {}
    for component, attr in (("Generator", "p"), ("Link", "p0"), ("StorageUnit", "p")):
        names = assets.get(component)
        if names is None or names.empty:
            continue
        dispatch = n.components[component].dynamic[attr].reindex(columns=names)
        upper = n.get_switchable_as_dense(component, "p_max_pu")[names]
        lower = n.get_switchable_as_dense(component, "p_min_pu")[names]
        needed = pd.concat(
            [
                (dispatch / upper.where(upper > 0)).max(),
                (dispatch / lower.where(lower < 0)).max(),
            ],
            axis=1,
        )
        minimal[component] = needed.max(axis=1).fillna(0.0).clip(lower=0.0)

    return minimal


def fix_capacities_with_headroom(
    n: pypsa.Network,
    atol: float = 1e-6,
    warn_above: float = 1.0,
) -> None:
    """
    Fix the capacities of a solved network to its optimum, with the room it was solved
    with.

    Writing a capacity back as a constant, see `fix_optimal_capacities`, leaves the
    cost-optimal dispatch outside its own limit wherever the solver met that limit to a
    tolerance rather than exactly, and on a bus whose demand is fixed and whose every
    supply is capped there is no other dispatch to fall back on.

    Every capacity is therefore raised to what its own dispatch asks for, see
    `minimal_capacities`, so that the solution it is taken from stays feasible however
    the solve was configured. Read off the solution asset by asset, an asset running at
    a fraction of a unit asks for what it needs and no other one is widened for it.

    Whatever was not extendable keeps the capacity it was given. That is no result of
    the optimization and carries the same limit here as in the run it is taken from.
    An asset the cost optimum did not build keeps its zero as well, so that no room is
    made for a technology the optimum turned down.

    Parameters
    ----------
    n : pypsa.Network
        Solved network, modified in place
    atol : float
        Amount every capacity is granted on top, in the unit it is given in. It covers
        the rounding of the limit the capacity is put back into and the classes that
        dispatch against no capacity of their own, not the tolerance of the solve.
    warn_above : float
        Room granted to a single asset that is reported as a warning. Above it a
        capacity is being invented rather than a tolerance covered.
    """
    fixed = {}
    for component, attr in nominal_attrs.items():
        comp = n.components[component]
        fixed[component] = attr, comp.extendables.intersection(comp.active_assets)

    n.optimize.fix_optimal_capacities()

    minimal = minimal_capacities(n, {c: a for c, (_, a) in fixed.items()})

    granted = {}
    for component, (attr, assets) in fixed.items():
        if assets.empty:
            continue
        static = n.components[component].static
        capacity = static.loc[assets, attr]
        needed = minimal.get(component, pd.Series(0.0, index=assets))
        room = (needed.reindex(assets).fillna(0.0) - capacity).clip(lower=0.0) + atol
        static.loc[assets, attr] = capacity.where(capacity == 0, capacity + room)
        granted[component] = room.where(capacity != 0, 0.0)

    if not granted:
        return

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


def fix_foreign_countries(
    n: pypsa.Network,
    network_opt: str,
    country: str,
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
    network_opt : str
        Path of the cost-optimal network the foreign countries are taken from
    country : str
        Country the study is about, the only one left free
    """
    buses_home, buses_foreign = get_buses_of_country(
        n=n, country=country, eu_assignment="home"
    )

    n_opt = pypsa.Network(network_opt)
    # fix_capacities_with_headroom(n_opt)
    n_opt.optimize.fix_optimal_capacities()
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
