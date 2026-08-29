# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Turning the carrier weights of the mga config into weights on components.

The primitives every feature is built and measured with: which components a weight
names, which of them belong to the country, which buses make up their electricity
pool, which variable a weight on a port applies to and what a solved network
holds for it.
"""

import pandas as pd
import pypsa
from pypsa.statistics import port_efficiency

from scripts.mga.labels import ELECTRICITY_CARRIERS, STATIC
from scripts.regional.components import country_grouper


def carrier_weights(static: pd.DataFrame, carriers: dict | None) -> pd.Series:
    """
    Spread the carrier weights of the mga config over the components.

    Parameters
    ----------
    static : pd.DataFrame
        Static data of the component class
    carriers : dict | None
        Weight per carrier, or None to weight nothing

    Returns
    -------
    pd.Series
        Weight per component
    """
    weights = pd.Series(0.0, index=static.index)
    for carrier, const in (carriers or {}).items():
        weights[static["carrier"] == carrier] = const

    return weights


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


def electricity_buses(n: pypsa.Network) -> pd.Index:
    """
    Get the buses making up the national electricity pools.

    Transmission and distribution are taken as one pool per country: the link between
    them never crosses a border, so which of the two an asset hangs on does not matter
    for the trade between countries, and rooftop generation is not left out.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    pd.Index
        Names of the electricity buses
    """
    return n.buses.index[n.buses["carrier"].isin(ELECTRICITY_CARRIERS)]


def port_weights(
    n: pypsa.Network, component: str, attr: str, w: pd.Series
) -> tuple[str, pd.Series]:
    """
    Move a weight on the flow at a port over to the variable that flow follows.

    Only the flow at the first port is a variable of the model, `Link-p` and `Line-s`.
    The flows at the other ports exist on the solved network alone and follow it by the
    efficiency the port injects with, `p0 = p` and `p1 = -efficiency * p`, so weighting
    one of them is weighting that variable by the efficiency. A feature is then about
    what a converter delivers rather than about what it draws, with every vintage
    counted by the efficiency it was built with.

    The efficiency has to be a constant for the two flows to stay proportional. Where
    it follows the weather, as the coefficient of performance of a heat pump does, the
    variable itself is to be weighted.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    component : str
        Name of the component class
    attr : str
        Name of the attribute, a port such as "p1" or a variable such as "p"
    w : pd.Series
        Weight per component

    Returns
    -------
    tuple[str, pd.Series]
        Name of the variable and the weight on it, both unchanged where the attribute
        is not a port
    """
    base = attr.rstrip("0123456789")
    port = attr[len(base) :]
    if not port or port not in n.components[component].ports:
        return attr, w

    efficiency = port_efficiency(n, component, port, dynamic=True)
    if isinstance(efficiency, pd.DataFrame):
        efficiency = efficiency[w.index]
        varying = efficiency.columns[efficiency.nunique() > 1]
        if not varying.empty:
            raise NotImplementedError(
                f"The efficiency of {sorted(varying)} varies over the snapshots, so "
                f"their {attr} is no constant multiple of the flow the model decides "
                f"on. Weight {base} instead."
            )
        efficiency = efficiency.iloc[0]

    # A passive branch names its ports after the power flowing over it rather than
    # after its variable, see `solved_values`
    variable = "s" if component in n.passive_branch_components else base

    return variable, -w * efficiency[w.index].to_numpy()


def solved_values(
    n: pypsa.Network, component: str, attr: str, kind: str
) -> pd.DataFrame | pd.Series:
    """
    Read the optimized values of the variable a weight applies to.

    The counterpart of `n.model[f"{component}-{attr}"]`, which `objective_weights` is
    written against, see `pypsa.optimize.assign_solution`. A passive branch stores its
    flow as the one of its first port rather than under the name of its variable.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    component : str
        Name of the component class
    attr : str
        Name of the attribute
    kind : str
        Either "static" or "dynamic"

    Returns
    -------
    pd.DataFrame | pd.Series
        Snapshots by component for a dynamic attribute, value per component for a
        static one
    """
    c = n.components[component]

    if kind == STATIC:
        return c.static[f"{attr}_opt"]
    if component in n.passive_branch_components and attr == "s":
        return c.dynamic["p0"]

    return c.dynamic[attr]
