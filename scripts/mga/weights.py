# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Turning the carrier weights of the mga config into weights on components.

The primitives every feature is built and measured with: which components a weight
names, which variable a weight on a port applies to and what a solved network
holds for them.
"""

import pandas as pd
import pypsa
from pypsa.statistics import port_efficiency

from scripts.mga.labels import STATIC


def carrier_weights(static: pd.DataFrame, carriers: dict | None) -> pd.Series:
    """Weight per component of a class, from the weight per carrier of the config."""
    weights = pd.Series(0.0, index=static.index)
    for carrier, const in (carriers or {}).items():
        weights[static["carrier"] == carrier] = const

    return weights


def full_load_hours(
    n: pypsa.Network, component: str, attr: str, names: pd.Index
) -> pd.Series:
    """
    The hours a year a unit of nominal capacity runs at full load, per asset: the
    availability read off `p_max_pu` for `p_nom`, `e_max_pu` for `e_nom` and so on,
    weighted over the snapshots of the periods the asset stands in, a full year for a
    capacity that is always there. What a potential is valued by under `yield_hosted`.
    """
    pu_attr = attr.replace("nom", "max_pu")
    if pu_attr not in n.components[component].static:
        return pd.Series(8760.0, index=names)

    pu = n.get_switchable_as_dense(component, pu_attr, inds=names)
    weightings = pd.DataFrame(
        {name: n.snapshot_weightings.generators for name in names}
    )
    if n.has_investment_periods:
        # A vintage is read over the periods it stands in alone
        standing = pd.DataFrame(
            {
                period: n.get_active_assets(component, period).reindex(
                    names, fill_value=False
                )
                for period in n.investment_periods
            }
        ).T
        weightings = weightings.where(
            standing.reindex(pu.index.get_level_values(0)).set_axis(pu.index), 0.0
        )

    return 8760 * (pu * weightings).sum() / weightings.sum()


def port_weights(
    n: pypsa.Network, component: str, attr: str, w: pd.Series
) -> tuple[str, pd.Series]:
    """
    Move a weight on the flow at a port, "p1" say, over to the variable that flow
    follows, `Link-p` or `Line-s`, scaled by the efficiency of the port: `p1 =
    -efficiency * p`, so a feature is about what a converter delivers, every vintage
    by its own efficiency. Refused where the efficiency varies over the snapshots,
    as a heat pump's does; the variable itself is to be weighted then. An attribute
    that is no port is returned unchanged.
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
    The optimized values of the variable a weight applies to, the counterpart of
    `n.model[f"{component}-{attr}"]`: snapshots by component for a dynamic attribute,
    a value per component for a static one. A passive branch stores its flow as `p0`.
    """
    c = n.components[component]

    if kind == STATIC:
        return c.static[f"{attr}_opt"]
    if component in n.passive_branch_components and attr == "s":
        return c.dynamic["p0"]

    return c.dynamic[attr]
