# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The quantity an inequality feature spreads, per region, and what it is taken per.

An inequality feature is not about how much of a quantity there is but about how
evenly the regions carry it. Every weight of the mga config is therefore divided by
what its region is measured against, one of `INEQUALITY_DENOMINATORS`, and the share
that comes out is what `scripts.mga.features.inequality.objective` optimizes and
`scripts.mga.features.inequality.measured` reads back.
"""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
import pypsa

from scripts.mga.labels import STATIC
from scripts.mga.weights import carrier_weights
from scripts.regional.components import in_country

logger = logging.getLogger(__name__)

# What a share is taken per where its feature names none, see
# `INEQUALITY_DENOMINATORS`
POTENTIAL: str = "potential"
# The energy that potential yields, the availability of every asset folded in on
# both sides of the share, see `resource_hosted`
RESOURCE: str = "resource"
# The denominators a region hosts of the quantity itself, which a quantity hosting no
# potential cannot be taken per, see `spread_against`
HOSTED: tuple[str, ...] = (POTENTIAL, RESOURCE)


def inequality_shares(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
    per: str = POTENTIAL,
    population: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Spread the carrier weights of the mga config over the regions a quantity is shared
    out between.

    An inequality feature is not about how much of a quantity there is but about how
    evenly the regions carry it, so every weight is divided by what its region could
    host at most. A region then contributes the share of its own potential that is
    taken up, which is comparable across regions of different size and wind resource,
    and the weights stay constants of a linear expression, see
    `build_inequality_objective`.

    The potential of a region is the potential of what may still be built there plus
    what already stands: the land use constraint takes the existing capacity off the
    potential of the extendable asset, so the two add up to the land the region has.
    Whatever is already built is part of the fleet a region carries and is counted with
    it, unlike in `objective_weights`, where a fixed capacity would only add a constant
    to a linear objective.

    The vintages a perfect foresight run splits an extendable asset into carry that same
    potential each, the land being theirs together rather than each: the land use
    constraint bounds what they add up to, see `add_land_use_constraint_perfect`. It is
    counted on the first of them and left off the rest, so that a region is measured
    against the land it has and not against as many copies of it as the pathway has
    horizons.

    Only static nominal capacities are measured this way. A region hosting a share of
    the turbines is what the feature is about, and a flow has no potential to be
    measured against.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    weights_config : dict
        Weights per component, see `get_objective_weights`
    country : str | None
        Country the study is about, or None for a study without one
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place
    per : str
        Name of what a region is measured against, see `INEQUALITY_DENOMINATORS`
    population : pd.Series | None
        People per region, what the denominator spreading a quantity per head counts

    Returns
    -------
    pd.DataFrame
        Region, weight and extendability per component, keyed by component class,
        attribute and component, the weights normalised by what the region is measured
        against
    """
    columns = ["region", "weight", "extendable"]
    unknown = set(weights_config) - {STATIC}
    if unknown:
        raise ValueError(
            f"An inequality feature is measured on the {STATIC} nominal capacities a "
            f"region hosts, not on its {sorted(unknown)} attributes."
        )

    entries = []
    for component, attrs in (weights_config.get(STATIC) or {}).items():
        comp = n.components[component]
        static = comp.static
        if "bus" not in static:
            raise ValueError(
                f"A component of {component} hangs off more than one bus, so there is "
                "no region carrying it."
            )
        home = in_country(n, component, country, groupers)
        for attr, carriers in (attrs or {}).items():
            w = carrier_weights(static, carriers).where(home, 0.0)
            w = w[w != 0]
            if w.empty:
                continue

            assets = static.loc[w.index]
            extendable = assets.index.isin(comp.extendables)
            potential = assets[f"{attr}_max"].where(extendable, assets[attr])
            shared = (
                assets[extendable]
                .duplicated(subset=["bus", "carrier"])
                .reindex(assets.index, fill_value=False)
            )
            availability = mean_availability(n, component, attr, assets.index)
            if not np.isfinite(potential).all():
                unlimited = list(potential.index[~np.isfinite(potential)])
                raise ValueError(
                    f"The components {unlimited} carry no {attr}_max, so there is "
                    "nothing to measure the share of their region against."
                )

            entries.append(
                pd.DataFrame(
                    {
                        "component": component,
                        "attr": attr,
                        "name": w.index,
                        "region": assets["bus"]
                        .map(n.buses["location"])
                        .fillna(assets["bus"])
                        .values,
                        "weight": w.values,
                        "potential": (w * potential).where(~shared, 0.0).values,
                        "yield": availability.values,
                        "resource": (w * potential * availability)
                        .where(~shared, 0.0)
                        .values,
                        "extendable": extendable,
                    }
                )
            )

    if not entries:
        return pd.DataFrame(columns=columns)

    shares = pd.concat(entries, ignore_index=True)
    against = INEQUALITY_DENOMINATORS[per](n, population, shares)

    # A region measured against nothing carries no share and would only divide by zero
    shares = shares[shares["region"].map(against) > 0].copy()
    if per == RESOURCE:
        # What a capacity yields over what the region could, see `resource_hosted`
        shares["weight"] *= shares["yield"]
    shares["weight"] /= shares["region"].map(against)

    return shares.set_index(["component", "attr", "name"])[columns]


def on_average_region(
    counted: pd.Series | None, regions: pd.Index, what: str
) -> pd.Series:
    """
    A count of something a region holds, taken relative to the average region.

    What divides a share is then the order of one however many people or megawatt hours
    it counts, which leaves the share in the unit of the quantity rather than of the
    count. The ratios between the regions are untouched, so every measure reads the
    same spread, and the objective is spared a scale of its own from the units.

    Parameters
    ----------
    counted : pd.Series | None
        What every region holds, per region
    regions : pd.Index
        Regions a share is spread over
    what : str
        Name of the count, for the error where none of it is known

    Returns
    -------
    pd.Series
        Count of the region over that of the average one, per region
    """
    against = (
        pd.Series(dtype=float)
        if counted is None
        else counted.reindex(regions).fillna(0.0)
    )
    if not (against > 0).any():
        logger.warning(
            f"The regions {list(regions)} are to be measured against the {what} they "
            "hold, of which none is known, so none of them carries a share."
        )
        return against

    return against / against[against > 0].mean()


def industrial_electricity(n: pypsa.Network) -> pd.Series:
    """
    What industry draws from the grid in a year, per region.

    A denominator of its own for the inequality features, see `INEQUALITY_DENOMINATORS`,
    which spreads a capacity over what industry there is to serve rather than over the
    land there is to build on. Read off the loads rather than off their dispatch, so
    that it is the same constant before a solve and after one.

    Parameters
    ----------
    n : pypsa.Network
        Network, solved or not

    Returns
    -------
    pd.Series
        Electricity industry draws over the horizon, per region
    """
    loads = n.loads[n.loads["carrier"] == "industry electricity"]
    if loads.empty:
        return pd.Series(dtype=float)

    drawn = n.get_switchable_as_dense("Load", "p_set")[loads.index]
    drawn = drawn.mul(n.snapshot_weightings.objective, axis=0).sum()
    regions = n.buses["location"].reindex(loads["bus"]).fillna(loads["bus"])

    return drawn.groupby(regions.values).sum()


def mean_availability(
    n: pypsa.Network, component: str, attr: str, names: pd.Index
) -> pd.Series:
    """
    What a unit of nominal capacity yields on average, per asset.

    The per-unit availability over the snapshots, each weighted by what it stands for:
    the capacity factor of a generator, one for a capacity that is always there. Read
    off `p_max_pu` for `p_nom`, `e_max_pu` for `e_nom` and so on.

    Parameters
    ----------
    n : pypsa.Network
        Network the assets belong to
    component : str
        Component class of the assets
    attr : str
        Nominal attribute the weights apply to
    names : pd.Index
        Assets to read

    Returns
    -------
    pd.Series
        Mean availability per unit of capacity, per asset
    """
    pu_attr = attr.replace("nom", "max_pu")
    if pu_attr not in n.components[component].static:
        return pd.Series(1.0, index=names)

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

    return (pu * weightings).sum() / weightings.sum()


def resource_hosted(
    n: pypsa.Network, population: pd.Series | None, shares: pd.DataFrame
) -> pd.Series:
    """The energy the potential a region hosts would yield, per region."""
    return shares.groupby("region")["resource"].sum()


def potential_hosted(
    n: pypsa.Network, population: pd.Series | None, shares: pd.DataFrame
) -> pd.Series:
    """The potential a region hosts of the carriers a feature weighs, per region."""
    return shares.groupby("region")["potential"].sum()


def one_per_region(
    n: pypsa.Network, population: pd.Series | None, shares: pd.DataFrame
) -> pd.Series:
    """One, which leaves a quantity spread over the regions as it stands, per region."""
    return pd.Series(1.0, index=pd.Index(shares["region"].unique(), name="region"))


def people_of_region(
    n: pypsa.Network, population: pd.Series | None, shares: pd.DataFrame
) -> pd.Series:
    """The people living in a region, over those of the average one, per region."""
    return on_average_region(population, shares["region"].unique(), "people")


def industry_of_region(
    n: pypsa.Network, population: pd.Series | None, shares: pd.DataFrame
) -> pd.Series:
    """What industry draws in a region, over that of the average one, per region."""
    return on_average_region(
        industrial_electricity(n), shares["region"].unique(), "industrial demand"
    )


INEQUALITY_DENOMINATORS: dict[
    str, Callable[[pypsa.Network, pd.Series | None, pd.DataFrame], pd.Series]
] = {
    POTENTIAL: potential_hosted,
    RESOURCE: resource_hosted,
    "absolute": one_per_region,
    "capita": people_of_region,
    "industry": industry_of_region,
}
"""What a share is taken per, per name a feature carries it under.

A feature is defined once and named once per denominator: `inequality_wind` carries the
weights and `inequality_wind_potential`, `inequality_wind_capita` and the rest spread
them over one of these, see `base_feature`. A feature naming none is measured against
`POTENTIAL`, the potential of the region itself, a share of which is a share already.
`RESOURCE` is that potential with the availability of every asset folded in on both
sides, the energy a region could yield rather than the capacity it could host, so that
a megawatt counts by what it produces where the region is. The land the vintages of an
asset share is valued at the yield of the one carrying its potential, the first, on
either side of the optimization alike, so a region rebuilt with better turbines than
its first vintage may read a share above one."""


def spread_against(
    n: pypsa.Network, per: str, population: pd.Series | None, regions: pd.Index
) -> pd.Series:
    """
    What a quantity hosting no potential is measured against, per region.

    The denominators read the regions off the shares of a weighted feature; the
    investment of a horizon has regions and nothing else, and no potential of its own
    to be taken per. A region measured against nothing carries no share and is left
    out, as it is by `inequality_shares`.

    Parameters
    ----------
    n : pypsa.Network
        Network the regions belong to
    per : str
        What the quantity is taken per, see `INEQUALITY_DENOMINATORS`
    population : pd.Series | None
        People per region, what the quantity is taken per head by
    regions : pd.Index
        Regions the quantity is spread over

    Returns
    -------
    pd.Series
        What the region is measured against, per region carrying a share
    """
    if per in HOSTED:
        raise ValueError(
            f"The regions {list(regions)} host no potential of what is spread over "
            f"them, so it cannot be taken per {per}."
        )

    against = INEQUALITY_DENOMINATORS[per](
        n, population, pd.DataFrame({"region": pd.Index(regions, name="region")})
    )

    return against[against > 0]
