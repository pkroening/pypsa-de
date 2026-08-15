# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
import pandas as pd
import pypsa
from linopy import LinearExpression


def get_buses_of_regions(
    n: pypsa.Network,
    region: list[str],
    eu_assignment: str | None = None,
) -> tuple[pd.Index, pd.Index]:
    """
    Get the buses in- and outside of the region.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    region : list[str]
        Countries being part of region
    eu_assignment : str | None
        Whether to assign the EU-wide buses to "in_region", "out_region", "both"
        or, if None, to neither

    Returns
    -------
    tuple[pd.Index, pd.Index]
        Buses inside, buses outside of region
    """
    eu = n.buses["location"] == "EU"
    inside = n.buses["country"].isin(region) & ~eu
    outside = ~inside & ~eu

    if eu_assignment in ("in_region", "both"):
        inside |= eu
    if eu_assignment in ("out_region", "both"):
        outside |= eu

    return n.buses.index[inside], n.buses.index[outside]


def get_cross_border_components(
    region: list[str],
    n: pypsa.Network,
    ignore_co2: bool = True,
) -> dict[str, pd.Series]:
    """
    Sign the connectors crossing the region border: +1 into, -1 out of the region.

    The sign is relative to `bus0`, so that multiplying it with the flow variable
    yields a positive value for an import and a negative one for an export.

    Parameters
    ----------
    region : list[str]
        Countries being part of region
    n : pypsa.Network
        Network to be optimized
    ignore_co2 : bool
        Treat co2 and atmosphere buses as being inside the region, so that
        emissions are not counted as a traded commodity

    Returns
    -------
    dict[str, pd.Series]
        Sign per component, for "Line" and "Link"
    """
    if not n.transformers.empty:
        raise NotImplementedError("Cross-border transformers are not accounted for.")

    buses_inside, buses_outside = get_buses_of_regions(
        n=n, region=region, eu_assignment="out_region"
    )
    if ignore_co2:
        buses_inside = buses_inside.union(
            n.buses.index[n.buses.index.str.contains("co2|atmosphere")]
        )

    cross_border = {}
    for c in ("Line", "Link"):
        static = n.components[c].static
        bus_cols = [col for col in static.columns if col.startswith("bus")]
        inside = static[bus_cols].isin(buses_inside)
        outside = static[bus_cols].isin(buses_outside)

        # Unused ports fall in neither set, co2 buses in both; skip both cases
        crossing = inside ^ outside
        into = (inside.gt(inside["bus0"], axis=0) & crossing).any(axis="columns")
        out_of = (inside.lt(inside["bus0"], axis=0) & crossing).any(axis="columns")

        cross_border[c] = (
            pd.Series(0, index=static.index).mask(into, 1).mask(out_of, -1)
        )

    return cross_border


def country_grouper(
    n: pypsa.Network,
    c: str,
    port: str = "",
    nice_names: bool = False,
) -> pd.Series:
    """
    Group components by the country of their first port that has one.

    Drop-in replacement for `pypsa.statistics.groupers.country`, usable as the
    `groupby` argument of both `n.statistics` and `n.optimize.expressions`.
    The pypsa grouper reads a single port, which leaves everything anchored on an
    EU-wide commodity bus without a country: conventional generation is modelled
    as a link from the EU fuel bus, so its costs would fall outside every region.

    The two halves of a lossy bidirectional link are one asset sharing one capacity,
    so the reversed copy is grouped with its forward link rather than with the
    country its swapped `bus0` points at.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    c : str
        Name of the component class
    port : str
        Unused. Kept for the signature the pypsa statistics accessors call with
    nice_names : bool
        Unused. Kept for the signature the pypsa statistics accessors call with

    Returns
    -------
    pd.Series
        Country per component
    """
    static = n.components[c].static
    country = pd.Series("", index=static.index)
    for bus in sorted(col for col in static.columns if col.startswith("bus")):
        country = country.where(
            country != "", static[bus].map(n.buses.country).fillna("")
        )

    backwards = static.index[static.index.str.contains("-reversed")]
    forwards = backwards.str.replace("-reversed", "")
    paired = forwards.isin(static.index)
    country[backwards[paired]] = country[forwards[paired]].to_numpy()

    return country.rename("country")


def national_name(name: str, country: str) -> str:
    """
    Name of the national copy of an EU-wide bus or asset.

    Parameters
    ----------
    name : str
        Name of the EU-wide component, e.g. "EU oil primary"
    country : str
        Country the copy belongs to

    Returns
    -------
    str
        Name of the copy, e.g. "DE oil primary"
    """
    return f"{country} {name.removeprefix('EU ')}"


def national_buses(n: pypsa.Network, bus: str, nodes: pd.Index) -> pd.Series:
    """
    Resolve an EU-wide commodity bus to the national copy each node draws from.

    Nodes keep the EU-wide bus where its carrier was not nationalised at all. Once
    it was, every node has to resolve: a node falling back would draw on a pool that
    is either gone or belongs to no country, and pypsa-eur silently recreates a bare
    bus for the first case.

    Parameters
    ----------
    n : pypsa.Network
        Network the buses belong to
    bus : str
        Name of the EU-wide commodity bus, e.g. "EU coal"
    nodes : pd.Index
        Nodes of the assets drawing from the bus

    Returns
    -------
    pd.Series
        Bus to draw from, per node
    """
    national = (
        nodes.to_series()
        .map(n.buses["country"])
        .map(lambda country: national_name(bus, country))
    )
    resolved = national.isin(n.buses.index)

    if resolved.any() and not resolved.all():
        raise ValueError(
            f"{bus} is nationalised, but there is no copy of it for "
            f"{sorted(national[~resolved].unique())}"
        )

    return national.where(resolved, bus)


def split_df_by_region(
    df: pd.DataFrame, region: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split statistics grouped by country into their in- and out-of-region part.

    Parameters
    ----------
    df : pd.DataFrame
        Values with a "country" index level, as returned by the `n.statistics`
        accessor with `groupby=country_grouper`
    region : list[str]
        Countries being part of region

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Values inside, values outside of region
    """
    in_region = df.index.get_level_values("country").isin(region)

    return df.loc[in_region], df.loc[~in_region]


def split_expression_by_region(
    expr: LinearExpression, region: list[str]
) -> tuple[LinearExpression, LinearExpression]:
    """
    Split an expression grouped by country into its in- and out-of-region part.

    Uses the same country assignment as `split_df_by_region` does for the
    corresponding `n.statistics` values.

    Parameters
    ----------
    expr : LinearExpression
        Expression with a ("component", "country") group index, as returned by
        the `n.optimize.expressions` accessor with `groupby=country_grouper`
    region : list[str]
        Countries being part of region

    Returns
    -------
    tuple[LinearExpression, LinearExpression]
        Expression inside, expression outside of region
    """
    groups = expr.indexes["group"]
    in_region = groups.get_level_values("country").isin(region)

    return (
        expr.sel(group=groups[in_region]).sum(),
        expr.sel(group=groups[~in_region]).sum(),
    )
