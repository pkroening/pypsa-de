# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
import logging

import pandas as pd
import pypsa
from linopy import LinearExpression

logger = logging.getLogger(__name__)

NATIONAL_CO2_LIMIT: str = "co2_atmosphere_national"
CO2_LIMIT_PREFIX: str = "CO2Limit"


def national_co2_limit_name(country: str) -> str:
    """
    Name of the CO2 budget of one country.

    Parameters
    ----------
    country : str
        Country the budget belongs to

    Returns
    -------
    str
        Name of its GlobalConstraint, e.g. "CO2Limit_DE"
    """
    return f"{CO2_LIMIT_PREFIX}_{country}"


def get_buses_of_country(
    n: pypsa.Network,
    country: str,
    eu_assignment: str | None = None,
) -> tuple[pd.Index, pd.Index]:
    """
    Get the buses of the country and those of the foreign ones.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    country : str
        Country the study is about
    eu_assignment : str | None
        Whether to assign the EU-wide buses to "home", to "foreign" or, if None,
        to neither

    Returns
    -------
    tuple[pd.Index, pd.Index]
        Buses of the country, buses of the foreign countries
    """
    eu = n.buses["location"] == "EU"
    home = (n.buses["country"] == country) & ~eu
    foreign = ~home & ~eu

    if eu_assignment == "home":
        home |= eu
    elif eu_assignment == "foreign":
        foreign |= eu

    return n.buses.index[home], n.buses.index[foreign]


def get_cross_border_components(
    country: str,
    n: pypsa.Network,
    ignore_co2: bool = True,
) -> dict[str, pd.Series]:
    """
    Sign the connectors crossing the border: +1 into, -1 out of the country.

    The sign is relative to `bus0`, so that multiplying it with the flow variable
    yields a positive value for an import and a negative one for an export.

    Parameters
    ----------
    country : str
        Country the study is about
    n : pypsa.Network
        Network to be optimized
    ignore_co2 : bool
        Treat co2 and atmosphere buses as being inside the country, so that
        emissions are not counted as a traded commodity

    Returns
    -------
    dict[str, pd.Series]
        Sign per component, for "Line" and "Link"
    """
    if not n.transformers.empty:
        raise NotImplementedError("Cross-border transformers are not accounted for.")

    buses_home, buses_foreign = get_buses_of_country(
        n=n, country=country, eu_assignment="foreign"
    )
    if ignore_co2:
        buses_home = buses_home.union(
            n.buses.index[n.buses.index.str.contains("co2|atmosphere")]
        )

    cross_border = {}
    for c in ("Line", "Link"):
        comp = n.components[c]
        static = comp.static
        bus_cols = [f"bus{port}" for port in comp.ports]
        inside = static[bus_cols].isin(buses_home)
        outside = static[bus_cols].isin(buses_foreign)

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
    as a link from the EU fuel bus, so its costs would fall outside every country.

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
    comp = n.components[c]
    static = comp.static
    country = pd.Series("", index=static.index)
    for bus in sorted(f"bus{p}" for p in comp.ports):
        country = country.where(
            country != "", static[bus].map(n.buses.country).fillna("")
        )

    backwards = static.index[static.index.str.contains("-reversed")]
    forwards = backwards.str.replace("-reversed", "")
    paired = forwards.isin(static.index)
    country[backwards[paired]] = country[forwards[paired]].to_numpy()

    return country.rename("country")


def location_grouper(
    n: pypsa.Network,
    c: str,
    port: str = "",
    nice_names: bool = False,
) -> pd.Series:
    """
    Group components by the location of their first port that has one.

    The regional counterpart of `country_grouper`, one level finer: the node an asset
    sits at rather than the country it belongs to. The nationalised commodity pools,
    see `national_buses`, are located at their country rather than at a node, so
    whatever hangs off them is grouped under the country and is not part of any region.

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
        Location per component
    """
    comp = n.components[c]
    static = comp.static
    location = pd.Series("", index=static.index)
    for bus in sorted(f"bus{p}" for p in comp.ports):
        location = location.where(
            location != "", static[bus].map(n.buses.location).fillna("")
        )

    backwards = static.index[static.index.str.contains("-reversed")]
    forwards = backwards.str.replace("-reversed", "")
    paired = forwards.isin(static.index)
    location[backwards[paired]] = location[forwards[paired]].to_numpy()

    return location.rename("location")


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


def split_df_by_country(
    df: pd.DataFrame, country: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split statistics grouped by country into the country's and the foreign part.

    Parameters
    ----------
    df : pd.DataFrame
        Values with a "country" index level, as returned by the `n.statistics`
        accessor with `groupby=country_grouper`
    country : str
        Country the study is about

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Values of the country, values of the foreign countries
    """
    home = df.index.get_level_values("country") == country

    return df.loc[home], df.loc[~home]


def select_country(
    df: pd.DataFrame | pd.Series, country: str | None
) -> pd.DataFrame | pd.Series:
    """
    Keep the country's part of a statistic and drop the level it was read off.

    The counterpart of `split_df_by_country` for postprocessing, which throws the
    foreign part away and hands back a statistic of the shape the network wide one
    has. A run without a country of interest is left alone.

    Parameters
    ----------
    df : pd.DataFrame | pd.Series
        Values with a "country" index level
    country : str | None
        Country the study is about, or None to leave the values alone

    Returns
    -------
    pd.DataFrame | pd.Series
        Values of the country, without the "country" level
    """
    if not country:
        return df

    home, _ = split_df_by_country(df, country)

    return home.droplevel("country")


def split_expression_by_country(
    expr: LinearExpression, country: str
) -> tuple[LinearExpression, LinearExpression]:
    """
    Split an expression grouped by country into the country's and the foreign part.

    Uses the same country assignment as `split_df_by_country` does for the
    corresponding `n.statistics` values. Both halves keep their groups, so that the
    foreign one can still be taken apart per country, see `group_expression_by_country`.

    Parameters
    ----------
    expr : LinearExpression
        Expression with a ("component", "country") group index, as returned by
        the `n.optimize.expressions` accessor with `groupby=country_grouper`
    country : str
        Country the study is about

    Returns
    -------
    tuple[LinearExpression, LinearExpression]
        Expression of the country, expression of the foreign countries
    """
    groups = expr.indexes["group"]
    home = groups.get_level_values("country") == country

    return expr.sel(group=groups[home]), expr.sel(group=groups[~home])


def group_expression_by_country(
    expr: LinearExpression, level: str = "country"
) -> dict[str, LinearExpression]:
    """
    Sum an expression grouped by component and region into one term per region.

    Parameters
    ----------
    expr : LinearExpression
        Expression with a ("component", level) group index, as returned by
        the `n.optimize.expressions` accessor with `groupby=country_grouper` or
        `groupby=location_grouper`
    level : str
        Name of the group level to sum over, the one the grouper is named after

    Returns
    -------
    dict[str, LinearExpression]
        Scalar expression per region, the assets belonging to none under ""
    """
    groups = expr.indexes["group"]
    regions = groups.get_level_values(level)

    return {
        region: expr.sel(group=groups[regions == region]).sum()
        for region in regions.unique()
    }


def build_co2_expression(n: pypsa.Network) -> LinearExpression:
    """
    Build the net CO2 emissions of the network as a linear expression.

    The counterpart of `n.statistics.energy_balance` on the atmosphere bus, grouped by
    country in the same way, see `country_grouper`: what the emitting links put into the
    atmosphere, less what direct air capture and biogenic capture take back out again.
    Only links reach the bus, the store on it merely accounts for the total.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized

    Returns
    -------
    LinearExpression
        Emissions grouped by component and country
    """
    return n.optimize.expressions.energy_balance(
        components=["Link"], bus_carrier="co2", groupby=country_grouper
    )


def add_national_co2_limits(n: pypsa.Network) -> None:
    """
    Bound the emissions of every country by its own share of the CO2 budget.

    Replaces the network-wide limit `add_co2_atmosphere_constraint` puts on the level of
    the atmosphere store. Under a single budget abatement lands wherever it is cheapest
    and whatever one country saves frees the same amount for its neighbours; under one
    budget each it has to happen where the emissions are. The budgets are written per
    country by `add_co2limit`, so this is a no-op on a network carrying the
    network-wide limit instead.

    The atmosphere store starts empty and only links reach its bus, so the emissions
    measured here add up to exactly the store level the network-wide limit bounds.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized, modified in place
    """
    glcs = n.global_constraints[n.global_constraints["type"] == NATIONAL_CO2_LIMIT]
    if glcs.empty:
        return

    if n.has_investment_periods:
        raise NotImplementedError(
            "National CO2 budgets cover a single horizon. Under perfect foresight they "
            "would bound the emissions of every investment period at once, next to the "
            "carbon budget `prepare_perfect_foresight` adds."
        )

    emissions = group_expression_by_country(build_co2_expression(n))

    stranded = emissions.pop("", None)
    if stranded is not None and (stranded.coeffs != 0).any():
        raise ValueError(
            "Emissions of assets on a bus without a country escape every national CO2 "
            "budget. Set `sector: regionalise_eu_buses: true` so that every emitting "
            "asset belongs to a country."
        )

    for name, glc in glcs.iterrows():
        country = name.removeprefix(f"{CO2_LIMIT_PREFIX}_")
        if country not in emissions:
            logger.warning(f"No emitting asset in {country}, its CO2 budget is unused.")
            continue

        n.model.add_constraints(
            emissions[country] <= glc["constant"], name=f"GlobalConstraint-{name}"
        )
