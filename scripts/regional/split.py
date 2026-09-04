# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Cutting what the model holds along the countries it is spread over.

The same cut on either side of the optimization: a frame of measured values and an
expression over the decision variables are split and grouped by the country of the
component, so that a bound read off the one applies to the other.
"""

import pandas as pd
from linopy import LinearExpression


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


def select_country_balance(
    balance: pd.Series, country: str, level: str = "bus_carrier"
) -> pd.Series:
    """
    Keep the country's part of an energy balance, and what no country carries.

    A balance is read off the bus a flow lands on, so the pypsa `country` grouper gives
    it the country of that bus rather than of the component, and a bus belonging to none
    leaves its flows outside every country. Two kinds of bus do: the commodity pools
    `regionalise_eu_buses` hands out from, whose carrier the countries hold themselves,
    and the atmosphere, which no country holds a share of and which the whole network
    emits into.

    The first is the country's own business and is read where it is spent, so the pool
    is dropped with the rest of the foreign part. The second has nowhere else to go and
    is kept: it is the network's, and a summary scoped to one country would otherwise
    have no emissions in it at all.

    Parameters
    ----------
    balance : pd.Series
        Values with a "country" index level, as `n.statistics.energy_balance` returns
        them grouped by country
    country : str
        Country the study is about
    level : str
        Index level naming what a flow landed on

    Returns
    -------
    pd.Series
        Values of the country and of the carriers no country carries, without the
        "country" level
    """
    countries = balance.index.get_level_values("country")
    carriers = balance.index.get_level_values(level)
    hosted = carriers[countries != ""].unique()

    kept = (countries == country) | ((countries == "") & ~carriers.isin(hosted))

    return balance[kept].droplevel("country")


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
        Scalar expression per region, the assets belonging to none under "". A network
        of several investment periods keeps one term per period, the only dimension
        the groups are spread over besides the region
    """
    groups = expr.indexes["group"]
    regions = groups.get_level_values(level)

    return {
        region: expr.sel(group=groups[regions == region]).sum("group")
        for region in regions.unique()
    }
