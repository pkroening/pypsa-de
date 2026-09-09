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
    Split a statistic grouped by country, see `country_grouper`, into the country's part
    and the foreign one.
    """
    home = df.index.get_level_values("country") == country

    return df.loc[home], df.loc[~home]


def select_country(
    df: pd.DataFrame | pd.Series, country: str | None
) -> pd.DataFrame | pd.Series:
    """
    Keep the country's part of a statistic and drop the level it was read off, the
    counterpart of `split_df_by_country` for the postprocessing; a run without a country
    is left alone.
    """
    if not country:
        return df

    home, _ = split_df_by_country(df, country)

    return home.droplevel("country")


def select_country_balance(
    balance: pd.Series, country: str, level: str = "bus_carrier"
) -> pd.Series:
    """
    Keep the country's part of an energy balance and what no country carries. A balance
    is read off the bus a flow lands on, so a bus belonging to no country leaves its
    flows outside every country: the commodity pools of `regionalise_eu_buses`, whose
    carrier the countries hold themselves, are dropped with the foreign part, while the
    atmosphere, which no country holds a share of, is kept, or a summary scoped to one
    country would have no emissions in it.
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
    Split an expression grouped by component and country, see `country_grouper`, into
    the country's part and the foreign one, both keeping their groups.
    """
    groups = expr.indexes["group"]
    home = groups.get_level_values("country") == country

    return expr.sel(group=groups[home]), expr.sel(group=groups[~home])


def group_expression_by_country(
    expr: LinearExpression, level: str = "country"
) -> dict[str, LinearExpression]:
    """
    Sum an expression grouped by component and region into one term per region, the
    assets belonging to none under ""; a network of several investment periods keeps one
    term per period.
    """
    groups = expr.indexes["group"]
    regions = groups.get_level_values(level)

    return {
        region: expr.sel(group=groups[regions == region]).sum("group")
        for region in regions.unique()
    }
