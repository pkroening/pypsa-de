# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What the regions of a solved network carry, and what the objective charged them for.
"""

import pandas as pd
import pypsa

from scripts.mga.features.equality.measures import (
    EQUALITY_MEASURES,
    equality_marginal,
)
from scripts.mga.features.equality.naming import (
    EQUALITY_INVESTMENT,
    parse_denominator,
)
from scripts.mga.features.equality.shares import POTENTIAL, equality_shares
from scripts.mga.labels import INDEX, STATIC, TOTAL
from scripts.mga.weights import solved_values
from scripts.regional.components import location_grouper


def measured_shares(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
    per: str = POTENTIAL,
    population: pd.Series | None = None,
) -> pd.Series:
    """
    Measure the share every region takes up of what it is measured against.

    The counterpart of the expressions `build_equality_objective` spreads a quantity
    over the regions with, read off the optimized capacities.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Weights per component, of a feature or of an objective function
    country : str | None
        Country to measure, or None to measure the whole network
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    per : str
        Name of what a region is measured against, see `EQUALITY_DENOMINATORS`
    population : pd.Series | None
        People per region, what the denominator spreading a quantity per head counts

    Returns
    -------
    pd.Series
        Share taken up, per region
    """
    shares = equality_shares(n, weights_config, country, groupers, per, population)
    if shares.empty:
        return pd.Series(dtype=float)

    contributions = []
    for (component, attr), assets in shares.groupby(level=["component", "attr"]):
        names = assets.index.get_level_values("name")
        values = solved_values(n, component, attr, STATIC).loc[names]
        contributions.append(
            pd.Series(assets["weight"].values * values.values, index=assets["region"])
        )

    return pd.concat(contributions).groupby(level=0).sum()


def measured_investment_shares(n: pypsa.Network, population: pd.Series) -> pd.Series:
    """
    Measure what every region invested in the horizon, per head.

    The counterpart of the expressions `build_investment_shares` spreads the investment
    over the regions with, read off the optimized capacities. Whatever hangs off a
    nationalised commodity pool rather than off a node belongs to no region and is left
    out, see `read_population`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    population : pd.Series
        People per region, see `read_population`

    Returns
    -------
    pd.Series
        Annuity of the capacity the horizon decided on, per head, per region
    """
    expanded = n.statistics.expanded_capex(
        groupby=location_grouper, groupby_method="sum"
    )
    expanded = expanded.groupby(level="location").sum()

    return expanded.reindex(population.index).fillna(0.0) / population


def equality_contributions(
    n: pypsa.Network,
    weights_config: dict,
    feature: str,
    country: str | None,
    population: pd.Series | None = None,
) -> pd.Series:
    """
    Measure what every component contributes to an equality feature, at the margin.

    An equality objective is quadratic, so what a region is charged for a unit more is
    not a weight of the objective but its gradient, see `equality_marginal`: the further
    a region lies above the mean the dearer whatever puts it there, and a region below
    the mean is paid for the same unit. Times what the component contributes to the
    share of its region it is what the objective puts on the component.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Weights per component, of a feature or of an objective function
    feature : str
        Name of the equality feature
    country : str | None
        Country to measure, or None to measure the whole network
    population : pd.Series | None
        People per region, needed by the features spreading a quantity per head

    Returns
    -------
    pd.Series
        Contribution per component class and component
    """
    contributions = []

    if feature == EQUALITY_INVESTMENT:
        if country:
            home = n.buses["country"].reindex(population.index) == country
            population = population[home]
        shares = measured_investment_shares(n, population)
        rate = equality_marginal(shares) / population
        expanded = n.statistics.expanded_capex(groupby="name", groupby_method="sum")
        for component, values in expanded.groupby(level="component"):
            values = values.droplevel("component")
            regions = location_grouper(n, component).reindex(values.index)
            contributions.append(
                pd.concat({component: values * regions.map(rate)}, names=INDEX)
            )
    else:
        per = parse_denominator(feature)
        weights = equality_shares(
            n, weights_config, country, per=per, population=population
        )
        rate = equality_marginal(
            measured_shares(n, weights_config, country, per=per, population=population)
        )
        for (component, attr), assets in weights.groupby(level=["component", "attr"]):
            names = assets.index.get_level_values("name")
            values = solved_values(n, component, attr, STATIC).loc[names]
            weighted = pd.Series(assets["weight"].values * values.values, index=names)
            regions = pd.Series(assets["region"].values, index=names)
            contributions.append(
                pd.concat({component: weighted * regions.map(rate)}, names=INDEX)
            )

    if not contributions:
        return pd.Series(dtype=float)

    return pd.concat(contributions).groupby(level=INDEX).sum().dropna()


def investment_features(
    n: pypsa.Network, population: pd.Series
) -> dict[str, pd.Series]:
    """
    Measure how unevenly the investment of a horizon falls on the people of a country.

    The counterpart of the `equality_investment` objective, how far the regions of a
    country lie apart in what they invest per head, read every way an equality feature
    is measured, see `EQUALITY_MEASURES`. The total is taken
    over the regions of the whole network, where the capacities of the countries whose
    dispatch alone is a decision sit at their cost optimum rather than anywhere the
    objective put them.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    population : pd.Series
        People per region, see `read_population`

    Returns
    -------
    dict[str, pd.Series]
        Spread per country, per feature and measure
    """
    shares = measured_investment_shares(n, population)
    countries = n.buses["country"].reindex(shares.index)

    measured = {}
    for measure, read in EQUALITY_MEASURES.items():
        spread = shares.groupby(countries).apply(read)
        spread[TOTAL] = read(shares)
        measured[
            f"{EQUALITY_INVESTMENT}_{measure}" if measure else EQUALITY_INVESTMENT
        ] = spread

    return measured
