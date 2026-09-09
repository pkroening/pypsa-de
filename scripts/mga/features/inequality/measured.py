# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What the regions of a solved network carry, and what the objective charged them for.
"""

import pandas as pd
import pypsa

from scripts.mga.features.inequality.measures import (
    INEQUALITY_MEASURES,
    inequality_marginal,
)
from scripts.mga.features.inequality.naming import (
    INEQUALITY_INVESTMENT,
    base_feature,
    inequality_denominators,
    parse_denominator,
)
from scripts.mga.features.inequality.shares import (
    POTENTIAL,
    inequality_shares,
    spread_against,
)
from scripts.mga.labels import INDEX, STATIC, TOTAL
from scripts.mga.naming import QUADRATIC
from scripts.mga.weights import solved_values
from scripts.regional.components import location_grouper


def asset_shares(n: pypsa.Network, shares: pd.DataFrame) -> pd.DataFrame:
    """
    What every asset contributes to the share of its region, per asset.

    The weights of `inequality_shares` on the capacities a solve came out with. Summing
    the value over the regions gives what a region carries, see `measured_shares`, and
    holding it per asset is what `inequality_contributions` charges the objective by, so
    the rate and what it is applied to are read off one product.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    shares : pd.DataFrame
        Region, weight and extendability per component, see `inequality_shares`

    Returns
    -------
    pd.DataFrame
        Contribution and region per component and component name
    """
    columns = ["value", "region"]
    if shares.empty:
        return pd.DataFrame(
            columns=columns, index=pd.MultiIndex.from_arrays([[], []], names=INDEX)
        )

    assets = []
    for (component, attr), group in shares.groupby(level=["component", "attr"]):
        names = group.index.get_level_values("name")
        values = solved_values(n, component, attr, STATIC).loc[names]
        assets.append(
            pd.DataFrame(
                {
                    "value": group["weight"].to_numpy() * values.to_numpy(),
                    "region": group["region"].to_numpy(),
                },
                index=pd.MultiIndex.from_arrays(
                    [[component] * len(names), names], names=INDEX
                ),
            )
        )

    return pd.concat(assets)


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

    The counterpart of the expressions `build_inequality_objective` spreads a quantity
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
        Name of what a region is measured against, see `INEQUALITY_DENOMINATORS`
    population : pd.Series | None
        People per region, what the denominator spreading a quantity per head counts

    Returns
    -------
    pd.Series
        Share taken up, per region
    """
    shares = inequality_shares(n, weights_config, country, groupers, per, population)
    if shares.empty:
        return pd.Series(dtype=float)

    return asset_shares(n, shares).groupby("region")["value"].sum()


def measured_investment_shares(
    n: pypsa.Network, per: str, population: pd.Series
) -> pd.Series:
    """
    Measure what every region invested in the horizon, per what it is measured against.

    The counterpart of the expressions `build_investment_shares` spreads the investment
    over the regions with, read off the optimized capacities. Whatever hangs off a
    nationalised commodity pool rather than off a node belongs to no region and is left
    out, see `read_population`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    per : str
        What the investment is taken per, see `INEQUALITY_DENOMINATORS`
    population : pd.Series
        People per region, see `read_population`

    Returns
    -------
    pd.Series
        Annuity of the capacity the horizon decided on, per region, over what the
        region is measured against, see `spread_against`
    """
    expanded = n.statistics.expanded_capex(
        groupby=location_grouper, aggregate_across_components=True
    )
    against = spread_against(n, per, population, population.index)

    return expanded.reindex(against.index).fillna(0.0) / against


def inequality_contributions(
    n: pypsa.Network,
    weights_config: dict,
    feature: str,
    country: str | None,
    population: pd.Series | None = None,
    measure: str = QUADRATIC,
) -> pd.Series:
    """
    What every component contributes to an inequality feature, at the margin.

    An inequality objective charges no fixed weight but its gradient, see
    `inequality_marginal`, read with the measure the objective names: times what the
    component contributes to the share of its region it is what the objective puts on
    the component.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Weights per component, of a feature or of an objective function
    feature : str
        Name of the inequality feature
    country : str | None
        Country to measure, or None to measure the whole network
    population : pd.Series | None
        People per region, needed by the features spreading a quantity per head
    measure : str
        How the objective spreads the quantity, see `parse_measure`

    Returns
    -------
    pd.Series
        Contribution per component class and component
    """
    contributions = []

    if base_feature(feature) == INEQUALITY_INVESTMENT:
        if country:
            home = n.buses["country"].reindex(population.index) == country
            population = population[home]
        per = parse_denominator(feature)
        shares = measured_investment_shares(n, per, population)
        rate = inequality_marginal(shares, measure) / spread_against(
            n, per, population, population.index
        )
        expanded = n.statistics.expanded_capex(groupby="name", groupby_method="sum")
        for component, values in expanded.groupby(level="component"):
            values = values.droplevel("component")
            regions = location_grouper(n, component).reindex(values.index)
            contributions.append(
                pd.concat({component: values * regions.map(rate)}, names=INDEX)
            )
    else:
        shares = inequality_shares(
            n,
            weights_config,
            country,
            per=parse_denominator(feature),
            population=population,
        )
        assets = asset_shares(n, shares)
        rate = inequality_marginal(assets.groupby("region")["value"].sum(), measure)
        contributions.append(assets["value"] * assets["region"].map(rate))

    if not contributions:
        return pd.Series(dtype=float)

    return pd.concat(contributions).groupby(level=INDEX).sum().dropna()


def investment_features(
    n: pypsa.Network, population: pd.Series
) -> dict[str, pd.Series]:
    """
    Measure how unevenly the investment of a horizon falls on the regions of a country.

    The counterpart of the `inequality_investment` objectives, how far the regions of a
    country lie apart in what they invest per head, per what industry draws or as it
    stands, read every way an inequality feature is measured, see
    `INEQUALITY_MEASURES`. A country is measured on its own regions, the way the
    objective takes it, since a denominator is put relative to the average region. The
    total is taken over the regions of the whole network, where the capacities of the
    countries whose dispatch alone is a decision sit at their cost optimum rather than
    anywhere the objective put them.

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
    countries = n.buses["country"].reindex(population.index)

    measured = {}
    for per in inequality_denominators(INEQUALITY_INVESTMENT):
        by_country = {
            country: measured_investment_shares(
                n, per, population[countries == country]
            )
            for country in countries.dropna().unique()
        }
        total = measured_investment_shares(n, per, population)
        for measure, read in INEQUALITY_MEASURES.items():
            spread = pd.Series(
                {country: read(shares) for country, shares in by_country.items()}
            )
            spread[TOTAL] = read(total)
            measured[f"{INEQUALITY_INVESTMENT}_{per}_{measure}"] = spread

    return measured
