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
    What every asset contributes to the share of its region, per component: the weights
    of `inequality_shares` on the capacities a solve came out with, summed over a region
    by `measured_shares` and charged per asset by `inequality_contributions`, so that
    the rate and what it applies to are read off one product.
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
    The share every region takes up of what it is measured against, read off the
    optimized capacities, the counterpart of the expressions of
    `build_inequality_objective`.
    """
    shares = inequality_shares(n, weights_config, country, groupers, per, population)
    if shares.empty:
        return pd.Series(dtype=float)

    return asset_shares(n, shares).groupby("region")["value"].sum()


def measured_investment_shares(
    n: pypsa.Network, per: str, population: pd.Series
) -> pd.Series:
    """
    What every region invested in the horizon per what it is measured against, the
    counterpart of `build_investment_shares` read off `expanded_capex`; whatever hangs
    off a nationalised pool rather than a node belongs to no region and is left out, see
    `read_population`.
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
    What every component contributes to an inequality feature at the margin, per
    component class and component: an inequality objective charges no fixed weight but
    its gradient, see `inequality_marginal`, read with the `measure` the objective
    names, times what the component contributes to the share of its region.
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
    How unevenly the investment of a horizon falls on the regions, the counterpart of
    the `inequality_investment` objectives, per denominator and measure of
    `INEQUALITY_MEASURES`: per country on its own regions, the way the objective takes
    it, and the total over the regions of the whole network, where the countries whose
    dispatch alone is a decision sit at their cost optimum.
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
