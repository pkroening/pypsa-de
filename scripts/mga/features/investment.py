# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What the expansion of a technology costs, per country.

The annualised capital cost of what a horizon decides to build, counted for the carriers
a feature names. It is the same decision the capacity features count in megawatts, priced
rather than measured: `expanded_capex` is the capital cost of a component times the
capacity it gains, so an investment axis is a linear image of the capacities behind it,
taken component by component and so not a rescaling of their sum. What it buys is a
space whose axes share a currency, which is what lets the width of one technology be put
next to the width of another, see `scripts.mga.hull`.

Only what the horizon decides is counted. A capacity carried over from an earlier one is
sunk, the myopic pathway never revisits it, and pricing it again would put the whole
history of a pathway on an axis meant to hold one step of it, see
`evaluate_cost_recovery`. The capacity features are read over the extendable components
alone for the same reason, see `objective_weights`, so the two spaces hold the same
decisions and part only over what a component costs: a technology of one carrier comes
out a straight rescaling of its capacity, one mixing carriers of different cost turns
with the mix.

A feature is named by the mga config rather than by this module, so that a study may
price as many technologies as it cares to compare, and it borrows the carriers of the
capacity feature it belongs to through a yaml anchor.
"""

import pandas as pd
import pypsa

from scripts.regional.components import country_grouper

INVESTMENT: str = "investment"
"""What the mga config names an investment feature with: weight per carrier."""

UNIT: str = "EUR/a"
"""The unit every feature of the family is measured in, see `technology_investments`."""

COUNTRY: str = "country"
CARRIER: str = "carrier"


def measures_investment(spec: dict | None) -> bool:
    """
    Whether a feature of the mga config prices the expansion of a technology.

    Parameters
    ----------
    spec : dict | None
        What the mga config holds for the feature

    Returns
    -------
    bool
        Whether the feature is measured as an investment
    """
    return INVESTMENT in (spec or {})


def priced_technologies(features_config: dict) -> dict[str, dict[str, float]]:
    """
    The carriers every investment feature of the mga config prices.

    Parameters
    ----------
    features_config : dict
        Features of the mga config

    Returns
    -------
    dict[str, dict[str, float]]
        Weight per carrier, per feature
    """
    return {
        feature: (spec or {})[INVESTMENT] or {}
        for feature, spec in (features_config or {}).items()
        if measures_investment(spec)
    }


def technology_investments(
    n: pypsa.Network, technologies: dict[str, dict[str, float]]
) -> dict[str, pd.Series]:
    """
    Measure what every technology of the study costs to expand, per country.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    technologies : dict[str, dict[str, float]]
        Weight per carrier, per feature, see `priced_technologies`

    Returns
    -------
    dict[str, pd.Series]
        Annualised investment of the horizon per country, per feature
    """
    expanded = n.statistics.expanded_capex(groupby=[country_grouper, CARRIER])
    carriers = expanded.index.get_level_values(CARRIER)

    return {
        feature: expanded.mul(carriers.map(weights).fillna(0.0).to_numpy())
        .groupby(level=COUNTRY)
        .sum()
        for feature, weights in technologies.items()
    }
