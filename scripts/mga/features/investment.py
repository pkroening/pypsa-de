# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What the expansion of a technology costs, per country.

The annualised capital cost of what a horizon decides to build, `expanded_capex`, for
the carriers a feature names: the decision the capacity features count in megawatts,
priced, so that the axes of a space share a currency and the width of one technology
can be put next to another, see `scripts.mga.hull`. Only what the horizon decides is
counted, a capacity carried over from an earlier one being sunk, the same way
`objective_weights` reads the capacity features over the extendable components alone.
A feature is named by the mga config, borrowing the carriers of the capacity feature it
belongs to through a yaml anchor.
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
    """Whether a feature of the mga config prices the expansion of a technology."""
    return INVESTMENT in (spec or {})


def priced_technologies(features_config: dict) -> dict[str, dict[str, float]]:
    """The weight per carrier of every investment feature of the mga config."""
    return {
        feature: (spec or {})[INVESTMENT] or {}
        for feature, spec in (features_config or {}).items()
        if measures_investment(spec)
    }


def technology_investments(
    n: pypsa.Network, technologies: dict[str, dict[str, float]]
) -> dict[str, pd.Series]:
    """
    The annualised investment of the horizon per country, per feature, see
    `priced_technologies`.
    """
    expanded = n.statistics.expanded_capex(groupby=[country_grouper, CARRIER])
    carriers = expanded.index.get_level_values(CARRIER)

    return {
        feature: expanded.mul(carriers.map(weights).fillna(0.0).to_numpy())
        .groupby(level=COUNTRY)
        .sum()
        for feature, weights in technologies.items()
    }
