# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What the fleet of a technology costs, per country.

The annualised capital cost of everything of a technology standing in a horizon,
`n.statistics.capex`, for the carriers a feature names: the capacity features priced,
so that the axes of a space share a currency and the width of one technology can be put
next to another, see `scripts.mga.hull`. What stands is counted whether the horizon
built it, inherited it or found it there, the way a capacity feature is read as it
stands, see `weighted_contributions`, and a feature is one part of the `capex` the cost
family measures, see `cost_features`. The expansion alone, `expanded_capex`, reads
differently under the two foresights: a myopic horizon inherits what was built before
it fixed, a horizon split off a perfect foresight run keeps every vintage extendable,
so the one counts the vintage of the horizon and the other every vintage of the
pathway. A feature is named by the mga config, borrowing the carriers of the capacity
feature it belongs to through a yaml anchor.
"""

import pandas as pd
import pypsa

from scripts.regional.components import country_grouper

CAPEX: str = "capex"
"""What the mga config names a capex feature with: weight per carrier."""

UNIT: str = "EUR/a"
"""The unit every feature of the family is measured in, see `technology_capex`."""

COUNTRY: str = "country"
CARRIER: str = "carrier"


def measures_capex(spec: dict | None) -> bool:
    """Whether a feature of the mga config prices the fleet of a technology."""
    return CAPEX in (spec or {})


def priced_technologies(features_config: dict) -> dict[str, dict[str, float]]:
    """The weight per carrier of every capex feature of the mga config."""
    return {
        feature: (spec or {})[CAPEX] or {}
        for feature, spec in (features_config or {}).items()
        if measures_capex(spec)
    }


def technology_capex(
    n: pypsa.Network, technologies: dict[str, dict[str, float]]
) -> dict[str, pd.Series]:
    """
    The annualised capital cost of what stands in the horizon per country, per feature,
    see `priced_technologies`.
    """
    capex = n.statistics.capex(groupby=[country_grouper, CARRIER])
    carriers = capex.index.get_level_values(CARRIER)

    return {
        feature: capex.mul(carriers.map(weights).fillna(0.0).to_numpy())
        .groupby(level=COUNTRY)
        .sum()
        for feature, weights in technologies.items()
    }
