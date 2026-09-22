# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What the country emits, as an expression of the model and as a measurement of it.

Scope 1 is what the assets of the country put into the atmosphere.
"""

import pandas as pd
import pypsa

from scripts.regional.components import country_grouper

UNITS: dict[str, str] = {"co2_emissions": "t/a"}
"""The unit every feature of the family is measured in, see `co2_features`."""

OBJECTIVES: tuple[str, ...] = ("co2_emissions", "co2_emissions_total")
"""The objectives built from the emission expression of the network rather than
from carrier weights, see `build_co2_expression` and `set_mga_objective`. The
total one measures the whole network, the other the country alone."""


def co2_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    The CO2 a country puts into the atmosphere itself, its scope 1, the counterpart of
    the `co2_emissions` objective; nothing on a network without an atmosphere bus.
    """
    if "co2" not in n.buses.carrier.values:
        return {}

    emissions = n.statistics.energy_balance(
        components=["Link"],
        bus_carrier="co2",
        groupby=country_grouper,
        aggregate_across_components=True,
    )

    return {"co2_emissions": emissions}
