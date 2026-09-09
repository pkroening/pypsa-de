# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/features/carbon.py, what the country emits and what it imports.
"""

import numpy as np
import pandas as pd
import pytest

from scripts.mga.features.carbon import (
    co2_features,
    consumption_intensity,
    traded_emissions,
)
from test.mga_networks import solved_two_countries


@pytest.fixture(scope="module")
def optimum():
    return solved_two_countries()


def test_the_intensity_of_what_is_consumed_follows_the_power_through_transit():
    snapshots = pd.Index([0, 1])
    countries = ["A", "B", "C"]
    generation = pd.DataFrame(
        [[100.0, 50.0, 0.0], [100.0, 0.0, 0.0]], index=snapshots, columns=countries
    )
    emissions = pd.DataFrame(
        [[100.0, 0.0, 0.0], [100.0, 0.0, 0.0]], index=snapshots, columns=countries
    )
    # B buys 50 from A in both hours, C buys 25 from B
    imports = np.zeros((2, 3, 3))
    imports[:, 1, 0] = 50.0
    imports[:, 2, 1] = 25.0

    intensity = consumption_intensity(generation, imports, emissions)

    # Clean generation halves B's mix in the first hour and C inherits it
    assert intensity.loc[0].to_list() == pytest.approx([1.0, 0.5, 0.5])
    assert intensity.loc[1].to_list() == pytest.approx([1.0, 1.0, 1.0])


def test_the_countrys_emissions_are_what_its_turbine_burns(optimum):
    emissions = co2_features(optimum)["co2_emissions"]
    # The gas of 60 MWh in the windless hour, at 0.2 t per MWh of gas
    assert emissions.to_dict() == pytest.approx({"DE": 0.2 * 60.0 / 0.4})


def test_the_power_traded_carries_no_emissions_from_a_clean_neighbour(optimum):
    traded = traded_emissions(optimum)
    assert traded.loc["DE", "generated"] == pytest.approx(30.0)
    assert traded.loc["DE", "imported"] == 0.0
    assert traded.loc["FR"].to_list() == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert traded["consumed"].sum() == pytest.approx(traded["generated"].sum())
