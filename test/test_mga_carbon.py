# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/features/carbon.py, what the country emits.
"""

import pytest

from scripts.mga.features.carbon import co2_features
from test.mga_networks import solved_two_countries


@pytest.fixture(scope="module")
def optimum():
    return solved_two_countries()


def test_the_countrys_emissions_are_what_its_turbine_burns(optimum):
    emissions = co2_features(optimum)["co2_emissions"]
    # The gas of 60 MWh in the windless hour, at 0.2 t per MWh of gas
    assert emissions.to_dict() == pytest.approx({"DE": 0.2 * 60.0 / 0.4})
