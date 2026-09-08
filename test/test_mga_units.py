# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/units.py, how the value of a feature is written down.
"""

import pytest

from scripts.mga.units import magnitude, scale_label


@pytest.mark.parametrize(
    ("exponent", "unit", "expected"),
    [
        (0, "MW", "MW"),
        (3, "MW", "GW"),
        (6, "MWh", "TWh"),
        (9, "EUR/a", "GEUR/a"),
        (0, "-", "-"),
        (0, None, ""),
        (6, None, "10⁶"),
        # Further than the prefixes reach, so the unit keeps its own magnitude
        (15, "MWh", "10¹⁵ MWh"),
        # An area takes no prefix, the one it carries being squared
        (3, "km²", "10³ km²"),
        (0, "km²", "km²"),
    ],
)
def test_scale_label_states_one_magnitude(exponent, unit, expected):
    assert scale_label(exponent, unit) == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1.0, 999.0], 0),
        ([1e3, 5e5], 3),
        ([-2e7], 6),
        ([0.0, 0.0], 0),
        ([float("nan")], 0),
    ],
)
def test_magnitude_is_the_power_of_a_thousand(values, expected):
    assert magnitude(values) == expected
