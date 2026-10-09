# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/naming.py, the names a run of the study is known by.
"""

import pytest

from scripts.mga.naming import (
    parse_feature,
    parse_horizon,
    parse_measure,
    parse_mga_wildcard,
    parse_range,
)


@pytest.mark.parametrize(
    "objective, feature, horizon",
    [
        ("max-capac_wind_2035", "capac_wind", 2035),
        ("max-capac_H2_El_2040", "capac_H2_El", 2040),
        ("max-capac_wind", "capac_wind", None),
        ("min-inequality_wind_capita_R0.01", "inequality_wind_capita", None),
    ],
)
def test_the_horizon_is_the_last_tag_of_a_name(objective, feature, horizon):
    assert parse_feature(objective) == feature
    assert parse_horizon(objective) == horizon
    assert parse_measure(objective) == ""


def test_a_range_is_no_horizon():
    objective = "min-inequality_wind_capita_R2035"
    assert parse_range(objective) == 2035.0
    assert parse_horizon(objective) is None


def test_the_wildcard_carries_the_horizon_beside_the_slack():
    assert parse_mga_wildcard("_max-capac_wind_2035_0.05") == (
        "max-capac_wind_2035",
        "0.05",
    )
