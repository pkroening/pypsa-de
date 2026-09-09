# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/regional/split.py, cutting values and expressions by country.
"""

import pandas as pd
import pytest

from scripts.regional.split import (
    select_country,
    select_country_balance,
    split_df_by_country,
)


@pytest.fixture
def statistic() -> pd.Series:
    return pd.Series(
        [1.0, 2.0, 3.0],
        index=pd.MultiIndex.from_tuples(
            [("Generator", "DE"), ("Generator", "FR"), ("Link", "DE")],
            names=["component", "country"],
        ),
    )


def test_a_statistic_is_split_into_home_and_abroad(statistic):
    home, foreign = split_df_by_country(statistic, "DE")
    assert home.to_list() == [1.0, 3.0]
    assert foreign.to_list() == [2.0]

    assert select_country(statistic, "DE").index.to_list() == ["Generator", "Link"]
    assert select_country(statistic, None) is statistic


def test_a_balance_keeps_what_no_country_carries_unless_a_country_carries_it():
    balance = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.MultiIndex.from_tuples(
            [("DE", "AC"), ("FR", "AC"), ("", "co2"), ("", "oil")],
            names=["country", "bus_carrier"],
        ),
    )
    balance = pd.concat(
        [
            balance,
            pd.Series(
                [5.0],
                index=pd.MultiIndex.from_tuples(
                    [("DE", "oil")], names=balance.index.names
                ),
            ),
        ]
    )

    # The atmosphere is the network's, the oil pool is spent at home already
    assert select_country_balance(balance, "DE").to_dict() == {
        "AC": 1.0,
        "co2": 3.0,
        "oil": 5.0,
    }
