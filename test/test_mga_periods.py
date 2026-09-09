# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/periods.py, reading a perfect foresight network as one pathway.
"""

import linopy
import pandas as pd
import pypsa
import pytest

from scripts.mga.periods import (
    CUMULATIVE,
    sum_expression_over_periods,
    sum_over_periods,
    unweigh_periods,
    weigh_snapshots,
)


@pytest.fixture
def network() -> pypsa.Network:
    """Two periods of two hours, the second discounted by half and twice as long."""
    n = pypsa.Network()
    n.set_snapshots(
        pd.MultiIndex.from_product(
            [[2030, 2040], pd.date_range("2030-01-01", periods=2, freq="h")],
            names=["period", "timestep"],
        )
    )
    n.set_investment_periods([2030, 2040])
    n.investment_period_weightings["objective"] = [1.0, 0.5]
    n.investment_period_weightings["years"] = [5, 10]
    n.snapshot_weightings.loc[:, :] = 3.0

    return n


def statistic() -> pd.DataFrame:
    return pd.DataFrame(
        {2030: [10.0, 20.0], 2040: [1.0, 2.0]}, index=["DE", "FR"]
    ).rename_axis(columns="period")


def test_a_statistic_is_summed_as_it_stands(network):
    assert sum_over_periods(statistic(), network).to_dict() == {"DE": 11.0, "FR": 22.0}
    assert unweigh_periods(statistic(), network)[2040].to_dict() == {
        "DE": 2.0,
        "FR": 4.0,
    }
    single = pd.Series({"DE": 1.0})
    assert sum_over_periods(single, network) is single


def test_a_statistic_over_anything_else_is_refused(network):
    with pytest.raises(ValueError, match="carrier"):
        sum_over_periods(statistic().rename_axis(columns="carrier"), network)


def test_an_expression_is_summed_under_the_weights_it_is_asked_for(network):
    m = linopy.Model()
    x = m.add_variables(
        lower=0, coords=[pd.Index([2030, 2040], name="period")], name="x"
    )
    money = sum_expression_over_periods(1.0 * x + 1.0, network)
    energy = sum_expression_over_periods(1.0 * x, network, CUMULATIVE)

    assert money.coeffs.to_numpy().ravel().tolist() == pytest.approx([1.0, 0.5])
    assert float(money.const) == pytest.approx(1.5)
    assert energy.coeffs.to_numpy().ravel().tolist() == pytest.approx([5.0, 10.0])
    assert sum_expression_over_periods(1.0 * x, pypsa.Network()) is not None


def test_a_snapshot_is_weighed_with_its_period(network):
    weights = weigh_snapshots(network)
    assert weights.to_list() == pytest.approx([15.0, 15.0, 30.0, 30.0])
    single = pypsa.Network()
    single.set_snapshots(["a", "b"])
    assert weigh_snapshots(single).to_list() == [1.0, 1.0]
