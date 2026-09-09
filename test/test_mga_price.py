# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/features/price.py, what electricity costs the country.
"""

import pypsa
import pytest

from scripts.mga.features.price import price_features, transmission_bus
from test.mga_networks import solved_two_countries


def test_the_transmission_bus_is_the_one_feeding_the_grid():
    n = pypsa.Network()
    n.add(
        "Bus",
        ["DE0 0", "DE0 0 low voltage", "DE0 0 H2"],
        carrier=["AC", "low voltage", "H2"],
    )
    n.add(
        "Link",
        "DE0 0 electricity distribution grid",
        bus0="DE0 0",
        bus1="DE0 0 low voltage",
        carrier="electricity distribution grid",
    )

    assert transmission_bus(n).to_dict() == {
        "DE0 0": "DE0 0",
        "DE0 0 low voltage": "DE0 0",
    }


def test_the_price_is_what_the_loads_pay_per_megawatt_hour():
    n = solved_two_countries()
    features = price_features(n)

    demand = n.loads_t.p
    paid = demand * n.buses_t.marginal_price[n.loads["bus"]].to_numpy()
    assert features["electricity_price"]["DE"] == pytest.approx(
        paid["DE0 0 load"].sum() / demand["DE0 0 load"].sum()
    )
    assert features["electricity_price"]["total"] == pytest.approx(
        paid.to_numpy().sum() / demand.to_numpy().sum()
    )
    # No distribution grid, so both layers price alike
    assert features["electricity_price_transmission"]["DE"] == pytest.approx(
        features["electricity_price"]["DE"]
    )
    # Germany imports in every hour, France never
    assert features["electricity_import_share"].to_dict() == pytest.approx(
        {"DE": 1.0, "FR": 0.0, "total": float("nan")}, nan_ok=True
    )
