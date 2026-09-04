# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/features/investment.py, what a technology costs to expand.
"""

import pypsa
import pytest

from scripts.mga.features.investment import (
    priced_technologies,
    technology_investments,
)

CONFIG: dict = {
    "capac_pv": {"weights": {"static": {"Generator": {"p_nom": {"solar": 1}}}}},
    "invest_pv": {"investment": {"solar": 1, "solar rooftop": 1}},
    "invest_wind_on": {"investment": {"onwind": 1}},
    "cost": None,
}


@pytest.fixture
def network() -> pypsa.Network:
    """Two countries, one of everything, solved by hand."""
    n = pypsa.Network()
    n.add("Bus", ["DE0", "FR0"], country=["DE", "FR"])
    n.add("Carrier", ["solar", "solar rooftop", "onwind"])
    n.add(
        "Generator",
        ["DE solar", "DE rooftop", "DE onwind", "FR solar"],
        bus=["DE0", "DE0", "DE0", "FR0"],
        carrier=["solar", "solar rooftop", "onwind", "solar"],
        p_nom=[100.0, 0.0, 50.0, 0.0],
        p_nom_extendable=True,
        capital_cost=[10.0, 20.0, 30.0, 10.0],
    )
    n.generators["p_nom_opt"] = [300.0, 10.0, 150.0, 70.0]

    return n


def test_priced_technologies_names_what_the_config_prices():
    assert priced_technologies(CONFIG) == {
        "invest_pv": {"solar": 1, "solar rooftop": 1},
        "invest_wind_on": {"onwind": 1},
    }


def test_priced_technologies_of_nothing_is_nothing():
    assert priced_technologies({}) == {}
    assert priced_technologies(None) == {}


def test_technology_investments_prices_what_the_horizon_expands(network):
    measured = technology_investments(network, priced_technologies(CONFIG))

    # DE solar gains 200 at 10, the rooftop 10 at 20; FR solar gains 70 at 10
    assert measured["invest_pv"]["DE"] == pytest.approx(200 * 10 + 10 * 20)
    assert measured["invest_pv"]["FR"] == pytest.approx(70 * 10)
    # Onshore wind gains 100 at 30 and sits in DE alone
    assert measured["invest_wind_on"]["DE"] == pytest.approx(100 * 30)
    assert measured["invest_wind_on"].get("FR", 0.0) == pytest.approx(0.0)


def test_technology_investments_leaves_out_what_it_does_not_name(network):
    measured = technology_investments(network, {"invest_pv": {"solar": 1}})

    assert measured["invest_pv"]["DE"] == pytest.approx(200 * 10)


def test_technology_investments_weights_a_carrier_the_way_the_config_does(network):
    measured = technology_investments(network, {"invest_pv": {"solar": 0.5}})

    assert measured["invest_pv"]["DE"] == pytest.approx(0.5 * 200 * 10)
