# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/features/capex.py, what the fleet of a technology costs.
"""

import pypsa
import pytest

from scripts.mga.features.capex import priced_technologies, technology_capex

CONFIG: dict = {
    "capac_pv": {"weights": {"static": {"Generator": {"p_nom": {"solar": 1}}}}},
    "capex_pv": {"capex": {"solar": 1, "solar rooftop": 1}},
    "capex_wind_on": {"capex": {"onwind": 1}},
    "cost": None,
}


@pytest.fixture
def network() -> pypsa.Network:
    """Two countries, one of everything, solved by hand, one solar inherited."""
    n = pypsa.Network()
    n.add("Bus", ["DE0", "FR0"], country=["DE", "FR"])
    n.add("Carrier", ["solar", "solar rooftop", "onwind"])
    n.add(
        "Generator",
        ["DE solar", "DE rooftop", "DE onwind", "FR solar", "DE solar-2020"],
        bus=["DE0", "DE0", "DE0", "FR0", "DE0"],
        carrier=["solar", "solar rooftop", "onwind", "solar", "solar"],
        p_nom=[100.0, 0.0, 50.0, 0.0, 40.0],
        p_nom_extendable=[True, True, True, True, False],
        capital_cost=[10.0, 20.0, 30.0, 10.0, 10.0],
    )
    n.generators["p_nom_opt"] = [300.0, 10.0, 150.0, 70.0, 40.0]

    return n


def test_priced_technologies_names_what_the_config_prices():
    assert priced_technologies(CONFIG) == {
        "capex_pv": {"solar": 1, "solar rooftop": 1},
        "capex_wind_on": {"onwind": 1},
    }


def test_priced_technologies_of_nothing_is_nothing():
    assert priced_technologies({}) == {}
    assert priced_technologies(None) == {}


def test_technology_capex_prices_what_stands(network):
    measured = technology_capex(network, priced_technologies(CONFIG))

    # DE solar stands at 300 for 10, the rooftop at 10 for 20 and the inherited solar
    # at 40 for 10, built by the horizon or not; FR solar stands at 70 for 10
    assert measured["capex_pv"]["DE"] == pytest.approx(300 * 10 + 10 * 20 + 40 * 10)
    assert measured["capex_pv"]["FR"] == pytest.approx(70 * 10)
    # Onshore wind stands at 150 for 30 and sits in DE alone
    assert measured["capex_wind_on"]["DE"] == pytest.approx(150 * 30)
    assert measured["capex_wind_on"].get("FR", 0.0) == pytest.approx(0.0)


def test_technology_capex_leaves_out_what_it_does_not_name(network):
    measured = technology_capex(network, {"capex_pv": {"solar": 1}})

    assert measured["capex_pv"]["DE"] == pytest.approx(300 * 10 + 40 * 10)


def test_technology_capex_weights_a_carrier_the_way_the_config_does(network):
    measured = technology_capex(network, {"capex_pv": {"solar": 0.5}})

    assert measured["capex_pv"]["DE"] == pytest.approx(0.5 * (300 * 10 + 40 * 10))
