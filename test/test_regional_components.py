# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/regional/components.py, which country and region an asset belongs to.
"""

import pypsa
import pytest

from scripts.regional.components import country_grouper, location_grouper


@pytest.fixture
def network() -> pypsa.Network:
    """Two countries, a connector each way and a link off an EU-wide bus."""
    n = pypsa.Network()
    n.add(
        "Bus",
        ["DE0 0", "FR0 0", "EU oil"],
        carrier=["AC", "AC", "oil"],
        country=["DE", "FR", ""],
        location=["DE0 0", "FR0 0", ""],
    )
    n.add("Line", "DE0 0-FR0 0", bus0="DE0 0", bus1="FR0 0", s_nom=1.0, x=0.1)
    n.add("Link", "FR0 0-DE0 0 DC", bus0="FR0 0", bus1="DE0 0", p_nom=1.0)
    n.add("Link", "FR0 0-DE0 0 DC-reversed", bus0="DE0 0", bus1="FR0 0", p_nom=1.0)
    n.add("Link", "DE0 0 oil boiler", bus0="EU oil", bus1="DE0 0", p_nom=1.0)
    n.add("Generator", ["DE0 0 solar", "FR0 0 solar"], bus=["DE0 0", "FR0 0"])
    return n


def test_a_component_belongs_to_the_country_of_its_first_port(network):
    assert country_grouper(network, "Line").to_dict() == {"DE0 0-FR0 0": "DE"}
    assert country_grouper(network, "Link").to_dict() == {
        "FR0 0-DE0 0 DC": "FR",
        "FR0 0-DE0 0 DC-reversed": "FR",
        "DE0 0 oil boiler": "DE",
    }
    assert location_grouper(network, "Link")["FR0 0-DE0 0 DC-reversed"] == "FR0 0"


def test_a_connector_touching_the_study_country_belongs_to_it(network):
    network.meta["focus_country"] = "DE"
    assert country_grouper(network, "Line").to_dict() == {"DE0 0-FR0 0": "DE"}
    assert country_grouper(network, "Link").to_dict() == {
        "FR0 0-DE0 0 DC": "DE",
        "FR0 0-DE0 0 DC-reversed": "DE",
        "DE0 0 oil boiler": "DE",
    }
    assert location_grouper(network, "Link").to_dict() == {
        "FR0 0-DE0 0 DC": "DE0 0",
        "FR0 0-DE0 0 DC-reversed": "DE0 0",
        "DE0 0 oil boiler": "DE0 0",
    }
    assert country_grouper(network, "Generator").to_dict() == {
        "DE0 0 solar": "DE",
        "FR0 0 solar": "FR",
    }


def test_a_class_the_network_holds_none_of_is_empty(network):
    network.meta["focus_country"] = "DE"
    assert country_grouper(network, "Transformer").empty
