# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/prepare_perfect_foresight.py.
"""

import pypsa
import pytest

from scripts.prepare_perfect_foresight import apply_phase_outs

HORIZONS = [2030, 2040, 2050]

PHASE_OUTS = [
    {"carriers": ["coal", "lignite"], "countries": ["DE"], "year": 2038},
    {"carriers": ["nuclear"], "countries": ["DE"], "year": 2022},
]


@pytest.fixture
def network() -> pypsa.Network:
    """A German and a French fleet, plants as links and as generators."""
    n = pypsa.Network()
    n.add("Bus", ["DE0 0", "FR0 0", "EU coal"])
    n.add(
        "Link",
        [
            "DE0 0 coal-2000",
            "DE0 0 lignite-2010",
            "DE0 0 nuclear-1990",
            "FR0 0 coal-2000",
        ],
        bus0="EU coal",
        bus1=["DE0 0", "DE0 0", "DE0 0", "FR0 0"],
        carrier=["coal", "lignite", "nuclear", "coal"],
        build_year=[2000, 2010, 1990, 2000],
        lifetime=[50.0, 20.0, 60.0, 50.0],
    )
    n.add(
        "Generator",
        ["DE0 0 coal-2000", "DE0 0 onwind-2030"],
        bus="DE0 0",
        carrier=["coal", "onwind"],
        build_year=[2000, 2030],
        lifetime=[50.0, 30.0],
    )
    return n


def test_lifetime_is_capped_to_the_phase_out(network):
    apply_phase_outs(network, PHASE_OUTS, HORIZONS)

    assert network.links.at["DE0 0 coal-2000", "lifetime"] == 38.0
    assert network.generators.at["DE0 0 coal-2000", "lifetime"] == 38.0


def test_assets_retiring_earlier_keep_their_lifetime(network):
    apply_phase_outs(network, PHASE_OUTS, HORIZONS)

    assert network.links.at["DE0 0 lignite-2010", "lifetime"] == 20.0


def test_other_countries_and_carriers_are_untouched(network):
    apply_phase_outs(network, PHASE_OUTS, HORIZONS)

    assert network.links.at["FR0 0 coal-2000", "lifetime"] == 50.0
    assert network.generators.at["DE0 0 onwind-2030", "lifetime"] == 30.0


def test_assets_retired_before_the_first_horizon_are_removed(network):
    apply_phase_outs(network, PHASE_OUTS, HORIZONS)

    assert "DE0 0 nuclear-1990" not in network.links.index


def test_no_rules_change_nothing(network):
    links = network.links.copy()

    apply_phase_outs(network, [], HORIZONS)

    assert network.links.equals(links)
