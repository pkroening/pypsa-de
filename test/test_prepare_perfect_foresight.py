# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/prepare_perfect_foresight.py.
"""

import pypsa
import pytest

from scripts.add_existing_baseyear import add_build_year_to_new_assets
from scripts.prepare_perfect_foresight import adjust_electricity_grid, apply_phase_outs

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


@pytest.fixture
def grid() -> pypsa.Network:
    """One expandable line and three DC links: existing, a project built, one to come."""
    n = pypsa.Network()
    n.add("Bus", ["DE0 0", "DE0 1"])
    n.add(
        "Line",
        "0",
        bus0="DE0 0",
        bus1="DE0 1",
        s_nom=1000.0,
        s_nom_max=3000.0,
        s_nom_extendable=True,
        x=0.1,
        length=100.0,
    )
    n.add(
        "Link",
        ["existing", "built", "planned"],
        bus0="DE0 0",
        bus1="DE0 1",
        carrier="DC",
        p_nom=[500.0, 700.0, 700.0],
        p_nom_min=[500.0, 700.0, 700.0],
        p_nom_extendable=True,
        build_year=[0, 2020, 2040],
    )
    return n


def test_the_line_and_the_existing_dc_link_become_the_vintage_of_the_year(grid):
    adjust_electricity_grid(grid, 2035, HORIZONS)
    add_build_year_to_new_assets(grid, 2035)

    assert grid.lines.empty
    vintage = grid.links.loc[["0-2035", "existing-2035"]]
    assert (vintage.p_nom == 0).all()
    assert (vintage.p_nom_min == 0).all()
    assert (vintage.build_year == 2035).all()
    assert (vintage.lifetime == 100).all()
    assert vintage.p_nom_extendable.all()


def test_a_project_stays_at_its_planned_capacity(grid):
    adjust_electricity_grid(grid, 2035, HORIZONS)
    add_build_year_to_new_assets(grid, 2035)

    projects = grid.links.loc[["built", "planned"]]
    assert list(projects.build_year) == [2020, 2040]
    assert (projects.p_nom == 700.0).all()
    assert not projects.p_nom_extendable.any()


def test_the_base_year_vintage_keeps_its_capacity(grid):
    adjust_electricity_grid(grid, 2025, HORIZONS)
    add_build_year_to_new_assets(grid, 2025)

    assert grid.links.at["0-2025", "p_nom"] == 1000.0
    assert grid.links.at["existing-2025", "p_nom_min"] == 500.0
    assert grid.links.at["built", "p_nom_min"] == 700.0


def test_a_grid_that_is_not_expanded_keeps_its_lines(grid):
    grid.lines["s_nom_extendable"] = False

    adjust_electricity_grid(grid, 2035, HORIZONS)

    assert list(grid.lines.index) == ["0"]
    assert grid.links.p_nom_extendable.all()
