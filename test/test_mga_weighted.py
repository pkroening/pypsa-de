# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/features/weighted.py, the features made of carrier weights.
"""

import pypsa
import pytest

from scripts.mga.features.weighted import objective_weights, weighted_contributions

WEIGHTS = {"static": {"Generator": {"p_nom": {"onwind": 1, "solar": 0.5}}}}


@pytest.fixture
def network() -> pypsa.Network:
    """One country with wind built and standing, solar standing, and wind abroad."""
    n = pypsa.Network()
    n.add("Bus", ["DE0 0", "FR0 0"], country=["DE", "FR"])
    n.add(
        "Generator",
        ["DE0 0 onwind-2030", "DE0 0 onwind", "DE0 0 solar", "FR0 0 onwind-2030"],
        bus=["DE0 0", "DE0 0", "DE0 0", "FR0 0"],
        carrier=["onwind", "onwind", "solar", "onwind"],
        p_nom=[0.0, 5.0, 8.0, 0.0],
        p_nom_extendable=[True, False, False, True],
    )
    n.generators["p_nom_opt"] = [10.0, 5.0, 8.0, 20.0]
    return n


def test_the_objective_moves_what_the_model_decides_on(network):
    weights = objective_weights(network, WEIGHTS, "DE")
    assert weights[("static", "Generator", "p_nom")].to_dict() == {
        "DE0 0 onwind-2030": 1.0
    }


def test_a_capacity_counts_as_it_stands(network):
    weights = objective_weights(network, WEIGHTS, "DE", decisions=False)
    assert weights[("static", "Generator", "p_nom")].to_dict() == {
        "DE0 0 onwind-2030": 1.0,
        "DE0 0 onwind": 1.0,
        "DE0 0 solar": 0.5,
    }

    standing = weighted_contributions(network, WEIGHTS, "capac_wind_on", "DE")
    assert standing.sum() == pytest.approx(10.0 + 5.0 + 4.0)
    decided = weighted_contributions(
        network, WEIGHTS, "capac_wind_on", "DE", decisions=True
    )
    assert decided.sum() == pytest.approx(10.0)
    assert weighted_contributions(network, WEIGHTS, "capac_wind_on", None).sum() == (
        pytest.approx(10.0 + 5.0 + 4.0 + 20.0)
    )
