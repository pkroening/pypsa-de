# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/foreign.py, holding the foreign countries at their cost optimum.
"""

import pandas as pd
import pypsa
import pytest

from scripts.mga.foreign import fix_capacities_with_headroom


@pytest.fixture
def network() -> pypsa.Network:
    """
    Must-run links at their optimum over two periods: one an hour short of its floor,
    one at residue capacity swinging negative, one clear of the floor and one retired
    in the second period.
    """
    n = pypsa.Network()
    n.set_snapshots(
        pd.MultiIndex.from_product(
            [[2030, 2040], pd.date_range("2030-01-01", periods=2, freq="h")],
            names=["period", "timestep"],
        )
    )
    n.set_investment_periods([2030, 2040])
    n.add("Bus", ["a", "b"])
    n.add(
        "Link",
        ["short", "residue", "clear", "retired"],
        bus0="a",
        bus1="b",
        p_nom_extendable=True,
        p_min_pu=0.5,
        build_year=2030,
        lifetime=[100, 100, 100, 5],
    )
    n.links["p_nom_opt"] = [100.0, 1e-4, 100.0, 100.0]
    dispatch = pd.DataFrame(
        {
            "short": [50.0 - 1e-6, 80.0, 60.0, 60.0],
            "residue": [-1e-7, 1e-4, 1e-4, 1e-4],
            "clear": [60.0, 80.0, 60.0, 60.0],
            "retired": [60.0, 60.0, 0.0, 0.0],
        },
        index=n.snapshots,
    )
    n.links_t.p = dispatch
    n.links_t.p0 = dispatch
    return n


def test_a_floor_gives_what_the_fixed_capacity_leaves_uncovered(network):
    fix_capacities_with_headroom(network, atol=1e-6)

    assert network.links["p_nom"].to_dict() == pytest.approx(
        {name: opt + 1e-6 for name, opt in network.links["p_nom_opt"].items()},
        rel=1e-9,
    )
    assert not network.links["p_nom_extendable"].any()
    assert (network.links["p_min_pu"] == 0.5).all()

    floors = network.links_t.p_min_pu
    assert sorted(floors.columns) == ["residue", "short"]
    assert floors["short"].to_list() == pytest.approx(
        [(50.0 - 1e-6) / (100.0 + 1e-6), 0.5, 0.5, 0.5], rel=1e-9
    )
    assert floors["residue"].to_list() == pytest.approx([0.0, 0.5, 0.5, 0.5])

    lower, _ = network.components["Link"].get_bounds_pu("p")
    assert lower.sel(name="short").to_numpy() == pytest.approx(
        floors["short"].to_numpy(), rel=1e-9
    )
    assert (lower.sel(name="retired").to_numpy() == 0.5).all()
