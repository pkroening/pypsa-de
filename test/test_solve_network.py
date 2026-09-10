# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Tests of the constraints `solve_network` adds.
"""

import pandas as pd
import pypsa
import pytest

from scripts.solve_network import add_transmission_extension_limit


def corridor_pathway() -> pypsa.Network:
    """
    A load fed from a cheap neighbour over a corridor of 1 GW that may grow by 2 GW,
    as one DC vintage per period, each bounded by the extension on its own. Every
    period wants the whole 5 GW of the load carried over.
    """
    n = pypsa.Network()
    snapshots = pd.date_range("2030-01-01", periods=2, freq="h")
    n.set_snapshots(
        pd.MultiIndex.from_product([[2030, 2040], snapshots], names=["period", ""])
    )
    n.investment_periods = [2030, 2040]
    n.add("Carrier", ["AC", "DC", "cheap", "dear"])
    n.add("Bus", ["A", "B"], carrier="AC")
    n.add("Load", "B", bus="B", p_set=5000)
    n.add("Generator", "cheap", bus="A", carrier="cheap", p_nom=10000, marginal_cost=1)
    n.add("Generator", "dear", bus="B", carrier="dear", p_nom=10000, marginal_cost=100)
    n.add("Line", "corridor", bus0="A", bus1="B", s_nom=1000, x=0.1, r=0.01)
    n.add(
        "Link",
        ["corridor-2030", "corridor-2040"],
        bus0="A",
        bus1="B",
        carrier="DC",
        p_nom_extendable=True,
        p_nom_max=2000,
        build_year=[2030, 2040],
        lifetime=100,
        capital_cost=1,
    )
    return n


def solve(n: pypsa.Network, limited: bool) -> pd.Series:
    n.optimize.create_model(multi_investment_periods=True)
    if limited:
        add_transmission_extension_limit(n)
    status, _ = n.optimize.solve_model(solver_name="highs")
    assert status == "ok"
    return n.links.p_nom_opt


def test_vintages_stack_without_the_limit():
    n = corridor_pathway()
    p_nom = solve(n, limited=False)
    assert p_nom["corridor-2030"] == pytest.approx(2000)
    assert p_nom["corridor-2040"] == pytest.approx(2000)


def test_vintages_share_the_extension():
    n = corridor_pathway()
    p_nom = solve(n, limited=True)
    assert p_nom.sum() == pytest.approx(2000)
    assert p_nom["corridor-2030"] == pytest.approx(2000)
    assert "Link-corridor-extension" in n.model.constraints


def test_unbounded_corridor_is_left_alone():
    n = corridor_pathway()
    n.links.p_nom_max = float("inf")
    n.optimize.create_model(multi_investment_periods=True)
    add_transmission_extension_limit(n)
    assert "Link-corridor-extension" not in n.model.constraints
