# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for the CO2 budget rows of scripts/regional/co2.py and `add_co2limit`.
"""

import pandas as pd
import pytest

from scripts.prepare_sector_network import add_co2limit
from scripts.regional.co2 import (
    FOREIGN_CO2_LIMIT,
    NATIONAL_CO2_LIMIT,
    add_national_co2_limits,
    national_co2_limit_name,
)
from test.mga_networks import two_countries

ELECTRICITY_ONLY = {
    "transport": False,
    "heating": False,
    "industry": False,
    "agriculture": False,
}


def emitted(n) -> pd.Series:
    """Tonnes each turbine put into the atmosphere."""
    return -n.links_t.p2.mul(n.snapshot_weightings.generators, axis=0).sum()


def shared_budget(constant: float):
    """
    France holds a budget of its own, Germany falls into the shared one. Germany has
    to burn gas in the hour its wind is out, 30 t after what the line brings in.
    """
    n = two_countries()
    n.add(
        "GlobalConstraint",
        [national_co2_limit_name("FR"), national_co2_limit_name(FOREIGN_CO2_LIMIT)],
        type=NATIONAL_CO2_LIMIT,
        sense="<=",
        constant=[100.0, constant],
    )
    n.optimize.create_model()
    add_national_co2_limits(n)
    assert "GlobalConstraint-co2_limit-foreign" in n.model.constraints
    return n


def test_the_country_without_a_budget_is_held_by_the_shared_one():
    n = shared_budget(30.0)
    status, condition = n.optimize.solve_model(solver_name="highs")
    assert (status, condition) == ("ok", "optimal")
    tonnes = emitted(n)
    assert tonnes["DE0 0 OCGT"] == pytest.approx(30.0, abs=1e-3)
    assert tonnes["FR0 0 OCGT"] == pytest.approx(0.0, abs=1e-3)


def test_the_shared_budget_binds_below_what_the_country_must_emit():
    n = shared_budget(29.0)
    status, _ = n.optimize.solve_model(solver_name="highs")
    assert status != "ok"


def test_the_focus_country_keeps_its_own_budget(tmp_path):
    totals = tmp_path / "co2_totals.csv"
    pd.DataFrame({"electricity": [300.0, 50.0, 70.0]}, index=["DE", "FR", "ES"]).to_csv(
        totals
    )
    n = two_countries()
    add_co2limit(
        n,
        ELECTRICITY_ONLY,
        totals,
        ["DE", "FR", "ES"],
        1.0,
        0.5,
        co2_constraint="focus",
        focus_country="DE",
    )
    rows = n.global_constraints
    assert set(rows.index) == {"co2_limit-DE", "co2_limit-foreign"}
    assert (rows.type == NATIONAL_CO2_LIMIT).all()
    assert rows.at["co2_limit-DE", "constant"] == pytest.approx(0.5 * 300e6)
    assert rows.at["co2_limit-foreign", "constant"] == pytest.approx(0.5 * 120e6)
