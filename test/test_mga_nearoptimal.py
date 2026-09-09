# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/nearoptimal.py, scripts/mga/foreign.py and scripts/regional/co2.py
on one solved network: the rows a run is held by, the neighbours fixed to the
optimum, the national budget, and how the multipliers read back.
"""

import pypsa
import pytest

from scripts.mga.features.cost import build_cost_expression
from scripts.mga.foreign import fix_foreign_countries
from scripts.mga.nearoptimal import (
    COST_OBJECTIVE,
    COST_WEIGHT,
    FOREIGN_COST_OPTIMALITY,
    NEAR_COST_OPTIMALITY,
    OBJECTIVE_SCALE,
    annotate_cost_row,
    calculate_slack_myopic,
    near_optimal_country,
    near_optimal_mu,
    objective_scale,
    set_mga_constraints,
    unscale_constraint_duals,
)
from scripts.regional.co2 import (
    NATIONAL_CO2_LIMIT,
    add_national_co2_limits,
    national_co2_limit_name,
)
from scripts.regional.components import country_grouper
from scripts.regional.split import group_expression_by_country
from test.mga_networks import solved_two_countries, two_countries

FACTOR: float = 1e-3


@pytest.fixture(scope="module")
def optimum(tmp_path_factory) -> tuple[pypsa.Network, str]:
    n = solved_two_countries()
    path = str(tmp_path_factory.mktemp("optimum") / "optimum.nc")
    n.export_to_netcdf(path)

    return n, path


def test_the_slack_ramps_from_a_fraction_to_the_full_one():
    horizons = [2030, 2040, 2050]
    assert calculate_slack_myopic(0.1, 0.5, 2030, horizons) == pytest.approx(0.05)
    assert calculate_slack_myopic(0.1, 0.5, 2040, horizons) == pytest.approx(0.075)
    assert calculate_slack_myopic(0.1, 0.5, 2050, horizons) == pytest.approx(0.1)


def test_a_cost_optimal_network_prices_in_currency(optimum):
    n, _ = optimum
    assert near_optimal_mu(n) == 1.0
    assert near_optimal_country(n) is None
    assert objective_scale(n) == 1.0


def test_the_neighbour_is_fixed_to_its_optimum(optimum):
    n_opt, path = optimum
    n = two_countries()
    fix_foreign_countries(n, path, "DE")

    assert n.generators.at["DE0 0 wind", "p_nom_extendable"]
    assert not n.generators.at["FR0 0 wind", "p_nom_extendable"]
    assert n.generators.at["FR0 0 wind", "p_nom"] == pytest.approx(
        n_opt.generators.at["FR0 0 wind", "p_nom_opt"], rel=1e-6
    )
    assert set(n.buses.index) == set(n_opt.buses.index)


def test_the_rows_hold_the_country_near_its_optimum(optimum):
    n_opt, path = optimum
    n = two_countries()
    fix_foreign_countries(n, path, "DE")
    n.add(
        "GlobalConstraint",
        national_co2_limit_name("DE"),
        type=NATIONAL_CO2_LIMIT,
        sense="<=",
        constant=40.0,
    )
    n.optimize.create_model()
    add_national_co2_limits(n)
    set_mga_constraints(n, path, "DE", 0.1, 0.05, FACTOR)

    rows = n.global_constraints
    home, foreign = f"{NEAR_COST_OPTIMALITY}_DE", f"{NEAR_COST_OPTIMALITY}_FR"
    assert rows.at[home, "type"] == NEAR_COST_OPTIMALITY
    assert rows.at[foreign, "type"] == FOREIGN_COST_OPTIMALITY
    stats = dict(groupby=country_grouper, aggregate_across_components=True)
    cost = n_opt.statistics.capex(**stats) + n_opt.statistics.opex(**stats)
    assert rows.at[home, "constant"] == pytest.approx(1.1 * cost["DE"])
    # France runs on wind alone, so the statistics drop its opex and the row is nought
    assert rows.at[foreign, "constant"] == pytest.approx(
        1.05 * n_opt.statistics.opex(**stats).get("FR", 0.0)
    )
    assert "GlobalConstraint-co2_limit-DE" in n.model.constraints
    assert set(group_expression_by_country(build_cost_expression(n, "opex"))) >= {
        "DE",
        "FR",
    }

    # Solved before its reading is written, a row is refused rather than read
    with pytest.raises(ValueError, match="mu_floor"):
        near_optimal_mu(n)

    annotate_cost_row(
        n, 1e-6, FACTOR, {COST_WEIGHT: 0.0, COST_OBJECTIVE: 0.0, OBJECTIVE_SCALE: 1.0}
    )
    # Ask for as much German wind as the budget pays for
    n.model.objective = -n.model["Generator-p_nom"].sel(name="DE0 0 wind")
    status, condition = n.optimize.solve_model(solver_name="highs")
    assert (status, condition) == ("ok", "optimal")
    unscale_constraint_duals(n, FACTOR)

    assert (
        n.generators.at["DE0 0 wind", "p_nom_opt"]
        > n_opt.generators.at["DE0 0 wind", "p_nom_opt"]
    )
    spent = n.statistics.capex(**stats)["DE"] + n.statistics.opex(**stats)["DE"]
    assert spent == pytest.approx(rows.at[home, "constant"], rel=1e-6)
    assert near_optimal_country(n) == "DE"
    assert near_optimal_mu(n) == pytest.approx(-rows.at[home, "mu"])
    assert near_optimal_mu(n) > 0
    assert objective_scale(n) == 1.0
    assert (
        n.statistics.energy_balance(
            components=["Link"], bus_carrier="co2", groupby=country_grouper
        ).sum()
        <= 40.0 + 1e-6
    )
