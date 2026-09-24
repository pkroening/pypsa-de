# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/nearoptimal.py, scripts/mga/foreign.py and scripts/regional/co2.py
on one solved network and on its pathway: the rows a run is held by, the neighbours
fixed to the optimum, the national budget, and how the multipliers read back.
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
    near_optimal_mu,
    objective_scale,
    set_mga_constraints,
    unscale_constraint_duals,
)
from scripts.mga.periods import unweigh_periods
from scripts.regional.co2 import (
    NATIONAL_CO2_LIMIT,
    add_national_co2_limits,
    national_co2_limit_name,
)
from scripts.regional.components import country_grouper
from scripts.regional.split import group_expression_by_country
from scripts.split_perfect_foresight import extract_horizon
from test.mga_networks import solved_two_countries, two_countries, two_countries_pathway

FACTOR: float = 1e-3


@pytest.fixture(scope="module")
def optimum(tmp_path_factory) -> tuple[pypsa.Network, str]:
    n = solved_two_countries()
    path = str(tmp_path_factory.mktemp("optimum") / "optimum.nc")
    n.export_to_netcdf(path)

    return n, path


@pytest.fixture(scope="module")
def pathway_optimum(tmp_path_factory) -> tuple[pypsa.Network, str]:
    n = two_countries_pathway()
    n.optimize(solver_name="highs", multi_investment_periods=True)
    path = str(tmp_path_factory.mktemp("optimum") / "pathway.nc")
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
    with pytest.raises(ValueError, match="cost_weight"):
        near_optimal_mu(n)

    annotate_cost_row(n, {COST_WEIGHT: 0.0, COST_OBJECTIVE: 0.0, OBJECTIVE_SCALE: 1.0})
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
    assert near_optimal_mu(n) == pytest.approx(-rows.at[home, "mu"])
    assert near_optimal_mu(n) > 0
    assert objective_scale(n) == 1.0
    assert (
        n.statistics.energy_balance(
            components=["Link"], bus_carrier="co2", groupby=country_grouper
        ).sum()
        <= 40.0 + 1e-6
    )


def test_a_pathway_is_held_per_period(pathway_optimum, tmp_path):
    n_opt, path = pathway_optimum
    n = two_countries_pathway()
    fix_foreign_countries(n, path, "DE")
    n.optimize.create_model(multi_investment_periods=True)
    set_mga_constraints(n, path, "DE", 0.1, 0.05, FACTOR)

    rows = n.global_constraints
    periods = (2030, 2040)
    home = {period: f"{NEAR_COST_OPTIMALITY}_DE-{period}" for period in periods}
    foreign = {period: f"{NEAR_COST_OPTIMALITY}_FR-{period}" for period in periods}
    assert rows.index.to_list() == [*home.values(), *foreign.values()]
    assert (
        rows["type"].to_list()
        == [NEAR_COST_OPTIMALITY] * 2 + [FOREIGN_COST_OPTIMALITY] * 2
    )
    # Every row holds the cost of its period undiscounted; France runs on wind in 2030
    # and burns gas in 2040, so its two rows differ
    stats = dict(groupby=country_grouper, aggregate_across_components=True)
    capex, opex = n_opt.statistics.capex(**stats), n_opt.statistics.opex(**stats)
    cost = capex.add(opex, fill_value=0.0)
    weights = n_opt.investment_period_weightings["objective"]
    assert opex.at["FR", 2030] == 0.0 and opex.at["FR", 2040] > 0.0
    for period in periods:
        assert rows.at[home[period], "investment_period"] == period
        assert rows.at[home[period], "constant"] == pytest.approx(
            1.1 * cost.at["DE", period] / weights[period]
        )
        assert rows.at[foreign[period], "investment_period"] == period
        assert rows.at[foreign[period], "constant"] == pytest.approx(
            1.05 * opex.at["FR", period] / weights[period]
        )

    annotate_cost_row(n, {COST_WEIGHT: 0.0, COST_OBJECTIVE: 0.0, OBJECTIVE_SCALE: 1.0})
    assert rows.loc[list(home.values()), COST_WEIGHT].eq(0.0).all()
    # Burn as much German gas as the budget of either period pays for
    n.model.objective = -n.model["Link-p"].sel(name="DE0 0 OCGT").sum()
    status, condition = n.optimize.solve_model(solver_name="highs")
    assert (status, condition) == ("ok", "optimal")
    unscale_constraint_duals(n, FACTOR)

    capex, opex = n.statistics.capex(**stats), n.statistics.opex(**stats)
    spent = unweigh_periods(capex.add(opex, fill_value=0.0), n)
    run = unweigh_periods(opex, n)
    for period in periods:
        assert spent.at["DE", period] == pytest.approx(
            rows.at[home[period], "constant"]
        )
        assert rows.at[home[period], "mu"] < 0
        assert run.at["FR", period] <= rows.at[foreign[period], "constant"] + 1e-6

    # The split hands a horizon the rows of its period alone, named as a myopic run
    # names them, their multipliers taken out of the money of the pathway
    n.export_to_netcdf(tmp_path / "run.nc")
    horizon = extract_horizon(pypsa.Network(tmp_path / "run.nc"), 2040)
    split = horizon.global_constraints
    assert split.index.to_list() == [
        f"{NEAR_COST_OPTIMALITY}_DE",
        f"{NEAR_COST_OPTIMALITY}_FR",
    ]
    mu = rows.at[home[2040], "mu"] / weights[2040]
    assert split.at[f"{NEAR_COST_OPTIMALITY}_DE", "mu"] == pytest.approx(mu)
    assert near_optimal_mu(horizon) == pytest.approx(-mu)
    with pytest.raises(ValueError, match="split"):
        near_optimal_mu(n)


def test_the_whole_network_is_held_per_period(pathway_optimum):
    n_opt, path = pathway_optimum
    n = two_countries_pathway()
    n.optimize.create_model(multi_investment_periods=True)
    set_mga_constraints(n, path, None, 0.1, 0.05, FACTOR)

    rows = n.global_constraints
    names = {period: f"{NEAR_COST_OPTIMALITY}-{period}" for period in (2030, 2040)}
    assert rows.index.to_list() == list(names.values())
    stats = dict(groupby=country_grouper, aggregate_across_components=True)
    cost = n_opt.statistics.capex(**stats).add(
        n_opt.statistics.opex(**stats), fill_value=0.0
    )
    weights = n_opt.investment_period_weightings["objective"]
    for period, name in names.items():
        assert rows.at[name, "investment_period"] == period
        assert rows.at[name, "constant"] == pytest.approx(
            1.1 * cost[period].sum() / weights[period]
        )
