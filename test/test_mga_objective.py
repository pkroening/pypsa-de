# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/objective.py on the toy of `mga_networks`, solved with Gurobi's
barrier without crossover the way the study is: the whisper of cost, and how a run is
annotated for the reading of its multiplier.
"""

import numpy as np
import pypsa
import pytest

from scripts.mga.foreign import fix_foreign_countries
from scripts.mga.nearoptimal import (
    COST_OBJECTIVE,
    COST_WEIGHT,
    NEAR_COST_OPTIMALITY,
    OBJECTIVE_SCALE,
    annotate_cost_row,
    near_optimal_mu,
    set_mga_constraints,
    unscale_constraint_duals,
)
from scripts.mga.objective import regularise_with_cost, set_mga_objective
from scripts.regional.components import country_grouper
from test.mga_networks import two_countries

FACTOR: float = 1e-3
TOLERANCE: float = 1e-6
BARRIER: dict = dict(
    solver_name="gurobi", method=2, crossover=0, BarConvTol=1e-4, OutputFlag=0
)


@pytest.fixture(scope="module")
def optimum(tmp_path_factory) -> str:
    n = two_countries()
    n.optimize(**BARRIER)
    path = str(tmp_path_factory.mktemp("optimum") / "optimum.nc")
    n.export_to_netcdf(path)

    return path


def held_near_optimum(path: str, store: bool = False) -> pypsa.Network:
    """Germany free within a tenth of its cost, France fixed to the optimum."""
    n = two_countries()
    if store:
        # Priced at a thousandth per MWh, under what a solver resolves a reduced cost at
        n.add("Carrier", "battery")
        n.add(
            "Store",
            "DE0 0 battery",
            bus="DE0 0",
            carrier="battery",
            e_nom_extendable=True,
            e_nom_max=1e7,
            capital_cost=1e-3,
        )
    fix_foreign_countries(n, path, "DE")
    n.optimize.create_model()
    set_mga_constraints(n, path, "DE", 0.1, 0.05, FACTOR)

    return n


def solve(n: pypsa.Network) -> None:
    status, condition = n.optimize.solve_model(**BARRIER)
    assert (status, condition) == ("ok", "optimal")
    unscale_constraint_duals(n, FACTOR)


def german_cost(n: pypsa.Network) -> float:
    stats = dict(groupby=country_grouper, aggregate_across_components=True)
    capex, opex = n.statistics.capex(**stats), n.statistics.opex(**stats)

    return float(capex.add(opex, fill_value=0.0)["DE"])


def variables_of(n: pypsa.Network) -> set[str]:
    """The variables the objective puts a coefficient on."""
    labels = np.unique(n.model.objective.expression.vars.values)

    return {n.model.variables.get_name_by_label(int(v)) for v in labels if v != -1}


def test_a_store_is_priced_however_small_its_term(optimum):
    """
    Minimising the German turbine, the store standing in for it is bought by the MWh
    rather than parked wherever the budget allows: its weighted term is a fifth of the
    tolerance and carried all the same. Left unpriced, the barrier method leaves it
    mid-range.
    """
    runs = {}
    for whisper in (None, 0.01):
        n = held_near_optimum(optimum, store=True)
        n.model.objective = 1.0 * n.model["Link-p_nom"].sel(name="DE0 0 OCGT")
        weight = regularise_with_cost(n, whisper, TOLERANCE)
        annotate_cost_row(
            n,
            TOLERANCE,
            FACTOR,
            {COST_WEIGHT: weight, COST_OBJECTIVE: 0.0, OBJECTIVE_SCALE: 1.0},
        )
        solve(n)
        runs[whisper] = n
    free, priced = runs[None], runs[0.01]

    for n in runs.values():
        assert n.links.at["DE0 0 OCGT", "p_nom_opt"] == pytest.approx(0.0, abs=1e-3)
    assert free.stores.at["DE0 0 battery", "e_nom_opt"] > 1e5
    # Enough to cover the windless hour beside the line, and nothing more
    assert priced.stores.at["DE0 0 battery", "e_nom_opt"] < 200.0
    bound = priced.global_constraints.at[f"{NEAR_COST_OPTIMALITY}_DE", "constant"]
    assert german_cost(priced) < 0.5 * bound
    # Held by nothing the budget pays for, the run has no rate to read
    assert np.isnan(near_optimal_mu(priced))


@pytest.mark.parametrize(
    "alternative_objective", ["min-capex", "min-opex", "min-co2_emissions"]
)
def test_a_cost_or_emission_objective_carries_the_whisper(
    optimum, alternative_objective
):
    n = held_near_optimum(optimum)
    annotations = set_mga_objective(
        n, {}, alternative_objective, "DE", regularisation=0.01, tolerance=TOLERANCE
    )

    assert annotations[COST_WEIGHT] > 0
    assert annotations[COST_OBJECTIVE] == 0.0
    assert annotations[OBJECTIVE_SCALE] == 1.0
    # Both layers of the cost are priced, the dispatch of the neighbour among them
    assert {"Generator-p", "Generator-p_nom", "Link-p_nom"} <= variables_of(n)


def test_a_capex_objective_is_read_on_the_operating_layer(optimum):
    """
    Germany trades wind for gas until the budget binds; the rate is the weight plus the
    multiplier of the row, the layer the objective names counted no further.
    """
    n = held_near_optimum(optimum)
    annotations = set_mga_objective(
        n, {}, "min-capex", "DE", regularisation=0.01, tolerance=TOLERANCE
    )
    annotate_cost_row(n, TOLERANCE, FACTOR, annotations)
    solve(n)

    rows = n.global_constraints
    bound = rows.at[f"{NEAR_COST_OPTIMALITY}_DE", "constant"]
    assert german_cost(n) == pytest.approx(bound, rel=1e-4)
    mu = -rows.at[f"{NEAR_COST_OPTIMALITY}_DE", "mu"]
    assert mu > annotations[COST_WEIGHT]
    assert near_optimal_mu(n) == pytest.approx(mu + annotations[COST_WEIGHT])
