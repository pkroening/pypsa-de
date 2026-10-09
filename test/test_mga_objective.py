# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/objective.py on the toy of `mga_networks`, solved with Gurobi's
barrier without crossover the way the study is: the whisper of cost, and how a run is
annotated for the reading of its multiplier.
"""

import numpy as np
import pandas as pd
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
from test.mga_networks import two_countries, two_countries_pathway

FACTOR: float = 1e-3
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


def with_two_german_regions(n: pypsa.Network) -> pypsa.Network:
    """
    A second German region carrying no load, so the cost optimum still covers the
    demand, with wind already standing in both so the shares are on a magnitude, see
    `dispersion_scale`.
    """
    n.add("Bus", "DE0 1", carrier="AC", country="DE", location="DE0 1")
    n.add(
        "Generator",
        ["DE0 0 wind built", "DE0 1 wind built"],
        bus=["DE0 0", "DE0 1"],
        carrier="wind",
        p_nom=[10.0, 5.0],
    )
    n.add(
        "Generator",
        "DE0 1 wind",
        bus="DE0 1",
        carrier="wind",
        p_nom_extendable=True,
        capital_cost=20.0,
        p_nom_max=1e3,
    )
    # A share is measured against the potential its region hosts, see `inequality_shares`
    n.generators.loc["DE0 0 wind", "p_nom_max"] = 1e3
    n.add(
        "Line",
        "DE0 0-DE0 1",
        bus0="DE0 0",
        bus1="DE0 1",
        carrier="AC",
        s_nom=100.0,
        x=0.1,
        r=0.01,
    )

    return n


@pytest.fixture(scope="module")
def optimum_regions(tmp_path_factory) -> str:
    n = with_two_german_regions(two_countries())
    n.optimize(**BARRIER)
    path = str(tmp_path_factory.mktemp("optimum_regions") / "optimum.nc")
    n.export_to_netcdf(path)

    return path


def held_near_optimum(
    path: str, store: bool = False, regions: bool = False
) -> pypsa.Network:
    """Germany free within a tenth of its cost, France fixed to the optimum."""
    n = two_countries()
    if regions:
        with_two_german_regions(n)
    if store:
        # Priced at a thousandth per MWh, orders of magnitude under every other cost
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
    rather than parked wherever the budget allows: its weighted term is of the order of
    1e-7 and carried all the same. Left unpriced, the barrier method leaves it
    mid-range.
    """
    runs = {}
    for whisper in (None, 0.01):
        n = held_near_optimum(optimum, store=True)
        n.model.objective = 1.0 * n.model["Link-p_nom"].sel(name="DE0 0 OCGT")
        weight = regularise_with_cost(n, whisper)
        annotate_cost_row(
            n, {COST_WEIGHT: weight, COST_OBJECTIVE: 0.0, OBJECTIVE_SCALE: 1.0}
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


WIND_CAPACITY: dict = {"static": {"Generator": {"p_nom": {"wind": 1.0}}}}
WIND_OUTPUT: dict = {"dynamic": {"Generator": {"p": {"wind": 1.0}}}}


@pytest.mark.parametrize(
    "alternative_objective, weights_config",
    [
        ("min-capex", {}),
        ("min-opex", {}),
        ("min-co2_emissions", {}),
        ("max-output_wind", WIND_OUTPUT),
    ],
)
def test_an_objective_pricing_the_dispatch_carries_no_whisper(
    optimum, alternative_objective, weights_config
):
    """Only an objective flat at its optimum is given one, see `set_mga_objective`."""
    n = held_near_optimum(optimum)
    annotations = set_mga_objective(
        n, weights_config, alternative_objective, "DE", regularisation=0.01
    )

    assert annotations[COST_WEIGHT] == 0.0
    assert annotations[COST_OBJECTIVE] == 0.0
    assert annotations[OBJECTIVE_SCALE] == 1.0


@pytest.mark.parametrize("alternative_objective", ["min-capac_wind", "max-capac_wind"])
def test_a_capacity_objective_carries_the_whisper(optimum, alternative_objective):
    """Flat over every column but the capacities it names, see `regularise_with_cost`."""
    n = held_near_optimum(optimum)
    annotations = set_mga_objective(
        n, WIND_CAPACITY, alternative_objective, "DE", regularisation=0.01
    )

    assert annotations[COST_WEIGHT] > 0
    assert annotations[COST_OBJECTIVE] == 0.0
    assert annotations[OBJECTIVE_SCALE] == 1.0


def test_an_inequality_objective_carries_the_whisper(optimum_regions):
    """
    Flat at its optimum, so the whisper picks among the designs spreading the quantity
    equally rather than trading its feature for cost.
    """
    n = held_near_optimum(optimum_regions, regions=True)
    annotations = set_mga_objective(
        n,
        {"static": {"Generator": {"p_nom": {"wind": 1.0}}}},
        "min-inequality_wind_capita_quadratic",
        "DE",
        pd.Series({"DE0 0": 1.0, "DE0 1": 1.0}),
        regularisation=0.01,
    )

    assert annotations[COST_WEIGHT] > 0
    assert annotations[COST_OBJECTIVE] == 0.0
    assert annotations[OBJECTIVE_SCALE] > 0


def test_a_capex_objective_is_read_on_the_operating_layer(optimum):
    """
    Germany trades wind for gas until the budget binds; the rate is the weight plus the
    multiplier of the row, the layer the objective names counted no further.
    """
    n = held_near_optimum(optimum)
    annotations = set_mga_objective(n, {}, "min-capex", "DE", regularisation=0.01)
    annotate_cost_row(n, annotations)
    solve(n)

    rows = n.global_constraints
    bound = rows.at[f"{NEAR_COST_OPTIMALITY}_DE", "constant"]
    assert german_cost(n) == pytest.approx(bound, rel=1e-4)
    mu = -rows.at[f"{NEAR_COST_OPTIMALITY}_DE", "mu"]
    assert mu > annotations[COST_WEIGHT]
    assert near_optimal_mu(n) == pytest.approx(mu + annotations[COST_WEIGHT])


@pytest.mark.parametrize(
    "alternative_objective, weights_config",
    [
        ("min-capex_2030", {}),
        ("min-co2_emissions_2030", {}),
        ("min-imports_PE_net_carrier_2030", {}),
        ("max-output_wind_2030", WIND_OUTPUT),
        ("min-inequality_wind_capita_quadratic_2030", WIND_CAPACITY),
    ],
)
def test_a_horizon_is_counted_by_a_capacity_objective_alone(
    alternative_objective, weights_config
):
    with pytest.raises(ValueError, match="names a horizon"):
        set_mga_objective(two_countries(), weights_config, alternative_objective, "DE")


def test_a_capacity_objective_counts_the_expansion_up_to_its_horizon():
    """`max-capac_wind_2030` puts no coefficient on the vintage of 2040."""
    n = two_countries_pathway()
    n.generators.loc["DE0 0 wind", ["build_year", "lifetime"]] = [2030, 30]
    n.add(
        "Generator",
        "DE0 0 wind-2040",
        bus="DE0 0",
        carrier="wind",
        p_nom_extendable=True,
        capital_cost=20.0,
        build_year=2040,
        lifetime=30,
    )
    n.optimize.create_model(multi_investment_periods=True)
    set_mga_objective(n, WIND_CAPACITY, "max-capac_wind_2030", "DE")

    p_nom = n.model["Generator-p_nom"]
    priced = set(np.unique(n.model.objective.expression.vars.values))
    assert int(p_nom.sel(name="DE0 0 wind").labels) in priced
    assert int(p_nom.sel(name="DE0 0 wind-2040").labels) not in priced
