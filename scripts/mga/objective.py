# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
"""
Handing an alternate objective function to the family that builds it.

Every objective goes through the same machinery whatever it is searched along: it
is signed by the sense of the run, carries a whisper of cost so that a degenerate
extreme is broken, and records what the evaluation needs to read it back. Searching
one feature at a time to either extreme follows DeCarolis et al. (2016),
https://doi.org/10.1016/j.envsoft.2015.11.019, and Neumann and Brown (2021),
https://doi.org/10.1016/j.epsr.2020.106690.
"""

import logging

import numpy as np
import pandas as pd
import pypsa

from scripts.mga.features.cost import build_cost_expression
from scripts.mga.features.imports import build_import_objective, measures_imports
from scripts.mga.features.inequality.naming import measures_inequality
from scripts.mga.features.inequality.objective import (
    build_inequality_objective,
    constrain_inequality_range,
)
from scripts.mga.features.weighted import build_weighted_objective
from scripts.mga.naming import parse_feature, parse_measure, parse_optimization_sense
from scripts.mga.nearoptimal import (
    COST_OBJECTIVE,
    COST_WEIGHT,
    OBJECTIVE_SCALE,
)
from scripts.mga.periods import CUMULATIVE, sum_expression_over_periods
from scripts.mga.registry import CO2_OBJECTIVES, COST_OBJECTIVES
from scripts.regional.co2 import build_co2_expression
from scripts.regional.split import split_expression_by_country

logger = logging.getLogger(__name__)


def reduced_cost_tolerance(solving: dict) -> float:
    """
    The reduced cost the solver still tells apart from zero, read off its options; below
    it a coefficient steers nothing. The default is what gurobi comes with,
    `OptimalityTol` being the option this study sets it by.
    """
    options = solving["solver_options"].get(solving["solver"]["options"]) or {}
    for key in (
        "OptimalityTol",
        "dual_feasibility_tolerance",
        "simplex.tolerances.optimality",
    ):
        if key in options:
            return float(options[key])

    return 1e-6


def regularise_with_cost(
    n: pypsa.Network, delta: float | None, tolerance: float, scale: float | None = None
) -> float:
    """
    Break the degeneracy of an alternate objective with a whisper of cost.

    An objective naming a handful of capacities leaves every other variable at zero
    cost, so its optimum is a face rather than a point; a little of the cost of the
    whole network singles out the cheapest design attaining the same feature value. The
    cost is scaled so that its largest coefficient is `delta` times the largest of the
    objective, or times `scale` where the objective hands one in, so the feature is
    given up by that share at most. A term falling under `tolerance`, the reduced cost
    the solver resolves, is dropped rather than carried, and an objective on a scale so
    small that nothing clears it is refused: what steers nothing must not be reported as
    steering.

    The cost and emission objectives are left alone, no more degenerate than the cost
    optimum and read back by `check_objective` as one term. An inequality objective
    hands in its own scale, see `dispersion_scale` and `difference_scale`, its
    coefficients saying nothing about the units of its shares.

    Returns the weight the cost went in with, zero where it was left alone: what the run
    prices cost with of its own accord, which the multiplier of the cost row has to
    stand out against, see `near_optimal_mu`.
    """
    if not delta:
        return 0.0

    objective = n.model.objective.expression
    cost = (
        build_cost_expression(n, "capex").sum() + build_cost_expression(n, "opex").sum()
    ).reset_const()

    if scale is None:
        scale = float(abs(objective.coeffs).max())
    cost_scale = float(abs(cost.coeffs).max())
    if not (scale > 0 and cost_scale > 0):
        raise ValueError(
            "An objective without a coefficient of its own, or a network spending "
            "nothing, leaves no share for the cost to be weighted by."
        )

    weight = delta * scale / cost_scale
    weighted = abs(weight * cost.coeffs.values)
    carried = weighted > 0
    # The solver tells a reduced cost from zero by an amount, not by a share of the
    # objective, so a term has to clear the tolerance itself as well as its share of it
    resolved = np.flatnonzero(carried & (weighted >= max(tolerance, tolerance * scale)))
    if not resolved.size:
        raise ValueError(
            f"Weighted by {weight:.3e}, no cost of the network reaches the reduced cost "
            f"of {tolerance:.3e} the solver tells apart from zero, so there is nothing "
            "left to single out the cheapest design by. An objective changing at "
            f"{scale:.3e} per unit of a decision leaves at most {delta * scale:.3e} on "
            "a cost; normalise it, or leave it unregularised and read its design as one "
            "of the many attaining the same value."
        )

    logger.info(
        f"Regularising the objective with {weight:.3e} of the network cost, on the "
        f"{resolved.size} of {np.count_nonzero(carried)} terms it puts a coefficient "
        "on that the solver resolves."
    )
    n.model.objective = objective + weight * cost.isel(_term=resolved)

    return weight


def set_mga_objective(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    population: pd.Series | None = None,
    regularisation: float | None = None,
    tolerance: float = 1e-6,
    objective_range: float | None = None,
) -> dict[str, float]:
    """
    Set the alternate objective function of a run.

    Costs and emissions come from the expressions the near optimal rows are built from,
    everything else from the carrier weights of the mga config, see
    `build_weighted_objective` and, for what enters the country,
    `build_import_objective`. An inequality objective asks for a quantity to fall evenly
    on the regions, by the measure it names, see `build_inequality_objective`; named
    with a range it minimizes the cost of holding the regions within it instead, see
    `constrain_inequality_range`. All but `co2_emissions_total` measure the country
    alone: the network-wide CO2 limit would let the rest of the model emit what the
    country saves, which `co2_constraint: regional` rules out, and the total rewards the
    neighbours' redispatch too. Under perfect foresight an emission is summed over the
    periods under the years each stands for, the budgets staying per period.

    Parameters
    ----------
    regularisation : float | None
        Share of the objective a whisper of cost is weighted by, see
        `regularise_with_cost`
    tolerance : float
        Reduced cost the solver still tells apart from zero, see
        `reduced_cost_tolerance`
    objective_range : float | None
        Range an inequality feature is held within, named by the objective itself, see
        `parse_range`

    Returns
    -------
    dict[str, float]
        What the cost row of the country is annotated with, see `annotate_cost_row`:
        the weight of the cost, what the objective prices the capital cost of the
        country with itself, and the rate it was normalised by
    """
    sense = parse_optimization_sense(alternative_objective)
    objective = parse_feature(alternative_objective)

    if objective in COST_OBJECTIVES:
        expr = build_cost_expression(n, objective)
    elif objective in CO2_OBJECTIVES:
        expr = sum_expression_over_periods(build_co2_expression(n), n, CUMULATIVE)
    elif measures_inequality(objective) and objective_range is not None:
        if sense < 0:
            raise NotImplementedError(
                "Maximizing the cost under a range on how evenly a quantity is spread "
                "is not what the range is for: the run is named after the cost it "
                "takes to hold the regions together, which is minimized."
            )
        constrain_inequality_range(
            n,
            weights_config,
            alternative_objective,
            country,
            objective_range,
            population,
        )
        # The cost of the country is what is left to optimize, and it is no more
        # degenerate than the cost optimum itself, so no whisper of it is added
        home = [
            split_expression_by_country(build_cost_expression(n, kind), country)[0]
            if country
            else build_cost_expression(n, kind)
            for kind in ("capex", "opex")
        ]
        n.model.objective = sum(expr.sum() for expr in home).reset_const()
        return {COST_WEIGHT: 0.0, COST_OBJECTIVE: 1.0, OBJECTIVE_SCALE: 1.0}
    elif measures_inequality(objective):
        expression, scale = build_inequality_objective(
            n,
            weights_config,
            alternative_objective,
            country,
            sense,
            population,
            parse_measure(alternative_objective),
        )
        # Normalised by the rate it changes at, so that a share of it means the same
        # here as on an objective naming a capacity and the whisper of cost stays above
        # what the solver resolves. A positive constant moves no optimum, and the same
        # one divides every region, so what a region carries relative to the others is
        # untouched
        n.model.objective = expression / scale
        return {
            COST_WEIGHT: regularise_with_cost(n, regularisation, tolerance, 1.0),
            COST_OBJECTIVE: 0.0,
            OBJECTIVE_SCALE: scale,
        }
    else:
        build = (
            build_import_objective
            if measures_imports(alternative_objective)
            else build_weighted_objective
        )
        n.model.objective = build(
            n, weights_config, alternative_objective, country, sense
        )
        return {
            COST_WEIGHT: regularise_with_cost(n, regularisation, tolerance),
            COST_OBJECTIVE: 0.0,
            OBJECTIVE_SCALE: 1.0,
        }

    if country and objective != "co2_emissions_total":
        expr, _ = split_expression_by_country(expr, country)

    # An objective takes no constant, and the capex of what is already built is one
    n.model.objective = expr.sum().reset_const() * sense

    # A capex objective is the capital cost of the country, so it prices it once over
    # on top of the cost row; an opex or an emissions one leaves that cost to the row
    return {
        COST_WEIGHT: 0.0,
        COST_OBJECTIVE: float(objective == "capex"),
        OBJECTIVE_SCALE: 1.0,
    }
