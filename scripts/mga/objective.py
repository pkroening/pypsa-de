# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
"""
Handing an alternate objective function to the family that builds it.

Every objective goes through the same machinery whatever it is searched along: it
is signed by the sense of the run, records what the evaluation needs to read it
back, and, where it is flat at its optimum, carries a whisper of cost to break the
tie. Searching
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
from scripts.mga.features.weighted import (
    build_weighted_objective,
    on_capacities_alone,
)
from scripts.mga.naming import (
    parse_feature,
    parse_horizon,
    parse_measure,
    parse_optimization_sense,
)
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


def regularise_with_cost(
    n: pypsa.Network, delta: float | None, scale: float | None = None
) -> float:
    """
    Break the degeneracy of an alternate objective with a whisper of cost.

    An objective naming a handful of capacities leaves every other variable at zero
    cost, so its optimum is a face rather than a point; a little of the cost of the
    whole network singles out the cheapest design attaining the same feature value. The
    cost is scaled so that its largest coefficient is `delta` times the largest of the
    objective, or times `scale` where the objective hands one in, so the feature is
    given up by that share at most. Every term is carried however small: the barrier
    method the study solves with steers by a coefficient however small, through its
    complementarity, and a term dropped for its size left the store it priced free to
    fill the budget of a run whose feature was saturated (test run of 2026-09-09).

    An objective on capacities alone or an inequality carries it, being flat over the
    columns it leaves unpriced: at the scale of the study the barrier does not converge
    on one without (ensemble of 2026-09-23). A cost, an emission, an output or an
    import objective prices the dispatch itself and carries none: the cost row holds it
    where it binds, and where it does not a whisper would trade its feature for cost
    rather than break a tie. An inequality objective hands in its own scale, see
    `dispersion_scale` and `difference_scale`, its coefficients saying nothing about the
    units of its shares.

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
    carried = np.flatnonzero(weighted > 0)

    logger.info(
        f"Regularising the objective with {weight:.3e} of the network cost, on "
        f"{carried.size} terms."
    )
    n.model.objective = objective + weight * cost.isel(_term=carried)

    return weight


def set_mga_objective(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    population: pd.Series | None = None,
    regularisation: float | None = None,
    objective_range: float | None = None,
) -> dict[str, float]:
    """
    Set the alternate objective function of a run.

    Parameters
    ----------
    population: pd.Series | None
        Number of heads per location for the normation of some inequality objectives
    regularisation : float | None
        Share of the objective a whisper of cost is weighted by
    objective_range : float | None
        Range an inequality feature is held within

    Returns
    -------
    dict[str, float]
        What the cost row of the country is annotated with (`annotate_cost_row`):
        - the weight of the cost
        - what the objective prices the cost of the country with itself, one on a range run,
        - the rate it was normalised by
    """
    sense = parse_optimization_sense(alternative_objective)
    objective = parse_feature(alternative_objective)

    # A capacity objective alone counts its expansion up to a horizon, see
    # `build_weighted_objective`
    if parse_horizon(alternative_objective) is not None and (
        measures_inequality(objective) or not on_capacities_alone(weights_config)
    ):
        raise ValueError(
            f"{alternative_objective} names a horizon, which only a capacity objective "
            "counts its expansion up to: a cost, an emission, a flow and an import are "
            "summed over the pathway, an inequality is read per horizon already."
        )

    # Only an objective flat at its optimum carries the whisper, see `regularise_with_cost`
    flat = measures_inequality(objective) or on_capacities_alone(weights_config)
    whisper = regularisation if flat else None

    if objective in COST_OBJECTIVES:
        expr = build_cost_expression(n, objective)
    elif objective in CO2_OBJECTIVES:
        expr = sum_expression_over_periods(build_co2_expression(n), n, CUMULATIVE)
    elif measures_inequality(objective) and objective_range is not None:
        if sense < 0:
            raise NotImplementedError("Maximizing inequality is not implemented.")
        # Set equality constraint
        constrain_inequality_range(
            n,
            weights_config,
            alternative_objective,
            country,
            objective_range,
            population,
        )
        # Set cost minimization
        home = [
            split_expression_by_country(build_cost_expression(n, kind), country)[0]
            if country
            else build_cost_expression(n, kind)
            for kind in ("capex", "opex")
        ]
        n.model.objective = sum(expr.sum() for expr in home).reset_const()
        return {
            COST_WEIGHT: regularise_with_cost(n, whisper),
            COST_OBJECTIVE: 1.0,
            OBJECTIVE_SCALE: 1.0,
        }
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
            COST_WEIGHT: regularise_with_cost(n, whisper, 1.0),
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
            COST_WEIGHT: regularise_with_cost(n, whisper),
            COST_OBJECTIVE: 0.0,
            OBJECTIVE_SCALE: 1.0,
        }

    if country and objective != "co2_emissions_total":
        expr, _ = split_expression_by_country(expr, country)

    # An objective takes no constant, and the capex of what is already built is one
    n.model.objective = expr.sum().reset_const() * sense

    # A cost objective names one layer of the cost and is read on the other, see
    # `near_optimal_mu`, so it prices the cost of the country no more than an emission
    # objective does; both carry the whisper on what they leave unpriced
    return {
        COST_WEIGHT: regularise_with_cost(n, whisper),
        COST_OBJECTIVE: 0.0,
        OBJECTIVE_SCALE: 1.0,
    }
