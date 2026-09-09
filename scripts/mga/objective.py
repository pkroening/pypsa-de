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
    The reduced cost a solver still tells apart from zero.

    A term whose coefficient falls below it steers nothing: the solver is free to leave
    the variable it sits on wherever the rest of the problem puts it and still call the
    point optimal. Every solver names the tolerance differently and the default is the
    one gurobi comes with, `OptimalityTol` being the option this study sets it by.

    Parameters
    ----------
    solving : dict
        Configuration of the solver, as `solve_network` reads it

    Returns
    -------
    float
        Tolerance the solver is configured with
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

    An objective naming a handful of capacities leaves every other decision variable at
    zero cost, so its optimum is a face rather than a point and there is nothing pulling
    a solver to any particular place on it. A little of the cost gives everything that
    spends money a gradient of its own and singles out the cheapest design attaining the
    same feature value, which is a more defensible thing to report than an arbitrary
    corner of the face.

    The share is taken on the coefficients rather than on the values: the cost is scaled
    so that its largest coefficient is `delta` times the largest of the objective, so
    the feature is given up by that share at most, whatever unit it is measured in.
    Costs are added rather than subtracted whichever way the feature is optimized, the
    model minimizing either way, and the whole network is counted rather than the
    country alone, so that the dispatch a neighbour is free to shift also settles on its
    cheapest form.

    A cost runs from the marginal cost of an hour of dispatch up to the capital cost of
    a megawatt of capacity, seven orders apart, so weighting it down to a share of the
    objective puts its lower end below what the solver tells apart from zero. Those
    terms are dropped rather than carried: they steer nothing, see
    `reduced_cost_tolerance`, and all they leave behind is a range the barrier is then
    asked to be well conditioned over. What stays spans the tolerance up to the largest
    coefficient of the objective, whatever the costs of the network happen to be.

    The tolerance is an amount and not a share, so a term clears it on its own as well
    as against the scale of the objective. An objective on a scale small enough that
    `delta` times it lies under the tolerance leaves nothing at all, and is refused
    rather than regularised with terms no solver resolves: what steers nothing must not
    be reported as steering.

    The objectives measuring a cost or the emissions are left alone, carrying a
    coefficient on every component that bears one and being no more degenerate than the
    cost optimum itself. Weighting a cost by a share of itself would also leave
    `check_objective` reading the sum of the two back off the solved network and calling
    it a deviation.

    An inequality objective is quadratic, or a sum of absolute differences carried by
    variables of its own, and its coefficients say nothing about the units its shares
    are measured in, so it hands in a scale of its own, see `dispersion_scale` and
    `difference_scale`. It is degenerate all the same: the dispersion is strictly convex
    in the deviations of a handful of regions, but those are a short expression of the
    whole design, so the points attaining the same spread are still a face.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized, its alternate objective already set
    delta : float | None
        Share of the objective the cost is weighted by, none of it to leave it alone
    tolerance : float
        Reduced cost the solver still tells apart from zero, the coefficient a term of
        the cost has to carry to be kept, see `reduced_cost_tolerance`
    scale : float | None
        Rate the objective changes at per unit of a decision variable, read off its own
        coefficients where it is linear

    Returns
    -------
    float
        Weight the cost went in with, zero where the objective is left alone. It is the
        price the run puts on cost of its own accord and the multiplier of the near
        optimal cost row has to stand out against, see `near_optimal_mu`.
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
    Set the new objective function for modelling to generate alternatives.

    Costs and emissions come from the expressions the near-optimal rows are built from,
    everything else from the carrier weights of the mga config, read as a sum over the
    country by `build_weighted_objective`. An objective named after an inequality asks
    for a quantity to fall evenly on the regions of the country rather than for more or
    less of it, by the sum of the squared or of the absolute differences between them
    as it names, see `build_inequality_objective` and `parse_measure`. All but
    `co2_emissions_total` measure the country alone, for the reason given there.

    `co2_emissions` is therefore the country's own emissions and nothing else: the
    network-wide CO2 limit frees whatever the country saves, so the rest of the model
    may emit it instead, which `co2_constraint: regional` rules out.

    Under perfect foresight an emission is what the pathway emits altogether, its
    periods summed under the years each stands for rather than under the discount factor
    the cost carries, see `sum_expression_over_periods`. The budgets bounding those same
    emissions stay per period, see `add_national_co2_limits`, so the run is free to emit
    earlier or later within them and is measured on the total.
    `co2_emissions_total` measures the whole network, which has no such leak, but
    rewards the rest of the model for redispatching too, so what it reports is no
    longer the doing of the country alone.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    weights_config : dict
        Carrier weights of the alternate objective function
    alternative_objective : str
        Name of the alternate objective function
    country : str | None
        Country the study is about, or None for a study without one
    population : pd.Series | None
        People per region, needed by the objectives spreading a quantity per head
    regularisation : float | None
        Share of the objective a whisper of cost is weighted by, applied to the
        objectives built from carrier weights and to the inequality ones, see
        `regularise_with_cost`
    tolerance : float
        Reduced cost the solver still tells apart from zero, see
        `reduced_cost_tolerance`
    objective_range : float | None
        Range an inequality feature is held within, named by the objective itself, see
        `parse_range`: the cost of holding the regions together is minimized under it
        instead of the spread being minimized under a cost bound, see
        `constrain_inequality_range`

    Returns
    -------
    dict[str, float]
        What the cost row of the country is annotated with, see `annotate_cost_row`:
        the weight the cost was regularised with, what the objective prices the
        capital cost of the country with of its own accord, and the rate the objective
        was normalised by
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
        n.model.objective = build_weighted_objective(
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
