# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
import logging

import numpy as np
import pandas as pd
import pypsa
from linopy import LinearExpression, QuadraticExpression, merge

from scripts._mga import (
    COST_OBJECTIVE,
    COST_WEIGHT,
    EQUALITY_INVESTMENT,
    FOREIGN_COST_OPTIMALITY,
    MU_FLOOR,
    NEAR_COST_OPTIMALITY,
    OBJECTIVE_SCALE,
    equality_shares,
    measures_equality,
    measures_imports,
    objective_weights,
    parse_denominator,
    parse_feature,
    parse_optimization_sense,
    parse_range,
    read_population,
)
from scripts._regional import (
    build_co2_expression,
    country_grouper,
    group_expression_by_country,
    location_grouper,
    split_df_by_country,
    split_expression_by_country,
)

logger = logging.getLogger(__name__)
pypsa.network.power_flow.logger.setLevel(logging.WARNING)


def build_cost_expression(
    n: pypsa.Network,
    cost_type: str,
) -> LinearExpression:
    """
    Build the capital or operational expenditures of the network as a linear expression.

    The counterpart of `n.statistics.capex`/`n.statistics.opex`, grouped by country in
    the same way, see `country_grouper`. What is already built moves no decision
    variable and rides along as the constant term of the expression, which linopy
    subtracts from the right hand side of a constraint built from it.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    cost_type : str
        Either "capex" or "opex"

    Returns
    -------
    LinearExpression
        Expenditures grouped by component and country
    """
    return getattr(n.optimize.expressions, cost_type)(groupby=country_grouper)


def build_weighted_objective(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    sense: int,
) -> LinearExpression:
    """
    Build an objective function from the carrier weights given in the mga config.

    The weights are spread over the decision variables by `objective_weights`, which
    `evaluate_features` reads the same way off the solved network.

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
    sense : int
        Optimization sense of alternate objective function

    Returns
    -------
    LinearExpression
        Alternate objective function
    """
    m = n.model

    minimize_imports = measures_imports(alternative_objective)
    if minimize_imports:
        if sense < 0:
            raise NotImplementedError(
                "Maximizing imports is not supported: the positive part taken below "
                "only bounds the flows from above when the objective is minimized."
            )
        if not country:
            raise ValueError(
                "For optimization of cross border components a country has to be defined in the mga config."
            )

    weights = objective_weights(
        n,
        weights_config,
        country,
        imports=minimize_imports,
    )

    terms = []
    for (_, component, attr), w in weights.items():
        variable = m[f"{component}-{attr}"]
        w = w.reindex(variable.indexes["name"], fill_value=0)
        w = w[w != 0]
        if w.empty:
            continue
        expr = variable.sel(name=w.index) * w
        if "snapshot" in variable.dims:
            expr = expr * n.snapshot_weightings.objective
        terms.append(expr * sense)

    if not terms:
        raise ValueError(
            f"None of the weights of {alternative_objective} apply to a component "
            "of the network, inside the country."
        )

    # Merged over the union of the components, linopy overriding the names of all but
    # the first where the component classes happen to carry equally many of them
    new_obj = merge(terms, join="outer")

    if minimize_imports:
        # Count only the positive part of every flow, so that exports on one
        # connector cannot offset imports on another
        imports = m.add_variables(name="imports", coords=new_obj.coords, lower=0)
        m.add_constraints(new_obj - imports <= 0, name="imports_sign")
        new_obj = imports.sum()

    return new_obj


def build_weighted_shares(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    population: pd.Series | None = None,
) -> tuple[dict[str, LinearExpression], float]:
    """
    The share of what every region is measured against that it takes up, as a linear
    expression.

    The weights are spread over the regions by `equality_shares`, which
    `evaluate_features` reads the same way off the solved network. What already stands
    rides along as the constant term of the share of its region: a region built full
    early is levelled out by the others catching up rather than by tearing it down,
    which the myopic pathway does not allow anyway. A region nothing may be built in
    any more still carries its share and is what the others are levelled against, so it
    enters as a constant rather than being left out of the mean.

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

    Returns
    -------
    tuple[dict[str, LinearExpression], float]
        Share taken up, per region, and the magnitude a share is on, the part of it no
        decision of the horizon moves, see `dispersion_scale`
    """
    m = n.model
    weights = equality_shares(
        n,
        weights_config,
        country,
        per=parse_denominator(parse_feature(alternative_objective)),
        population=population,
    )
    if weights.empty:
        raise ValueError(
            f"None of the weights of {alternative_objective} apply to a component "
            "of the network, inside the country."
        )

    shares = {}
    for region, group in weights.groupby("region"):
        expr = []
        const = 0.0
        for (component, attr), assets in group.groupby(level=["component", "attr"]):
            names = assets.index.get_level_values("name")
            w = pd.Series(assets["weight"].values, index=names)
            built = ~assets["extendable"].values
            if built.any():
                const += float(
                    (
                        w[built]
                        * n.components[component].static.loc[names[built], attr]
                    ).sum()
                )
            free = w[~built]
            if not free.empty:
                variable = m[f"{component}-{attr}"]
                expr.append((variable.sel(name=free.index) * free).sum())

        shares[region] = (
            merge(expr) + const if expr else LinearExpression(None, m) + const
        )

    return shares, float(np.mean([abs(float(e.const)) for e in shares.values()]))


def build_investment_shares(
    n: pypsa.Network,
    population: pd.Series,
) -> tuple[dict[str, LinearExpression], float]:
    """
    What every region invests in the horizon, per head, as a linear expression.

    The counterpart of `n.statistics.expanded_capex` grouped by region: the annuity of
    the capacity the horizon decides on, which is the capex of the region less what is
    installed in it already. `build_cost_expression` carries the latter as the constant
    term of the capex expression for the non-extendable assets alone, so the installed
    capex of the extendable ones is taken off here as well and only the expansion is
    left. What is sunk is no decision of the horizon and is not what a region is asked
    to carry its share of.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    population : pd.Series
        People per region of the country, see `read_population`

    Returns
    -------
    tuple[dict[str, LinearExpression], float]
        Investment per head, per region, and what a region already carries per head,
        which is the magnitude an investment is on, see `dispersion_scale`
    """
    capex = group_expression_by_country(
        n.optimize.expressions.capex(groupby=location_grouper), level="location"
    )
    installed = n.statistics.installed_capex(
        groupby=location_grouper, groupby_method="sum"
    )
    installed = installed.groupby(level="location").sum()

    shares = {}
    for region, people in population.items():
        expr = capex.get(region, LinearExpression(None, n.model))
        shares[region] = (expr - float(installed.get(region, 0.0))) / people

    per_head = installed.reindex(population.index).fillna(0.0) / population

    return shares, float(per_head.abs().mean())


def merge_shares(
    shares: dict[str, LinearExpression],
    alternative_objective: str,
) -> LinearExpression:
    """
    The share of every region as one expression over a dimension of its own.

    What `build_dispersion_objective` spreads and `constrain_equality_range` holds
    together, built once so that the two read the same regions in the same order.

    Parameters
    ----------
    shares : dict[str, LinearExpression]
        Quantity spread over the regions, per region
    alternative_objective : str
        Name of the alternate objective function

    Returns
    -------
    LinearExpression
        Share of a region, over the region dimension
    """
    regions = pd.Index(shares, name="region")
    share = merge(list(shares.values()), dim="region").assign_coords(region=regions)

    if len(regions) < 2 or not (share.vars != -1).any():
        raise ValueError(
            f"{alternative_objective} spreads a quantity over the regions "
            f"{list(regions)}, none of which is free to carry more or less of it."
        )

    return share


def build_dispersion_objective(
    m,
    shares: dict[str, LinearExpression],
    alternative_objective: str,
) -> QuadraticExpression:
    """
    Spread a quantity as evenly as possible over the regions.

    How far the shares of the regions lie apart, the sum of the squared differences
    between every pair of them, see `equality_dispersion`.

    The deviation from the mean is put into a variable of its own rather than squared
    where it stands, linopy squaring a single term at a time.

    Parameters
    ----------
    m : linopy.Model
        Model of the network to be optimized
    shares : dict[str, LinearExpression]
        Quantity spread over the regions, per region
    alternative_objective : str
        Name of the alternate objective function

    Returns
    -------
    QuadraticExpression
        Alternate objective function
    """
    share = merge_shares(shares, alternative_objective)
    deviation = share - share.sum("region") / len(shares)

    d = m.add_variables(coords=deviation.coords, name="equality_deviation")
    m.add_constraints(deviation - d == 0, name="equality_deviation_def")

    return len(shares) * (d * d).sum()


def dispersion_scale(shares: dict[str, LinearExpression], reference: float) -> float:
    """
    The rate the dispersion changes at, per unit of a decision variable.

    What `regularise_with_cost` weighs a cost against, in place of the largest
    coefficient of a linear objective. The coefficients of the quadratic carry no such
    reading: `build_dispersion_objective` puts the number of regions on every squared
    deviation whatever the shares are measured in.

    A sum of squares is flat at its optimum, so a linear term added to it does not trade
    against its value but displaces it: a gradient `g` moves the deviation of a region
    by `g / (2 N)`. Sizing a cost against `2 N` times the magnitude a share is on
    therefore bounds by `delta` how far a region is pushed off even, measured in the
    share itself, which is what `delta` bounds on a linear objective as well.

    Parameters
    ----------
    shares : dict[str, LinearExpression]
        Quantity spread over the regions, per region
    reference : float
        Magnitude a share of a region is on, what a region carries as the network
        stands, reported by the builder the shares come from

    Returns
    -------
    float
        Scale of the objective, in objective units per unit of a decision variable
    """
    coeffs = [float(abs(expr.coeffs).max()) for expr in shares.values() if expr.nterm]
    if not coeffs or not reference > 0:
        raise ValueError(
            "No decision of the horizon moves the share of a region, or the shares are "
            "on no magnitude at all, so there is nothing to size a cost against."
        )

    return 2 * len(shares) * reference * max(coeffs)


def build_equality_shares(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    population: pd.Series | None = None,
) -> tuple[dict[str, LinearExpression], float]:
    """
    The quantity an equality feature spreads, per region.

    What the two formulations of equality are built from alike, see
    `build_equality_objective` for the one making it the objective and
    `constrain_equality_range` for the one holding it within a range.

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

    Returns
    -------
    tuple[dict[str, LinearExpression], float]
        Share per region and the magnitude a share is on, see `dispersion_scale`
    """
    if parse_feature(alternative_objective) == EQUALITY_INVESTMENT:
        if population is None or population.empty:
            raise ValueError(
                f"{alternative_objective} spreads the investment of the horizon over "
                "the people living in the regions, of which none are known."
            )
        return build_investment_shares(n, population)

    return build_weighted_shares(
        n, weights_config, alternative_objective, country, population
    )


def constrain_equality_range(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    span: float,
    population: pd.Series | None = None,
) -> None:
    """
    Hold the regions within a range of one another, in place of spreading them evenly.

    The counterpart of `build_equality_objective`, which measures how far the regions
    lie apart and minimizes it. A sum of squares is flat at its minimum, so the run
    stops where nothing more is to be gained and the multiplier of its cost bound goes
    to zero with it, see `near_optimal_mu`, leaving nothing the result can be priced
    with. Bounding the spread and minimizing the cost instead puts the same frontier the
    other way round: what comes back is what the evenness costs, in currency, and every
    multiplier of the run is a price already.

    The spread is the range the shares lie in rather than the sum of their squared
    deviations, a quantity linopy carries in a constraint and one region pair of rows
    rather than one per pair of regions. A `span` of a thousandth of a share is even for
    anything a decision rests on and stands well clear of what a solver resolves.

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
    span : float
        Range the shares of the regions are held within, in the unit of a share
    population : pd.Series | None
        People per region, needed by the objectives spreading a quantity per head
    """
    if span < 0:
        raise ValueError(
            f"{alternative_objective} holds its regions within {span}, which no two of "
            "them lie apart by less than."
        )

    shares, _ = build_equality_shares(
        n, weights_config, alternative_objective, country, population
    )
    share = merge_shares(shares, alternative_objective)

    m = n.model
    upper = m.add_variables(name="equality_upper")
    lower = m.add_variables(name="equality_lower")
    m.add_constraints(share - upper <= 0, name="equality_upper_bound")
    m.add_constraints(share - lower >= 0, name="equality_lower_bound")
    m.add_constraints(upper - lower <= span, name="equality_range")

    logger.info(
        f"Holding the {len(shares)} regions of {alternative_objective} within a range "
        f"of {span:.3e} and minimizing the cost under it."
    )


def build_equality_objective(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    sense: int,
    population: pd.Series | None = None,
) -> tuple[QuadraticExpression, float]:
    """
    Build an objective function spreading a quantity as evenly as possible over the
    regions.

    Every region contributes a share that is comparable across regions of different
    size: what it invests per head, see `build_investment_shares`, or how much of its
    own potential it takes up, see `build_weighted_shares`. The objective is how far
    those shares lie apart, see `build_dispersion_objective`.

    Minimizing a sum of squares is convex; the same objective maximized is not, and is
    refused.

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
    sense : int
        Optimization sense of alternate objective function
    population : pd.Series | None
        People per region, needed by the objectives spreading a quantity per head

    Returns
    -------
    tuple[QuadraticExpression, float]
        Alternate objective function and the rate it changes at, `set_mga_objective`
        normalising the one by the other, see `dispersion_scale`
    """
    if sense < 0:
        raise NotImplementedError(
            "Maximizing how unevenly a quantity is spread is not supported: the sum of "
            "squares is convex, so only its minimization is a problem a solver can "
            "hand back the optimum of."
        )

    shares, reference = build_equality_shares(
        n, weights_config, alternative_objective, country, population
    )

    return (
        build_dispersion_objective(n.model, shares, alternative_objective),
        dispersion_scale(shares, reference),
    )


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

    An equality objective is quadratic and its coefficients say nothing about the units
    its shares are measured in, so it hands in a scale of its own, see
    `dispersion_scale`. It is degenerate all the same: the dispersion is strictly convex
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
    country by `build_weighted_objective`. An objective named after an equality is
    quadratic and asks for a quantity to fall evenly on the regions of the country
    rather than for more or less of it, see `build_equality_objective`. All but `co2_emissions_total` measure the country alone,
    for the reason given there.

    `co2_emissions` is therefore the country's own emissions and nothing else: the
    network-wide CO2 limit frees whatever the country saves, so the rest of the model
    may emit it instead, which `co2_constraint: regional` rules out.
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
        objectives built from carrier weights and to the equality ones, see
        `regularise_with_cost`
    tolerance : float
        Reduced cost the solver still tells apart from zero, see
        `reduced_cost_tolerance`
    objective_range : float | None
        Range an equality feature is held within, named by the objective itself, see
        `parse_range`: the cost of holding the regions together is minimized under it
        instead of the spread being minimized under a cost bound, see
        `constrain_equality_range`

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

    if objective in ("capex", "opex"):
        expr = build_cost_expression(n, objective)
    elif objective in ("co2_emissions", "co2_emissions_total"):
        expr = build_co2_expression(n)
    elif measures_equality(objective) and objective_range is not None:
        if sense < 0:
            raise NotImplementedError(
                "Maximizing the cost under a range on how evenly a quantity is spread "
                "is not what the range is for: the run is named after the cost it "
                "takes to hold the regions together, which is minimized."
            )
        constrain_equality_range(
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
    elif measures_equality(objective):
        expression, scale = build_equality_objective(
            n, weights_config, alternative_objective, country, sense, population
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


def calculate_slack_myopic(
    slack_nom: float,
    slack_initial_fraction: float,
    current_horizon: int,
    planning_horizons: list[int],
) -> float:
    """
    Calculate slack for modelling to generate alternatives objective constraint

    We gradually increase slack from an initial fraction of the nominal slack at the first planning horizon linearly to the full slack at the last planning horizon.
    This is helpful to avoid infeasible optimization problems and/or bad system designs, where the model would lean heavily in one technology in early optimization horizons.

    Parameters
    ----------
    slack_nom : float
        The nomial slack of the objective
    slack_initial_fraction : float
        The fraction by which is the nominal slack reduced in the first horizon
    current_horizon : int
        The current planning horizon year
    planning_horizons : list[int]
        All planing horizons for myopic foresight

    Returns
    -------
    float
        slack for the current horizon
    """
    planning_horizon_frac = (current_horizon - min(planning_horizons)) / (
        max(planning_horizons) - min(planning_horizons)
    )
    slack = slack_nom * (
        slack_initial_fraction + (1 - slack_initial_fraction) * planning_horizon_frac
    )
    logger.info(f"Slack for horizon {current_horizon}: {slack}")

    return slack


def cost_row_factor(constraint_factor: float | None) -> float:
    """
    Row scaling of the near-optimal cost constraints.

    The rows span marginal to capital costs over a right hand side of the order of the
    system cost and have to be scaled down, see `set_mga_constraints`.

    Parameters
    ----------
    constraint_factor : float | None
        Factor as configured, defaulted here

    Returns
    -------
    float
        Factor every cost row is scaled by
    """
    return 2e-3 if constraint_factor is None else float(constraint_factor)


def add_headroom(value: float, slack: float) -> float:
    """
    Relax a bound by a share of its magnitude.

    The headroom is taken off the magnitude rather than scaling the value: once the
    quantity is negative, a country being a net carbon sink or earning on its
    dispatch, a factor on the bound would push it further down and tighten the
    constraint instead of loosening it.

    Parameters
    ----------
    value : float
        Cost-optimal level of the quantity
    slack : float
        Share of its magnitude to grant on top

    Returns
    -------
    float
        Relaxed bound
    """
    return value + slack * abs(value)


def set_mga_constraints(
    n: pypsa.Network,
    network_opt: str,
    country: str | None,
    slack: float,
    slack_foreign: float | None = None,
    constraint_factor: float | None = None,
) -> None:
    """
    Constrain the system costs to stay within the slack around the cost optimum.

    The country the study is about gets one row over its capital and operational costs,
    bounded by `slack`. In every foreign country only dispatch is a decision, its
    capacities being fixed to the cost optimum, so those are bounded by
    `slack_foreign` rather than by `slack`. The two measure different things: `slack`
    is the room the country gets to deviate, `slack_foreign` is the room a neighbour
    needs to serve what the country shifts across the border. Tying them together caps
    a national objective by how much redispatch its neighbours can afford, which is not
    the near-optimality the study is about. Falls back to `slack` when the key is unset.

    The foreign countries get a row each rather than one over all of them: on a shared
    row a neighbour may run far past its own cost optimum as long as another neighbour
    saves the same amount, so the deviation is paid out of a budget no actor owns.

    Assets belonging to no country get no cost row: `regionalise_eu_buses` moves every
    euro to the country that spends it and refuses to leave a cost-bearing asset behind,
    so all that is left on that group is the `co2 atmosphere` store. Its only marginal
    cost is the perturbation `noisy_costs` adds and its flow is the emissions of the
    whole network, so a ceiling on the cost of the group is a floor under those
    emissions. A foreign country whose cost optimum comes out negative is refused for
    the same reason.

    A national objective can be met by shifting emissions rather than avoiding them,
    the network-wide CO2 limit freeing whatever the country saves for the rest of the
    model to take up. That leak is closed at its source by `co2_constraint: regional`,
    which gives every country a CO2 budget of its own, see `add_national_co2_limits`,
    so no row of that kind is needed here.

    The rows are scaled by `cost_row_factor` to avoid large right hand side:
    <https://support.gurobi.com/hc/en-us/articles/41980341859473-What-does-Model-contains-large-matrix-coefficient-range-objective-coefficients-rhs-bounds-mean>.
    The bound recorded on the GlobalConstraint stays unscaled, its dual does not: `mu` is off by 1/factor.

    Every row is recorded under its own name and typed by what it holds down, which is
    what tells the row of the country apart from the ones of its neighbours once only
    the solved network is left, see `near_optimal_mu`.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    network_opt : str
        Path of the cost-optimal network the bounds are read off, opened here and
        dropped again rather than held next to the model
    country : str | None
        Country the study is about, or None for a study without one
    slack : float
        Room the country gets to deviate from its cost optimum, of the horizon
    slack_foreign : float | None
        Room a neighbour gets, or None to give it the room of the country
    constraint_factor : float | None
        Scaling of the rows, see `cost_row_factor`
    """
    m = n.model

    factor = cost_row_factor(constraint_factor)
    slack_foreign = slack if slack_foreign is None else float(slack_foreign)

    def calc_bound(capex: pd.Series, opex: pd.Series) -> float:
        # Covers what is already built as well; that part is the constant term of the
        # expressions and linopy takes it off the bound when it builds the row
        bound = capex.sum() + opex.sum()
        if bound < 0:
            raise ValueError("Near cost optimal bound is negative.")
        return add_headroom(bound, slack)

    # Get cost-optimal network and values
    n_opt = pypsa.Network(network_opt)
    capex = n_opt.statistics.capex(groupby=country_grouper, groupby_method="sum")
    opex = n_opt.statistics.opex(groupby=country_grouper, groupby_method="sum")

    # Costs of the network to be optimized, grouped like the statistics above
    capex_expr = build_cost_expression(n, "capex")
    opex_expr = build_cost_expression(n, "opex")

    # Check whether to split by country
    if country:
        capex_home, _ = split_df_by_country(capex, country)
        opex_home, opex_foreign = split_df_by_country(opex, country)
        capex_expr_home, capex_expr_foreign = split_expression_by_country(
            capex_expr, country
        )
        opex_expr_home, opex_expr_foreign = split_expression_by_country(
            opex_expr, country
        )

        if not capex_expr_foreign.flat.empty:
            raise RuntimeError(
                "Decision variables of the foreign countries are expected to not carry capital cost."
            )

        constraints = {
            f"{NEAR_COST_OPTIMALITY}_{country}": (
                capex_expr_home.sum() + opex_expr_home.sum(),
                calc_bound(capex_home, opex_home),
                NEAR_COST_OPTIMALITY,
            )
        }

        opex_foreign_opt = opex_foreign.groupby(level="country").sum()
        for foreign, expr in group_expression_by_country(opex_expr_foreign).items():
            if not foreign:
                continue
            bound = opex_foreign_opt.get(foreign, 0.0)
            if bound < 0:
                raise ValueError(
                    f"Operational cost of {foreign} is negative: {bound}. The row would "
                    "hold down the quantity it measures rather than cap it."
                )
            constraints[f"{NEAR_COST_OPTIMALITY}_{foreign}"] = (
                expr,
                add_headroom(bound, slack_foreign),
                FOREIGN_COST_OPTIMALITY,
            )
    else:
        constraints = {
            NEAR_COST_OPTIMALITY: (
                capex_expr.sum() + opex_expr.sum(),
                calc_bound(capex, opex),
                NEAR_COST_OPTIMALITY,
            )
        }

    del n_opt

    for cname, (expr, obj_bound, ctype) in constraints.items():
        # Add globalconstraint object so dual variable can be registered (if it doesn't already exist)
        if cname not in n.global_constraints.index:
            n.add(
                "GlobalConstraint",
                name=cname,
                type=ctype,
                sense="<=",
                constant=obj_bound,
            )
        m.add_constraints(
            factor * expr <= factor * obj_bound, name=f"GlobalConstraint-{cname}"
        )


def annotate_cost_row(
    n: pypsa.Network,
    tolerance: float,
    constraint_factor: float | None,
    annotations: dict[str, float],
) -> None:
    """
    Record how the multiplier of the near optimal cost row is to be read.

    What a run puts on cost is the multiplier of its budget and the weight the
    regularisation prices cost with anyway, see `regularise_with_cost`, so
    `near_optimal_mu` adds the two rather than dividing by the multiplier alone. The
    weight is written onto the row of the country for it, `COST_WEIGHT`, and with it
    what the multiplier has to stand out against before it is read at all, `MU_FLOOR`.

    An objective holding the capital cost of the country prices it at one on top of the
    row, which is what `COST_OBJECTIVE` carries, and its multiplier is then read
    whatever the floor says: the rate rests on the objective rather than on the budget.
    The bound stays on the row all the same, so that a run the budget cannot pay for is
    infeasible rather than expensive.

    The floor is the larger of two amounts a multiplier says nothing below. The solver
    resolves a reduced cost down to `tolerance`, on the row as it is scaled, see
    `cost_row_factor`, so `unscale_constraint_duals` carries that into a multiplier of
    `tolerance` times the factor; under it the sign is a coin toss, a barrier having no
    basis to put an inactive row exactly at zero. And under the weight itself the budget
    moves the design less than a term added to break a degeneracy does, so what a rate
    resting on it converts are the prices of that term.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized, its cost rows already added
    tolerance : float
        Reduced cost the solver still tells apart from zero, see
        `reduced_cost_tolerance`
    constraint_factor : float | None
        Scaling factor of the cost rows, see `cost_row_factor`
    annotations : dict[str, float]
        What the objective leaves behind for the evaluation, see `set_mga_objective`
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty:
        return

    weight = annotations[COST_WEIGHT]
    floor = max(tolerance * cost_row_factor(constraint_factor), weight)
    annotations = {MU_FLOOR: floor} | annotations
    rows.loc[home, list(annotations)] = list(annotations.values())
    if annotations[COST_OBJECTIVE]:
        logger.info(
            "The objective prices the cost of the country at "
            f"{annotations[COST_OBJECTIVE]:.3e} itself, so "
            "its multiplier is read as a price whatever the budget leaves on the row."
        )
        return

    logger.info(
        f"A multiplier of the cost row is read as a price above {floor:.3e}, the "
        f"larger of the {tolerance:.3e} the solver resolves and the {weight:.3e} the "
        f"objective prices cost with itself, and is read with that {weight:.3e} added."
    )


def unscale_constraint_duals(n: pypsa.Network, constraint_factor: float | None) -> None:
    """
    Undo the scaling of `set_mga_constraints` on the shadow prices.

    `mu` is a price per unit of the right hand side, so scaling a row by its factor
    inflates it by the inverse. Every cost row is undone with the factor it went in
    with, see `cost_row_factor`. No-op on networks without a cost constraint.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    constraint_factor : float | None
        Scaling factor of the cost rows, see `cost_row_factor`
    """
    gcs = n.global_constraints
    if gcs.empty:
        return

    cost_rows = gcs.index.str.startswith(NEAR_COST_OPTIMALITY)
    gcs.loc[cost_rows, "mu"] *= cost_row_factor(constraint_factor)


def prepare_mga(
    n: pypsa.Network,
    snapshots: pd.DatetimeIndex,
    snakemake,
) -> None:
    """
    Prepare the network for modelling to generate alternatives by restricting costs and introducing a new objective method.

    Parameters
    ----------
    n: pypsa.Network
        Network to be optimized
    snapshots : pd.DatetimeIndex
        Unused. Kept for needed form of custom_extra_functionality
        The snapshots of the network
    snakemake
    """
    country = snakemake.params.country
    tolerance = reduced_cost_tolerance(snakemake.params.solving)

    slack = float(snakemake.wildcards.slack)
    if snakemake.params.foresight == "myopic":
        slack = calculate_slack_myopic(
            slack,
            snakemake.params.slack_initial_fraction,
            int(snakemake.wildcards.planning_horizons),
            snakemake.params.planning_horizons,
        )

    set_mga_constraints(
        n,
        snakemake.input.network_opt,
        country,
        slack,
        snakemake.params.slack_foreign,
        snakemake.params.constraint_factor,
    )
    annotations = set_mga_objective(
        n,
        snakemake.params.objective_weights,
        snakemake.wildcards.alternative_objectives,
        country,
        read_population(snakemake.input.clustered_pop_layout, country),
        snakemake.params.objective_regularisation,
        tolerance,
        parse_range(snakemake.wildcards.alternative_objectives),
    )
    annotate_cost_row(n, tolerance, snakemake.params.constraint_factor, annotations)
