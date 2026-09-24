# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT

import logging

import pandas as pd
import pypsa

from scripts.mga.periods import (
    PERIOD,
    horizons_of,
    unweigh_periods,
)
from scripts.regional.components import country_grouper
from scripts.regional.split import (
    group_expression_by_country,
    split_expression_by_country,
)

logger = logging.getLogger(__name__)


NEAR_COST_OPTIMALITY: str = "near_cost_optimality"


FOREIGN_COST_OPTIMALITY: str = f"{NEAR_COST_OPTIMALITY}_foreign"


COST_WEIGHT: str = "cost_weight"


COST_OBJECTIVE: str = "cost_objective"


OBJECTIVE_SCALE: str = "objective_scale"


def near_optimal_mu(n: pypsa.Network) -> float:
    """
    The rate a solved network trades its objective for currency at, Finke, Weber and
    Bertsch (2026), https://doi.org/10.1016/j.ejor.2026.03.032: dividing a multiplier of
    the mga problem by it states it in currency again, a nodal price as a price per MWh,
    the weight of the objective on a variable as the premium per unit that makes the
    alternative the cost optimum of a market.

    The rate is what a run pays for a unit of the cost its objective leaves alone: the
    multiplier of the cost row of the country, the weight the regularisation prices
    cost with, see `regularise_with_cost`, and one where the objective is the cost of
    the country itself, see `COST_OBJECTIVE`, all three read off the row and added.
    `min-capex` and `min-opex` name one layer and are read on the other, so their
    design is the cost optimum of a market in which the layer they name costs one over
    the rate more, the other layer at its cost. A cost optimal run carries no row and
    its multipliers are prices already, the neutral factor of one.

    A multiplier not standing out against the weight, written onto the row when the run
    is set up, states nothing: the budget then buys less than the term breaking the
    degeneracy of the objective does and the feature is held by a floor of its own, so
    nan is returned. A run saturated at its budget shows minus the weight, the pull of
    the whisper with the sign of a row that buys nothing, which the sign catches (test
    runs read on 2026-09-13). A network solved before the row carried its type or its
    reading is refused rather than mistaken for a cost optimal one.
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty:
        untyped = (
            rows.index[
                rows.index.str.startswith(NEAR_COST_OPTIMALITY)
                & (rows["type"] != FOREIGN_COST_OPTIMALITY)
            ]
            if not rows.empty
            else rows.index
        )
        if not untyped.empty:
            raise ValueError(
                f"The rows {list(untyped)} hold this run near the cost optimum, none of "
                f"them typed {NEAR_COST_OPTIMALITY}: the network was solved before the "
                "rows carried what they hold down, which is all that tells the country "
                "apart from its neighbours. Solve it again to read prices off it."
            )
        return 1.0

    if len(home) > 1:
        raise ValueError(
            f"A horizon is held near the cost optimum by one row of its own country, "
            f"not by {list(home)}: a pathway is read per horizon, once it is split."
        )

    unread = [
        column
        for column in (COST_WEIGHT, COST_OBJECTIVE)
        if column not in rows or pd.isna(rows.at[home[0], column])
    ]
    if unread:
        raise ValueError(
            f"The row {home[0]} holds this run near the cost optimum without carrying "
            f"{unread}, what its multiplier has to stand out against and what has to "
            "be added to it: the network was solved before the reading was written, "
            "and a multiplier of its own order would be read as a price. Solve it "
            "again to read prices off it."
        )

    # The row bounds the costs from above, where a multiplier is negative by convention
    mu = -rows.at[home[0], "mu"]
    priced = float(rows.at[home[0], COST_OBJECTIVE])
    weight = float(rows.at[home[0], COST_WEIGHT])
    if not priced and not mu > weight:
        logger.warning(
            f"The near optimal cost row {home[0]} carries the multiplier {mu:.3e}, "
            f"which does not stand out against the {weight:.3e} it has to: the budget "
            "is not what holds this run, whether or not its costs reach the bound, so "
            "there is no rate to state anything of it in currency at."
        )
        return float("nan")

    return float(priced + mu + weight)


def objective_scale(n: pypsa.Network) -> float:
    """
    The rate the objective of a solved network was normalised by, see
    `build_inequality_objective`, what a feature measured off the network is divided by
    to be compared with the objective. One on a cost optimal run; a row without the
    scale was solved before it was written and is refused, the way `near_optimal_mu`
    refuses one.
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty:
        return 1.0

    if OBJECTIVE_SCALE not in rows or pd.isna(rows.at[home[0], OBJECTIVE_SCALE]):
        raise ValueError(
            f"The row {home[0]} holds this run near the cost optimum without carrying "
            f"the {OBJECTIVE_SCALE} its objective was normalised by: the network was "
            "solved before the scale was written, and what is measured off it would be "
            "read against an objective on another scale. Solve it again to check it."
        )

    return float(rows.at[home[0], OBJECTIVE_SCALE])


def calculate_slack_myopic(
    slack_nom: float,
    slack_initial_fraction: float,
    current_horizon: int,
    planning_horizons: list[int],
) -> float:
    """
    The slack of one horizon of a myopic pathway.
    Rises linearly to the nominal slack to avoid leaning into one technology or turning infeasible at early horizons.
    """
    planning_horizon_frac = (current_horizon - min(planning_horizons)) / (
        max(planning_horizons) - min(planning_horizons)
    )
    slack = slack_nom * (
        slack_initial_fraction + (1 - slack_initial_fraction) * planning_horizon_frac
    )
    logger.info(f"Slack for horizon {current_horizon}: {slack}")

    return slack


def optimal_costs_of(
    optimum: pd.DataFrame | pd.Series, country: str
) -> pd.Series | float:
    """The costs of `country` at the optimum, per period, nought where it spends none."""
    return optimum.reindex([country], fill_value=0.0).loc[country]


def set_mga_constraints(
    n: pypsa.Network,
    network_opt: str,
    country: str | None,
    slack: float,
    slack_foreign: float,
    constraint_factor: float,
) -> None:
    """
    Add near-cost-optimality constraints for
    - country's total costs and
    - foreign countries opex (fixed capex)
    - one per period
    """
    m = n.model

    if slack_foreign is None:
        raise ValueError("Please set an explicit slack for the foreign's opex.")

    # The costs of the optimum, per period and undiscounted the way an expression is
    n_opt = pypsa.Network(network_opt)
    stats = dict(groupby=country_grouper, aggregate_across_components=True)
    capex_opt = unweigh_periods(n_opt.statistics.capex(**stats), n_opt)
    opex_opt = unweigh_periods(n_opt.statistics.opex(**stats), n_opt)
    cost_opt = capex_opt.add(opex_opt, fill_value=0.0)

    # Costs of the network to be optimized
    capex_expr = n.optimize.expressions.capex(groupby=country_grouper)
    opex_expr = n.optimize.expressions.opex(groupby=country_grouper)

    # Build near-cost-optimality constraints
    def calc_cost_bound(optimum: float, slack: float) -> float:
        bound = (1 + slack) * optimum
        if bound < 0:
            raise ValueError("Near cost optimal bound is negative.")
        return bound

    constraints = {}

    def add_rows(name, expr, optimum, slack, ctype):
        """One row per period, both sides taken in it."""
        for period in horizons_of(n):
            row = name if period is None else f"{name}-{period}"
            lhs = expr if period is None else expr.sel({PERIOD: period})
            rhs = float(optimum if period is None else optimum[period])
            constraints[row] = (lhs, calc_cost_bound(rhs, slack), ctype, period)

    if country:
        # Expression split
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

        add_rows(
            name=f"{NEAR_COST_OPTIMALITY}_{country}",
            expr=capex_expr_home.sum("group") + opex_expr_home.sum("group"),
            optimum=optimal_costs_of(cost_opt, country),
            slack=slack,
            ctype=NEAR_COST_OPTIMALITY,
        )
        for foreign, expr in group_expression_by_country(opex_expr_foreign).items():
            if not foreign:
                continue
            add_rows(
                name=f"{NEAR_COST_OPTIMALITY}_{foreign}",
                expr=expr,
                optimum=optimal_costs_of(opex_opt, foreign),
                slack=slack_foreign,
                ctype=FOREIGN_COST_OPTIMALITY,
            )
    else:
        add_rows(
            name=NEAR_COST_OPTIMALITY,
            expr=capex_expr.sum("group") + opex_expr.sum("group"),
            optimum=cost_opt.sum(),
            slack=slack,
            ctype=NEAR_COST_OPTIMALITY,
        )

    # Add near-cost-optimality constraints to the network.
    for cname, (expr, obj_bound, ctype, period) in constraints.items():
        # Add globalconstraint object so dual variable can be registered; a row of one
        # period says which, see `unweigh_duals`
        if cname not in n.global_constraints.index:
            n.add(
                "GlobalConstraint",
                name=cname,
                type=ctype,
                sense="<=",
                constant=obj_bound,
                investment_period=period,
            )
        # The rows are scaled by `constraint_factor` to avoid large right hand side:
        # <https://support.gurobi.com/hc/en-us/articles/41980341859473-What-does-Model-contains-large-matrix-coefficient-range-objective-coefficients-rhs-bounds-mean>.
        # The bound recorded on the GlobalConstraint stays unscaled, its dual does not: `mu` is off by 1/factor.
        m.add_constraints(
            constraint_factor * expr <= constraint_factor * obj_bound,
            name=f"GlobalConstraint-{cname}",
        )

    # Delete variable
    del n_opt


def annotate_cost_row(n: pypsa.Network, annotations: dict[str, float]) -> None:
    """
    Record on the cost row of the country how its multiplier is to be read.
    An objective holding the cost of the country is read whatever the weight says, the rate resting on the objective rather than on the budget.
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty:
        return

    rows.loc[home, list(annotations)] = list(annotations.values())
    if annotations[COST_OBJECTIVE]:
        logger.info(
            f"The objective prices the cost of the country at {annotations[COST_OBJECTIVE]:.3e} itself,"
            " so its multiplier is read as a price whatever the budget leaves on the row."
        )
        return

    weight = annotations[COST_WEIGHT]
    logger.info(
        f"A multiplier of the cost row is read as a price above the {weight:.3e} the objective prices cost with itself,"
        " and is read with that weight added."
    )


def unscale_constraint_duals(n: pypsa.Network, constraint_factor: float) -> None:
    """Undo the scaling of `set_mga_constraints` on the multipliers of the cost rows."""
    gcs = n.global_constraints
    if gcs.empty:
        return

    cost_rows = gcs.index.str.startswith(NEAR_COST_OPTIMALITY)
    gcs.loc[cost_rows, "mu"] *= constraint_factor
