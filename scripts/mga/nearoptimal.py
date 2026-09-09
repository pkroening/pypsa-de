# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
"""
The near cost optimal rows a run is held by, and how their multipliers are read back.

The cost bound is the one of modelling to generate alternatives, DeCarolis et al.
(2011), https://doi.org/10.1016/j.eneco.2010.05.002, drawn around the cost optimum the
way Neumann and Brown (2021) draw the near-optimal feasible space,
https://doi.org/10.1016/j.epsr.2020.106690; a myopic pathway is held per horizon as in
van Greevenbroek et al. (2025), https://doi.org/10.1016/j.joule.2025.101974. On the
slack levels found adequate: Trutnevyte (2016),
https://doi.org/10.1016/j.energy.2016.03.038, and Fossas-Tenas et al. (2026),
https://doi.org/10.1016/j.energy.2026.141552.
"""

import logging

import pandas as pd
import pypsa

from scripts.mga.features.cost import build_cost_expression
from scripts.mga.periods import sum_over_periods
from scripts.regional.components import country_grouper
from scripts.regional.split import (
    group_expression_by_country,
    split_df_by_country,
    split_expression_by_country,
)

logger = logging.getLogger(__name__)


NEAR_COST_OPTIMALITY: str = "near_cost_optimality"


FOREIGN_COST_OPTIMALITY: str = f"{NEAR_COST_OPTIMALITY}_foreign"


MU_FLOOR: str = "mu_floor"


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

    A multiplier under `MU_FLOOR`, written onto the row when the run is set up, states
    nothing: the budget then buys no improvement and the feature is held by a floor of
    its own, so nan is returned. A network solved before the row carried its type or its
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
            f"A run is held near the cost optimum by one row of its own country, not "
            f"by {list(home)}."
        )

    unread = [
        column
        for column in (MU_FLOOR, COST_WEIGHT, COST_OBJECTIVE)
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
    floor = float(rows.at[home[0], MU_FLOOR])
    if not priced and not mu > floor:
        logger.warning(
            f"The near optimal cost row {home[0]} carries the multiplier {mu:.3e}, "
            f"which does not stand out against the {floor:.3e} it has to: the budget "
            "is not what holds this run, whether or not its costs reach the bound, so "
            "there is no rate to state anything of it in currency at."
        )
        return float("nan")

    return float(priced + mu + rows.at[home[0], COST_WEIGHT])


def near_optimal_country(n: pypsa.Network) -> str | None:
    """
    The country a solved network is held near the cost optimum of, the one region a
    price may be read for, see `near_optimal_mu`: a neighbour enters the objective only
    through the row bounding its own costs, see `set_mga_constraints`, and comes out on
    a scale of its own. None where every country is on one scale, under a row over the
    whole network or on a cost optimal run.
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty or home[0] == NEAR_COST_OPTIMALITY:
        return None

    return home[0].removeprefix(f"{NEAR_COST_OPTIMALITY}_")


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
    The slack of one horizon of a myopic pathway: `slack_initial_fraction` of the
    nominal slack at the first horizon, rising linearly to the full slack at the last,
    so that an early horizon neither leans into one technology nor turns infeasible.
    """
    planning_horizon_frac = (current_horizon - min(planning_horizons)) / (
        max(planning_horizons) - min(planning_horizons)
    )
    slack = slack_nom * (
        slack_initial_fraction + (1 - slack_initial_fraction) * planning_horizon_frac
    )
    logger.info(f"Slack for horizon {current_horizon}: {slack}")

    return slack


def set_mga_constraints(
    n: pypsa.Network,
    network_opt: str,
    country: str | None,
    slack: float,
    slack_foreign: float | None,
    constraint_factor: float,
) -> None:
    """
    Hold the costs within the slack around the cost optimum, one row per country.

    The cost optimal network is opened here and dropped again rather than held next to
    the model, so the file is read twice, once more by `fix_foreign_countries`. The
    country gets `slack` on its capital and operational cost, every neighbour
    `slack_foreign` on its operational cost alone, its capacities being fixed already;
    without a country one row bounds the whole network. The rows are scaled by
    `constraint_factor` against a large right hand side, the bound recorded on the
    GlobalConstraint staying unscaled, see `unscale_constraint_duals`.
    """
    m = n.model

    slack_foreign = slack if slack_foreign is None else float(slack_foreign)

    def calc_cost_bound(capex: pd.Series, opex: pd.Series, slack: float) -> float:
        base = capex.sum() + opex.sum()
        bound = base * (1 + slack)
        if bound < 0:
            raise ValueError("Near cost optimal bound is negative.")
        return bound

    # Get cost-optimal network and values
    n_opt = pypsa.Network(network_opt)
    stats = dict(groupby=country_grouper, aggregate_across_components=True)
    capex_opt = sum_over_periods(n_opt.statistics.capex(**stats), n_opt)
    opex_opt = sum_over_periods(n_opt.statistics.opex(**stats), n_opt)

    # Costs of the network to be optimized
    capex_expr = build_cost_expression(n, "capex")
    opex_expr = build_cost_expression(n, "opex")

    if country:
        # Cost-optimal split
        capex_opt_home, capex_opt_foreign = split_df_by_country(capex_opt, country)
        opex_opt_home, opex_opt_foreign = split_df_by_country(opex_opt, country)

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

        constraints = {
            f"{NEAR_COST_OPTIMALITY}_{country}": (
                capex_expr_home.sum() + opex_expr_home.sum(),
                calc_cost_bound(capex_opt_home, opex_opt_home, slack),
                NEAR_COST_OPTIMALITY,
            )
        }

        for foreign, expr in group_expression_by_country(opex_expr_foreign).items():
            if not foreign:
                continue
            constraints[f"{NEAR_COST_OPTIMALITY}_{foreign}"] = (
                expr,
                calc_cost_bound(
                    pd.Series(0),  # just on opex
                    opex_opt_foreign.get(foreign, pd.Series(0)),
                    slack_foreign,
                ),
                FOREIGN_COST_OPTIMALITY,
            )
    else:
        constraints = {
            NEAR_COST_OPTIMALITY: (
                capex_expr.sum() + opex_expr.sum(),
                calc_cost_bound(capex_opt, opex_opt, slack),
                NEAR_COST_OPTIMALITY,
            )
        }

    del n_opt

    for cname, (expr, obj_bound, ctype) in constraints.items():
        # Add globalconstraint object so dual variable can be registered
        if cname not in n.global_constraints.index:
            n.add(
                "GlobalConstraint",
                name=cname,
                type=ctype,
                sense="<=",
                constant=obj_bound,
            )
        # The rows are scaled by `constraint_factor` to avoid large right hand side:
        # <https://support.gurobi.com/hc/en-us/articles/41980341859473-What-does-Model-contains-large-matrix-coefficient-range-objective-coefficients-rhs-bounds-mean>.
        # The bound recorded on the GlobalConstraint stays unscaled, its dual does not: `mu` is off by 1/factor.
        m.add_constraints(
            constraint_factor * expr <= constraint_factor * obj_bound,
            name=f"GlobalConstraint-{cname}",
        )


def annotate_cost_row(
    n: pypsa.Network,
    tolerance: float,
    constraint_factor: float,
    annotations: dict[str, float],
) -> None:
    """
    Record on the cost row of the country how its multiplier is to be read, see
    `near_optimal_mu`: `COST_WEIGHT`, what the regularisation prices cost with,
    `COST_OBJECTIVE`, what the objective prices the cost of the country with itself,
    one on a range run, `OBJECTIVE_SCALE`, and `MU_FLOOR`, what the multiplier has to
    stand out against before it is read at all. The floor is the larger of the reduced cost the solver
    resolves, `tolerance` times the factor the row is scaled by, under which the sign of
    a multiplier is a coin toss, and the weight itself, under which the budget moves the
    design less than the term breaking its degeneracy does. An objective holding the
    cost of the country is read whatever the floor says, the rate resting on the
    objective rather than on the budget.
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty:
        return

    weight = annotations[COST_WEIGHT]
    floor = max(tolerance * constraint_factor, weight)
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


def unscale_constraint_duals(n: pypsa.Network, constraint_factor: float) -> None:
    """Undo the scaling of `set_mga_constraints` on the multipliers of the cost rows."""
    gcs = n.global_constraints
    if gcs.empty:
        return

    cost_rows = gcs.index.str.startswith(NEAR_COST_OPTIMALITY)
    gcs.loc[cost_rows, "mu"] *= constraint_factor
