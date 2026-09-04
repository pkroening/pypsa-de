# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
"""
The rows holding a run near the cost optimum, and what a solved network says they cost.

`set_mga_constraints` writes one row per country and `annotate_cost_row` records
what is needed to read its multiplier back: `near_optimal_mu` is the rate the run
trades its objective for currency at, the scale every quantity the mga study
measures is on.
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


TOTAL_COST: str = "total"


EXPANSION_COST: str = "expansion"


COST_BASES: tuple[str, ...] = (TOTAL_COST, EXPANSION_COST)
"""The amounts of the cost optimum a slack is read as a share of, see `slack_base`."""


def near_optimal_mu(n: pypsa.Network) -> float:
    """
    Read the rate a solved network trades its objective for currency at.

    The scale everything the mga problem measures is on. Dividing a multiplier of the
    mga problem by it states the same quantity in currency again: a nodal price becomes
    a price per MWh, and the weight an objective puts on a decision variable becomes the
    premium per unit that makes the alternative the cost optimum of a market. Finke,
    Weber and Bertsch (2026), https://doi.org/10.1016/j.ejor.2026.03.032.

    What a run pays for a unit of capital is what stationarity puts on it: the
    multiplier of the cost row of the country, the weight the regularisation already
    prices cost with, see `regularise_with_cost`, and what the objective prices it with
    of its own accord, see `COST_OBJECTIVE`. Dividing by the multiplier alone overstates
    every price by the share the others carry, so all three are read and added.

    The capital layer is the one a price is read off: a system carrying no fuel prices
    a megawatt hour by what the capacity serving it costs, not by what it burns. An
    objective naming one layer of the cost and not the other, `min-capex` pricing
    capital and `min-opex` operation, leaves the two a factor apart, and what is read
    off the layer this rate does not belong to is out by it. Every other objective
    weighs the two alike and carries no such split.

    An objective that is itself the cost of the country prices it at one, and the rate
    stands on that whatever the budget does. Its row is slack by construction, a cost
    being minimized under a bound above its own minimum, and carries the multiplier of
    zero that goes with it; the bound is kept all the same, so that a level of evenness
    the budget cannot pay for comes back as an infeasibility rather than as a premium.

    A cost optimal run carries no such row and its multipliers are prices already, which
    is what the neutral factor of one stands for.

    A multiplier at zero is the answer wherever the budget buys no improvement any more,
    the feature held by a floor of its own rather than by what a euro can move. The row
    is then tight without carrying a price, an active constraint of multiplier zero, so
    a run cannot be told by whether its costs reach the bound. What passes for zero is
    written onto the row when the run is set up, see `MU_FLOOR`: below it a multiplier
    is either under what the solver tells apart from zero or under the weight the
    objective already prices cost with itself, and states nothing either way. The gate
    is on the multiplier alone: the weight is positive whatever the budget does, and a
    rate resting on it would price a run by the term that breaks its degeneracy rather
    than by its budget. A network solved before the rows carried their type or their
    reading is refused rather than mistaken for a cost optimal one.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    float
        Rate the objective is traded for currency at, in objective units per unit of
        currency, one on a cost optimal network and nan where the budget carries no
        price of its own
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
    The country a solved network is held near the cost optimum of.

    What `near_optimal_mu` states in currency and, with it, the one region of the run a
    price may be read for: a neighbour enters the objective only through the row
    bounding its own costs, see `set_mga_constraints`, so its multipliers come out on a
    scale of their own. A row over the whole network prices every country alike and
    names none, which is what the missing country stands for, and so does a cost optimal
    run carrying no row at all.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    str | None
        Country the run belongs to, none where every country is on the same scale
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty or home[0] == NEAR_COST_OPTIMALITY:
        return None

    return home[0].removeprefix(f"{NEAR_COST_OPTIMALITY}_")


def objective_scale(n: pypsa.Network) -> float:
    """
    The rate the objective of a solved network was normalised by.

    An objective whose coefficients say nothing about the units its quantity is measured
    in is divided by the rate it changes at before it is solved, see
    `build_equality_objective`, so that a share of it means the same as on an objective
    naming a capacity. What is measured off the solved network is on the scale of the
    quantity itself, so dividing it by this is what compares the two.

    A cost optimal run carries no cost row and no objective of its own to normalise,
    which is what the neutral factor of one stands for. A run whose row carries no scale
    was solved before it was written, and is refused the way `near_optimal_mu` refuses
    one: the four annotations of the row are written in one go, so a missing scale says
    the same as a missing floor, and a feature measured against an objective on another
    scale states a deviation that is all scale.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    float
        Rate the objective was divided by, one where it was left as it stands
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

    The share is of the value itself, whichever cost that value is: `cost_base` picks
    the quantity the row and its bound are both built from, see `slack_base`, so there
    is never a share of one amount granted on top of another.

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


def resolve_cost_base(cost_base: str | None) -> str:
    """
    Name the cost a run is held near the optimum of, defaulting to the whole of it.

    Parameters
    ----------
    cost_base : str | None
        One of `COST_BASES`, or None for `total`

    Returns
    -------
    str
        The name, checked against `COST_BASES`
    """
    base = TOTAL_COST if cost_base is None else str(cost_base)
    if base not in COST_BASES:
        raise ValueError(
            f"Unknown cost base {cost_base!r}, expected one of {list(COST_BASES)}."
        )
    return base


def slack_base(
    capex: pd.Series,
    opex: pd.Series,
    expanded_capex: pd.Series,
    cost_base: str | None,
) -> float:
    """
    The cost of the optimum a run is held near, and the amount its slack is a share of.

    `total` is the cost of the whole system, capital and operational, the fleet
    inherited from the horizons before included. Under myopic foresight most of that
    capital is sunk: what was built earlier is fixed for this horizon, so a share of it
    is a budget the run is handed for capacity it never had a say over, and the same
    slack buys a wider design the further into the pathway it is applied.

    `expansion` is what this horizon still decides, the operational cost and the capital
    cost of the capacity expanded on top of the fleet, `n.statistics.expanded_capex`.
    The budget is then a share of the decision rather than of its history, which is the
    tighter reading of near-optimality and the one comparable across horizons.

    The name picks the quantity on both sides at once: the row measures what the base
    names, see `sunk_cost`, and the bound is that same cost of the cost optimum with the
    slack on top. Naming one on the row and another on the budget would hold a run to
    the total cost of a pathway it is not on, its own inherited fleet charged against a
    bound read off a fleet that was never built, which is an amount of capital, not a
    deviation, see `set_mga_constraints`.

    Parameters
    ----------
    capex : pd.Series
        Capital cost of the cost-optimal run
    opex : pd.Series
        Operational cost of the cost-optimal run
    expanded_capex : pd.Series
        Capital cost of the capacity the cost-optimal run expanded
    cost_base : str | None
        One of `COST_BASES`, or None for `total`

    Returns
    -------
    float
        Cost of the optimum on the scale the base names
    """
    if resolve_cost_base(cost_base) == TOTAL_COST:
        return capex.sum() + opex.sum()
    return expanded_capex.sum() + opex.sum()


def sunk_cost(installed_capex: pd.Series, cost_base: str | None) -> float:
    """
    What the row leaves out of the capital cost of the network to be optimized.

    Nothing on `total`, whose row is the cost of the whole system. On `expansion` the
    capacity that already stands, `n.statistics.installed_capex` read off `p_nom` and so
    available before the network is solved: taking it off the capital cost leaves what
    this horizon adds, the counterpart of the `expanded_capex` the bound is read off.

    Subtracting it covers an extendable asset that carries capacity already, a line the
    horizon may widen but not tear down, whose existing width is no decision of its own
    and is not what `n.statistics.expanded_capex` counts either. A non-extendable asset
    cancels against its own capacity and drops out, which is what leaves the row over
    the expansion alone.

    Parameters
    ----------
    installed_capex : pd.Series
        Capital cost of the capacity standing in the network to be optimized
    cost_base : str | None
        One of `COST_BASES`, or None for `total`

    Returns
    -------
    float
        Amount to take off the capital cost of the row
    """
    if resolve_cost_base(cost_base) == TOTAL_COST:
        return 0.0
    return float(installed_capex.sum())


def set_mga_constraints(
    n: pypsa.Network,
    network_opt: str,
    country: str | None,
    slack: float,
    slack_foreign: float | None = None,
    constraint_factor: float | None = None,
    cost_base: str | None = None,
) -> None:
    """
    Constrain the system costs to stay within the slack around the cost optimum.

    The country the study is about gets one row over the cost `cost_base` names, bounded
    by that same cost of the cost optimum with `slack` on top, see `slack_base`. On
    `expansion` the capacity already standing is taken off the row as well as off the
    bound, see `sunk_cost`, so a run is held to what this horizon decides and is not
    charged for a fleet it inherited under an earlier budget. Charging it would measure
    the pathway against a cost optimum that never built that fleet, which reads a
    difference in capital as a deviation and turns a horizon infeasible the more its
    predecessors deviated. In every foreign country only dispatch is a decision, its
    capacities being fixed to the cost optimum, so those are bounded by
    `slack_foreign` rather than by `slack`. The two measure different things: `slack`
    is the room the country gets to deviate, `slack_foreign` is the room a neighbour
    needs to serve what the country shifts across the border. Tying them together caps
    a national objective by how much redispatch its neighbours can afford, which is not
    the near-optimality the study is about. Falls back to `slack` when the key is unset.

    A foreign row is its operational cost either way, which is already all its dispatch
    decides, so `cost_base` leaves it alone.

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

    Under perfect foresight a row holds a whole pathway rather than a horizon: both
    sides are summed over the investment periods the way the objective sums them, see
    `sum_over_periods`, so a pathway may spend earlier or later than the cost optimum
    as long as what it spends altogether stays within the slack.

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
    cost_base : str | None
        Cost of the country the row is built over and the slack is a share of, one of
        `COST_BASES`, or None for the total system cost
    """
    m = n.model

    factor = cost_row_factor(constraint_factor)
    slack_foreign = slack if slack_foreign is None else float(slack_foreign)

    def calc_bound(capex: pd.Series, opex: pd.Series, expanded: pd.Series) -> float:
        # On `total` this covers what is already built as well; that part is the
        # constant term of the expressions and linopy takes it off the bound when it
        # builds the row. On `expansion` `sunk_cost` takes it off the row instead
        bound = slack_base(capex, opex, expanded, cost_base)
        if bound < 0:
            raise ValueError("Near cost optimal bound is negative.")
        logger.info(
            f"Slack of {slack} on the {resolve_cost_base(cost_base)} cost of "
            f"{bound:.3e} EUR/a."
        )
        return add_headroom(bound, slack)

    # Get cost-optimal network and values
    n_opt = pypsa.Network(network_opt)
    stats = dict(groupby=country_grouper, aggregate_across_components=True)
    capex = sum_over_periods(n_opt.statistics.capex(**stats), n_opt)
    opex = sum_over_periods(n_opt.statistics.opex(**stats), n_opt)
    expanded_capex = sum_over_periods(n_opt.statistics.expanded_capex(**stats), n_opt)

    # Read off the network to be optimized, not off the cost optimum: the fleet a
    # pathway carries is its own, see `sunk_cost`
    installed_capex = sum_over_periods(n.statistics.installed_capex(**stats), n)

    # Costs of the network to be optimized, grouped like the statistics above
    capex_expr = build_cost_expression(n, "capex")
    opex_expr = build_cost_expression(n, "opex")

    # Check whether to split by country
    if country:
        capex_home, _ = split_df_by_country(capex, country)
        opex_home, opex_foreign = split_df_by_country(opex, country)
        expanded_home, _ = split_df_by_country(expanded_capex, country)
        installed_home, _ = split_df_by_country(installed_capex, country)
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
                capex_expr_home.sum()
                + opex_expr_home.sum()
                - sunk_cost(installed_home, cost_base),
                calc_bound(capex_home, opex_home, expanded_home),
                NEAR_COST_OPTIMALITY,
            )
        }

        for foreign, expr in group_expression_by_country(opex_expr_foreign).items():
            if not foreign:
                continue
            bound = opex_foreign.get(foreign, 0.0)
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
                capex_expr.sum()
                + opex_expr.sum()
                - sunk_cost(installed_capex, cost_base),
                calc_bound(capex, opex, expanded_capex),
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
