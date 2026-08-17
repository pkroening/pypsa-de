# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
import logging
from collections import defaultdict

import pandas as pd
import pypsa
from linopy import LinearExpression, merge
from pypsa.descriptors import nominal_attrs

from scripts._regional import (
    build_co2_expression,
    country_grouper,
    get_cross_border_components,
    group_expression_by_country,
    split_df_by_country,
    split_expression_by_country,
)

logger = logging.getLogger(__name__)
pypsa.network.power_flow.logger.setLevel(logging.WARNING)

NEAR_COST_OPTIMALITY: str = "near_cost_optimality"
NO_CO2_LEAKAGE: str = "no_co2_leakage"
NO_COUNTRY: str = "no_country"


def parse_optimization_sense(alternative_objective: str) -> int:
    """
    Parse the optimization sense of an alternate objective function.

    Parameters
    ----------
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-capex"

    Returns
    -------
    int
        +1 for minimization, -1 for maximization
    """
    sense = alternative_objective.split(sep="-")[0]
    if sense.startswith("min"):
        return +1
    if sense.startswith("max"):
        return -1
    raise ValueError(f"Could not parse optimization sense {sense}")


def build_cost_expression(
    n: pypsa.Network,
    cost_type: str,
) -> LinearExpression:
    """
    Build the capital or operational expenditures of the network as a linear expression.

    The counterpart of `n.statistics.capex`/`n.statistics.opex`, grouped by country in
    the same way, see `country_grouper`. Capex of non-extendable components only enters
    as a constant term and is dropped, see `non_extendable_capex`.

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
    return getattr(n.optimize.expressions, cost_type)(
        groupby=country_grouper
    ).reset_const()


def non_extendable_capex(n: pypsa.Network) -> pd.Series:
    """
    Calculate the capital expenditures of non-extendable components, grouped by country.

    This is the share of `n.statistics.capex` that is constant during optimization and
    therefore not part of `build_cost_expression`. It has to be calculated here rather
    than read off the expression: `n.optimize.expressions.capex` aligns the fixed
    capacities with the extendable variables, whose indexes are disjoint, so the
    constant silently drops out for every component class that has extendable members.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized

    Returns
    -------
    pd.Series
        Capital expenditures per country
    """
    capex = []
    for component, attr in nominal_attrs.items():
        static = n.components[component].static
        if static.empty:
            continue
        fixed = static[~static[f"{attr}_extendable"]]
        country = country_grouper(n, component)[fixed.index]
        capex.append((fixed[attr] * fixed["capital_cost"]).groupby(country).sum())

    return pd.concat(capex)


def build_cost_objective(
    n: pypsa.Network,
    mga_config: dict,
    cost_type: str,
    sense: int,
) -> LinearExpression:
    """
    Build an objective function for capital or operational expenditures.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    mga_config : dict
        Configuration for mga study
    cost_type : str
        Either "capex" or "opex"
    sense : int
        Optimization sense of alternate objective function

    Returns
    -------
    LinearExpression
        Alternate objective function
    """
    expr = build_cost_expression(n, cost_type)

    country = mga_config.get("country", None)
    if country:
        expr, _ = split_expression_by_country(expr, country)

    return expr.sum() * sense


def build_co2_objective(
    n: pypsa.Network,
    mga_config: dict,
    objective: str,
    sense: int,
) -> LinearExpression:
    """
    Build an objective function for the CO2 emitted into the atmosphere.

    `co2_emissions` measures the country alone, for the reason given in
    `build_weighted_objective`. That is the country's own emissions and nothing else:
    the network-wide CO2 limit frees whatever the country saves, so the rest of the
    model may emit it instead, which `set_mga_constraint` can rule out.

    `co2_emissions_total` measures the whole network, which has no such leak. It
    rewards the rest of the model for redispatching too, though, so what it reports is
    no longer the doing of the country alone.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    mga_config : dict
        Configuration for mga study
    objective : str
        Either "co2_emissions" or "co2_emissions_total"
    sense : int
        Optimization sense of alternate objective function

    Returns
    -------
    LinearExpression
        Alternate objective function
    """
    expr = build_co2_expression(n)

    country = mga_config.get("country", None)
    if country and objective != "co2_emissions_total":
        expr, _ = split_expression_by_country(expr, country)

    return expr.sum() * sense


def carrier_weights(static: pd.DataFrame, carriers: dict | None) -> pd.Series:
    """
    Spread the carrier weights of the mga config over the components.

    Parameters
    ----------
    static : pd.DataFrame
        Static data of the component class
    carriers : dict | None
        Weight per carrier, or None to weight nothing

    Returns
    -------
    pd.Series
        Weight per component
    """
    weights = pd.Series(0.0, index=static.index)
    for carrier, const in (carriers or {}).items():
        weights[static["carrier"] == carrier] = const

    return weights


def in_country(n: pypsa.Network, component: str, country: str | None) -> pd.Series:
    """
    Mask of the components that sit in the country.

    Grouped the same way the costs are, see `country_grouper`.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    component : str
        Name of the component class
    country : str | None
        Country the study is about, or None for a study without one

    Returns
    -------
    pd.Series
        Whether the component belongs to the country, all True if there is none
    """
    if not country:
        return pd.Series(True, index=n.components[component].static.index)

    return country_grouper(n, component) == country


def import_direction(
    n: pypsa.Network,
    component: str,
    country: str | None,
    cross_border: dict[str, pd.Series],
) -> pd.Series:
    """
    Weight of a connector by the direction it carries an import in.

    Connectors are counted by the direction they cross the border in, see
    `get_cross_border_components`.

    A fuel bought outside the model crosses no border: its connector hangs off the
    atmosphere it takes the embedded carbon from, which belongs to no country, and
    reading a direction off that would make every foreign import an export of the
    country. Such a connector counts wherever it arrives in the country instead.
    Its flow is measured at the same atmospheric port, so the efficiency turns it
    into the energy delivered, the way the import limit reads these links.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    component : str
        Name of the component class
    country : str | None
        Country the study is about, or None for a study without one
    cross_border : dict[str, pd.Series]
        Sign per component, as returned by `get_cross_border_components`

    Returns
    -------
    pd.Series
        Weight per component
    """
    static = n.components[component].static
    direction = cross_border[component].astype(float)

    external = static["carrier"].str.contains("import", na=False)
    if not external.any():
        return direction

    arriving = in_country(n, component, country) * static["efficiency"]

    return direction.where(~external, arriving)


def build_weighted_objective(
    n: pypsa.Network,
    mga_config: dict,
    alternative_objective: str,
    sense: int,
) -> LinearExpression:
    """
    Build an objective function from the carrier weights given in the mga config.

    Import objectives weight the connectors crossing the border by their direction,
    everything else weights components by their carrier. A fuel bought outside the
    model crosses no border and is counted where it arrives, see `import_direction`.

    Only the country is measured. Capacities abroad are fixed to the cost optimum
    anyway, but their dispatch stays free, so without the restriction a national
    objective would be met by redispatching the rest of the model.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    mga_config : dict
        Configuration for mga study
    alternative_objective : str
        Name of the alternate objective function
    sense : int
        Optimization sense of alternate objective function

    Returns
    -------
    LinearExpression
        Alternate objective function
    """
    m = n.model
    weights_config = mga_config["alternative_objectives"][alternative_objective][
        "weights"
    ]

    country = mga_config.get("country", None)

    minimize_imports = "import" in alternative_objective
    cross_border = None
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
        cross_border = get_cross_border_components(country, n)

    weights = defaultdict(dict)

    for component, attrs in weights_config.get("static", {}).items():
        static = n.components[component].static
        extendable = static[f"{nominal_attrs[component]}_extendable"]
        home = in_country(n, component, country)
        for attr, carriers in attrs.items():
            weights[component][attr] = carrier_weights(static, carriers).where(
                extendable & home, 0.0
            )

    for component, attrs in weights_config.get("varying", {}).items():
        static = n.components[component].static
        for attr, carriers in attrs.items():
            w = carrier_weights(static, carriers)
            if cross_border is not None and component in cross_border:
                direction = import_direction(n, component, country, cross_border)
                w = direction * (w if carriers else 1.0)
            else:
                # Whatever is not a connector counts where it sits: the primary energy
                # a country buys for itself is an import, and the dispatch of an asset
                # is only part of a national objective inside the country
                w = w.where(in_country(n, component, country), 0.0)
            weights[component][attr] = w

    terms = []
    for component, attrs in weights.items():
        for attr, w in attrs.items():
            variable = m[f"{component}-{attr}"]
            # Components left without a weight, by their carrier or by the region, are
            # dropped rather than carried along at zero: they would add nothing to the
            # objective but one variable per snapshot to the positive part taken below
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

    new_obj = merge(terms)

    if minimize_imports:
        # Count only the positive part of every flow, so that exports on one
        # connector cannot offset imports on another
        imports = m.add_variables(name="imports", coords=new_obj.coords, lower=0)
        m.add_constraints(new_obj - imports <= 0, name="imports_sign")
        new_obj = imports.sum()

    return new_obj


def set_mga_objective(
    n: pypsa.Network,
    mga_config: dict,
    alternative_objective: str,
) -> None:
    """
    Set the new objective function for modelling to generate alternatives.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    mga_config : dict
        Configuration for mga study
    alternative_objective : str
        Name of the alternate objective function
    """
    sense = parse_optimization_sense(alternative_objective)
    objective = alternative_objective.split(sep="-", maxsplit=1)[-1]

    if objective in ("capex", "opex"):
        n.model.objective = build_cost_objective(n, mga_config, objective, sense)
    elif objective in ("co2_emissions", "co2_emissions_total"):
        n.model.objective = build_co2_objective(n, mga_config, objective, sense)
    else:
        n.model.objective = build_weighted_objective(
            n, mga_config, alternative_objective, sense
        )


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


def constraint_factors(mga_config: dict) -> dict[str, float]:
    """
    Row scaling of the near-optimal constraints, one factor per quantity measured.

    The cost rows span marginal to capital costs over a right hand side of the order
    of the system cost and have to be scaled down. The emission row is a different
    quantity in a different unit, already close to unity, so it defaults to no scaling:
    a factor small enough for the costs drags it below the feasibility tolerance of the
    solver, where the rest of the model stops seeing it.

    Parameters
    ----------
    mga_config : dict
        Configuration for mga study

    Returns
    -------
    dict[str, float]
        Factor per quantity, "costs" and "co2"
    """
    return {"costs": 2e-3, "co2": 1.0} | mga_config.get("constraint_factor", {})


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


def set_mga_constraint(
    n: pypsa.Network,
    snakemake,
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
    the same reason. Emissions keep a bound of their own, see below.

    With `co2_constraint: slack` the emissions of every foreign country are held near
    their cost-optimal level on top. A national objective can otherwise be met by
    shifting emissions rather than avoiding them: the network-wide CO2 limit frees
    whatever the country saves and the rest of the model, free to redispatch within its
    share of the slack, may take it up. The bound is one-sided, so it rules out the leak
    a `min-` objective causes, not the mirror image of a `max-` one. It narrows the
    near-optimal space for every objective alike, which keeps them comparable.

    `co2_constraint: regional` closes the same leak at its source instead, by giving
    every country a CO2 budget of its own, see `add_national_co2_limits`. Nothing is
    freed for a neighbour to take up, so no row is needed here.

    The rows are scaled by `constraint_factors` to avoid large right hand side:
    <https://support.gurobi.com/hc/en-us/articles/41980341859473-What-does-Model-contains-large-matrix-coefficient-range-objective-coefficients-rhs-bounds-mean>.
    The bound recorded on the GlobalConstraint stays unscaled, its dual does not: `mu` is off by 1/factor.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    snakemake
    """
    m = n.model

    factors = constraint_factors(snakemake.params.mga)
    slack = float(snakemake.wildcards.slack)
    if snakemake.params.foresight == "myopic":
        slack = calculate_slack_myopic(
            slack,
            snakemake.params.mga.get("slack_initial_fraction", 1.0),
            int(snakemake.wildcards.planning_horizons),
            snakemake.params.planning_horizons,
        )

    slack_foreign = snakemake.params.mga.get("slack_foreign", None)
    if slack_foreign is None:
        slack_foreign = slack
    else:
        slack_foreign = float(slack_foreign)

    def calc_bound(capex: pd.Series, opex: pd.Series, capex_const: pd.Series) -> float:
        # The expressions cover extendable capacities only, so the constant capex of the
        # non-extendable components is subtracted from the bound instead
        bound = (1 + slack) * (capex.sum() + opex.sum()) - capex_const.sum()
        if bound < 0:
            raise ValueError("Near cost optimal bound is negative.")
        return bound

    # Get cost-optimal network and values
    n_opt = pypsa.Network(snakemake.input.network_opt)
    capex = n_opt.statistics.capex(groupby=country_grouper, groupby_method="sum")
    opex = n_opt.statistics.opex(groupby=country_grouper, groupby_method="sum")

    # Costs of the network to be optimized, grouped like the statistics above
    capex_expr = build_cost_expression(n, "capex")
    opex_expr = build_cost_expression(n, "opex")
    capex_const = non_extendable_capex(n)

    # Check whether to split by country
    country = snakemake.params.mga.get("country", None)
    if country:
        capex_home, _ = split_df_by_country(capex, country)
        opex_home, opex_foreign = split_df_by_country(opex, country)
        capex_const_home, _ = split_df_by_country(capex_const, country)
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
                calc_bound(capex_home, opex_home, capex_const_home),
                factors["costs"],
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
                factors["costs"],
            )

        if snakemake.params.mga.get("co2_constraint", "none") == "slack":
            co2 = n_opt.statistics.energy_balance(
                components=["Link"], bus_carrier="co2", groupby=country_grouper
            )
            _, co2_foreign = split_df_by_country(co2, country)
            _, co2_expr_foreign = split_expression_by_country(
                build_co2_expression(n), country
            )
            co2_foreign_opt = co2_foreign.groupby(level="country").sum()
            for foreign, expr in group_expression_by_country(co2_expr_foreign).items():
                constraints[f"{NO_CO2_LEAKAGE}_{foreign or NO_COUNTRY}"] = (
                    expr,
                    add_headroom(co2_foreign_opt.get(foreign, 0.0), slack_foreign),
                    factors["co2"],
                )
    else:
        constraints = {
            NEAR_COST_OPTIMALITY: (
                capex_expr.sum() + opex_expr.sum(),
                calc_bound(capex, opex, capex_const),
                factors["costs"],
            )
        }

    del n_opt

    for cname, (expr, obj_bound, factor) in constraints.items():
        # Add globalconstraint object so dual variable can be registered (if it doesn't already exist)
        if cname not in n.global_constraints.index:
            n.add(
                "GlobalConstraint",
                name=cname,
                type=cname,
                sense="<=",
                constant=obj_bound,
            )
        m.add_constraints(
            factor * expr <= factor * obj_bound, name=f"GlobalConstraint-{cname}"
        )


def unscale_constraint_duals(n: pypsa.Network, mga_config: dict) -> None:
    """
    Undo the scaling of `set_mga_constraint` on the shadow prices.

    `mu` is a price per unit of the right hand side, so scaling a row by its factor
    inflates it by the inverse. Each row is undone with the factor it went in with, see
    `constraint_factors`. No-op on networks without a cost constraint.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    mga_config : dict
        Configuration for mga study
    """
    gcs = n.global_constraints
    if gcs.empty:
        return

    factors = constraint_factors(mga_config)
    for prefix, quantity in ((NEAR_COST_OPTIMALITY, "costs"), (NO_CO2_LEAKAGE, "co2")):
        gcs.loc[gcs.index.str.startswith(prefix), "mu"] *= factors[quantity]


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
    set_mga_constraint(n, snakemake)
    set_mga_objective(
        n, snakemake.params.mga, snakemake.wildcards.alternative_objectives
    )
