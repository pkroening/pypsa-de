# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
"""
The feature every carrier weight of the mga config makes without a family of its own.

A weighted feature is the sum of what the components of a country carry, the
capacities and the flows the config names. `objective_weights` puts the weights on
the variables of the model and `weighted_contributions` reads the same weights off
a solved network, so that what a run is optimized for is what is reported for it.
A capacity counts as it stands, existing and built alike; the model holds a variable
of what it may build alone, so an objective moves that part and the rest is a
constant it takes none of. A weight on a flow makes the objective an activity one, which Lau et al. (2024),
https://doi.org/10.1088/2753-3751/ad7d10, find does not keep the least-cost
dispatch; `evaluate_cost_recovery` reads it as a premium per unit delivered.
"""

import pandas as pd
import pypsa
from linopy import merge
from linopy.expressions import LinearExpression

from scripts.mga.features.imports import (
    COMMODITY,
    GROSS,
    import_weights,
    measures_imports,
    netting_groups,
    parse_netting,
)
from scripts.mga.labels import DYNAMIC, INDEX, STATIC
from scripts.mga.periods import weigh_snapshots
from scripts.mga.weights import carrier_weights, port_weights, solved_values
from scripts.regional.components import in_country


def objective_weights(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    imports: bool = False,
    groupers: dict[str, pd.Series] | None = None,
    decisions: bool = True,
) -> dict[tuple[str, str, str], pd.Series]:
    """
    Spread the carrier weights of the mga config over the components.

    An import feature is spread by its family, over the connectors crossing the border
    and what is bought outside the model, see `import_weights`; everything else
    weights components by their carrier.

    A weight on the flow at a port is moved over to the variable that flow follows and
    is scaled by the efficiency of the port, see `port_weights`. Weights meeting on the
    same variable that way are added up.

    Only the country is measured. Capacities abroad are fixed to the cost optimum
    anyway, but their dispatch stays free, so without the restriction a national
    objective would be met by redispatching the rest of the model.

    A capacity is weighted as it stands, or only where the model decides on it, which
    is what an objective moves and what a premium is charged on, see `decisions`.

    Components left without a weight, by their carrier or by the region, are dropped
    rather than carried along at zero: they would add nothing but one variable per
    snapshot to the positive part an import objective is taken over. A component that is
    switched off is dropped the same way, the model holding no variable of it at all.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    weights_config : dict
        Weights per component, see `get_objective_weights`
    country : str | None
        Country the study is about, or None for a study without one
    imports : bool
        Whether the weights define what enters the country, see `import_weights`
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place
    decisions : bool
        Whether a capacity is weighted only where it is extendable, the part the model
        holds a variable of, rather than as it stands

    Returns
    -------
    dict[tuple[str, str, str], pd.Series]
        Weight per component, keyed by attribute kind, component class and the variable
        the weight applies to
    """
    if imports:
        return import_weights(n, weights_config, country, groupers)

    unknown = set(weights_config) - {STATIC, DYNAMIC}
    if unknown:
        raise ValueError(
            f"Weights are split into the {STATIC} and {DYNAMIC} attributes of a "
            f"component, in the terms pypsa keeps them in, not into {sorted(unknown)}."
        )

    weights = {}
    for kind in (STATIC, DYNAMIC):
        for component, attrs in (weights_config.get(kind) or {}).items():
            comp = n.components[component]
            static = comp.static
            active = static.index.isin(comp.active_assets)
            home = in_country(n, component, country, groupers)
            for attr, carriers in (attrs or {}).items():
                w = carrier_weights(static, carriers)
                if kind == STATIC and decisions:
                    w = w.where(static.index.isin(comp.extendables), 0.0)
                # The dispatch of an asset is only part of a national objective inside
                # the country
                w = w.where(home & active, 0.0)
                w = w[w != 0]
                if w.empty:
                    continue

                if kind == DYNAMIC:
                    attr, w = port_weights(n, component, attr, w)

                key = (kind, component, attr)
                if key in weights:
                    w = w.add(weights[key], fill_value=0.0)
                weights[key] = w

    return weights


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

    An import objective counts what enters the country and nothing of what leaves it,
    which a variable bounding the weighted flows from below stands for. What is
    bounded together is named by the objective: every component on its own, the
    components carrying one commodity, or all of them, see `netting_groups`.

    A flow is summed over the whole pathway under the years every investment period
    stands for, see `weigh_snapshots`, so that a period counts for as long as it lasts
    rather than for the representative year it is solved over. A capacity is left as it
    stands: a decision to build is taken once, in the period it is taken, whatever the
    asset then goes on to serve. The positive part of an import is taken per snapshot as
    ever, the years scaling every side of that bound alike.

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
    netting = GROSS
    if minimize_imports:
        netting = parse_netting(alternative_objective)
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

    terms, grouped = [], {}
    for (_, component, attr), w in weights.items():
        variable = m[f"{component}-{attr}"]
        w = w.reindex(variable.indexes["name"], fill_value=0)
        w = w[w != 0]
        if w.empty:
            continue
        expr = variable.sel(name=w.index) * w
        if "snapshot" in variable.dims:
            expr = expr * weigh_snapshots(n)
        expr = expr * sense

        groups = netting_groups(n, component, netting, weights_config)
        if groups is None:
            terms.append(expr)
            continue

        # A netting bounds the flows of a group where they meet rather than one by
        # one, so they are added up over the country before the positive part below
        members = groups[w.index]
        for group, names in members.groupby(members):
            grouped.setdefault(group, []).append(expr.sel(name=names.index).sum("name"))

    if not terms and not grouped:
        raise ValueError(
            f"None of the weights of {alternative_objective} apply to a component "
            "of the network, inside the country."
        )

    if grouped:
        # One expression per group, on a dimension of its own
        commodities = pd.Index(sorted(grouped), name=COMMODITY)
        new_obj = merge(
            [merge(grouped[c], join="outer") for c in commodities], dim=COMMODITY
        ).assign_coords({COMMODITY: commodities})
    else:
        # Merged over the union of the components, linopy overriding the names of all
        # but the first where the component classes happen to carry equally many of them
        new_obj = merge(terms, join="outer")

    if minimize_imports:
        # Count only the positive part of every flow, so that what leaves the country
        # cannot pay for what enters it beyond the group the netting cancels within
        imports = m.add_variables(name="imports", coords=new_obj.coords, lower=0)
        m.add_constraints(new_obj - imports <= 0, name="imports_sign")
        new_obj = imports.sum()

    return new_obj


def weighted_contributions(
    n: pypsa.Network,
    weights_config: dict,
    feature: str,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
    decisions: bool = False,
) -> pd.Series:
    """
    Measure what every component contributes to a quantity defined by carrier weights.

    A capacity is read as it stands unless `decisions` asks for what the model decided
    on, the counterpart of the objective, see `objective_weights`.

    Import features count only the positive part of every flow, taken per snapshot
    over whatever the netting of the feature cancels within, the way
    `build_weighted_objective` bounds the flows. A netting leaves a group of
    components where a gross count leaves one, and what it drops is the snapshots the
    group takes nothing in: what every component of a group carries in the remaining
    ones is what it contributes, an export counting against its group as it does in
    the objective. The two come to the same total, the group being what is netted, and
    the components keep an account of their own, which `evaluate_cost_recovery` reads
    the premium of an objective off.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Weights per component, of a feature or of an objective function
    feature : str
        Name of the feature or of the objective function measuring it, which says
        whether the weights count what crosses the border and how it is netted
    country : str | None
        Country to measure, or None to measure the whole network
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place
    decisions : bool
        Whether a capacity counts only where the model decided on it

    Returns
    -------
    pd.Series
        Contribution per component class and component
    """
    imports = measures_imports(feature)
    netting = parse_netting(feature) if imports else GROSS

    weights = objective_weights(
        n, weights_config, country, imports, groupers, decisions
    )

    contributions = []
    flows, classes = [], []
    for (kind, component, attr), w in weights.items():
        values = solved_values(n, component, attr, kind)
        if kind == STATIC:
            contributions.append(
                pd.concat({component: values[w.index] * w}, names=INDEX)
            )
            continue

        flows.append(
            values[w.index]
            .mul(w, axis="columns")
            .mul(n.snapshot_weightings.objective, axis="index")
        )
        classes.append(component)

    if flows:
        flows = pd.concat(flows, axis="columns", keys=classes, names=INDEX, sort=False)
        if imports:
            # A component weighted twice contributes to the same flow, so the positive
            # part is taken once the weights it carries are added up
            if flows.columns.has_duplicates:
                flows = flows.T.groupby(level=INDEX).sum().T
            if netting == GROSS:
                flows = flows.clip(lower=0)
            else:
                # A netted group takes nothing in the snapshots its flows cancel in,
                # and what its components carry in the others is what they contribute,
                # an export counting against the group the way the objective nets it
                groups = pd.concat(
                    {
                        component: netting_groups(n, component, netting, weights_config)
                        for component in flows.columns.unique(level=INDEX[0])
                    },
                    names=INDEX,
                ).reindex(flows.columns)
                netted = flows.T.groupby(groups).transform("sum").T
                flows = flows.where(netted > 0, 0.0)
        contributions.append(flows.sum())

    if not contributions:
        return pd.Series(dtype=float)

    return pd.concat(contributions).groupby(level=INDEX).sum()
