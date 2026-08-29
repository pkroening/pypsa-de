# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
"""
The feature every carrier weight of the mga config makes without a family of its own.

A weighted feature is the sum of what the components of a country carry, the
capacities and the flows the config names. `objective_weights` puts the weights on
the variables of the model and `weighted_contributions` reads the same weights off
a solved network, so that what a run is optimized for is what is reported for it.
"""

import pandas as pd
import pypsa
from linopy import merge
from linopy.expressions import LinearExpression

from scripts.mga.features.imports import import_direction, measures_imports
from scripts.mga.labels import DYNAMIC, INDEX, STATIC
from scripts.mga.weights import carrier_weights, port_weights, solved_values
from scripts.regional.components import get_cross_border_components, in_country


def objective_weights(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    imports: bool = False,
    groupers: dict[str, pd.Series] | None = None,
) -> dict[tuple[str, str, str], pd.Series]:
    """
    Spread the carrier weights of the mga config over the decision variables.

    Import features weight the connectors crossing the border by their direction,
    everything else weights components by their carrier. A fuel bought outside the
    model crosses no border and is counted where it arrives, see `import_direction`.

    A weight on the flow at a port is moved over to the variable that flow follows and
    is scaled by the efficiency of the port, see `port_weights`. Weights meeting on the
    same variable that way are added up.

    Only the country is measured. Capacities abroad are fixed to the cost optimum
    anyway, but their dispatch stays free, so without the restriction a national
    objective would be met by redispatching the rest of the model.

    Components left without a weight, by their carrier or by the region, are dropped
    rather than carried along at zero: they would add nothing but one variable per
    snapshot to the positive part an import objective is taken over.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    weights_config : dict
        Weights per component, see `get_objective_weights`
    country : str | None
        Country the study is about, or None for a study without one
    imports : bool
        Whether to count the connectors crossing the border by their direction
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    Returns
    -------
    dict[tuple[str, str, str], pd.Series]
        Weight per component, keyed by attribute kind, component class and the variable
        the weight applies to
    """
    unknown = set(weights_config) - {STATIC, DYNAMIC}
    if unknown:
        raise ValueError(
            f"Weights are split into the {STATIC} and {DYNAMIC} attributes of a "
            f"component, in the terms pypsa keeps them in, not into {sorted(unknown)}."
        )

    cross_border = get_cross_border_components(country, n) if imports else {}

    weights = {}
    for kind in (STATIC, DYNAMIC):
        for component, attrs in (weights_config.get(kind) or {}).items():
            comp = n.components[component]
            static = comp.static
            home = in_country(n, component, country, groupers)
            direction = (
                import_direction(n, component, country, cross_border, groupers)
                if kind == DYNAMIC and component in cross_border
                else None
            )
            for attr, carriers in (attrs or {}).items():
                w = carrier_weights(static, carriers)
                if kind == STATIC:
                    w = w.where(home & static.index.isin(comp.extendables), 0.0)
                elif direction is not None:
                    w = direction * (w if carriers else 1.0)
                else:
                    # Whatever is not a connector counts where it sits: the primary
                    # energy a country buys for itself is an import, and the dispatch
                    # of an asset is only part of a national objective inside the country
                    w = w.where(home, 0.0)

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


def weighted_contributions(
    n: pypsa.Network,
    weights_config: dict,
    imports: bool,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
) -> pd.Series:
    """
    Measure what every component contributes to a quantity defined by carrier weights.

    Import features count only the positive part of every flow, so that exports on one
    connector cannot offset imports on another, and take it per component and snapshot,
    the way `build_weighted_objective` bounds the flows.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Weights per component, of a feature or of an objective function
    imports : bool
        Whether the weights count what crosses the border of the country
    country : str | None
        Country to measure, or None to measure the whole network
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    Returns
    -------
    pd.Series
        Contribution per component class and component
    """
    weights = objective_weights(
        n, weights_config, country, imports=imports, groupers=groupers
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
            flows = flows.clip(lower=0)
        contributions.append(flows.sum())

    if not contributions:
        return pd.Series(dtype=float)

    return pd.concat(contributions).groupby(level=INDEX).sum()
