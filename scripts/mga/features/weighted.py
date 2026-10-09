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
constant it takes none of. Over a pathway every vintage counts, or the ones built up to
the horizon an objective names, see `build_weighted_objective`. A weight on a flow
makes the objective an activity one, which Lau et al. (2024),
https://doi.org/10.1088/2753-3751/ad7d10, find does not keep the least-cost
dispatch.
"""

import pandas as pd
import pypsa
from linopy import merge
from linopy.expressions import LinearExpression

from scripts.mga.labels import DYNAMIC, INDEX, STATIC
from scripts.mga.naming import parse_horizon
from scripts.mga.weights import (
    carrier_weights,
    port_weights,
    solved_values,
    weighted_expressions,
)
from scripts.regional.components import in_country


def objective_weights(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
    decisions: bool = True,
) -> dict[tuple[str, str, str], pd.Series]:
    """
    Spread the carrier weights of the mga config over the components, keyed by attribute
    kind, component class and the variable the weight applies to: components by their
    carrier, a weight on the flow at a port moved to the variable that flow follows and
    scaled by the efficiency of the port, see `port_weights`. An import feature is
    spread by its family instead, see `import_weights`. Only the country is measured:
    capacities abroad are fixed anyway, and a national objective would otherwise be met
    by redispatching the rest of the model. A capacity is weighted as it stands, or only
    where the model decides on it under `decisions`, which is what an objective moves
    and a premium is charged on. A component without a weight, or one switched off, is
    dropped rather than carried at zero.
    """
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
    Build an objective from the carrier weights of the mga config, see
    `objective_weights`, which `evaluate_features` reads the same way off the solved
    network: the weighted variables of the model, see `weighted_expressions`, merged
    over the union of the components. A horizon at the end of the name counts the
    expansion of every period up to it alone, see `parse_horizon`. An import objective
    is built by its family, see `build_import_objective`.
    """
    weights = objective_weights(n, weights_config, country)
    horizon = parse_horizon(alternative_objective)
    if horizon is not None:
        # The vintages built after the horizon are dropped
        weights = {
            key: w[n.components[key[1]].static.loc[w.index, "build_year"] <= horizon]
            for key, w in weights.items()
        }
    terms = weighted_expressions(n, weights, sense)
    if not terms:
        raise ValueError(
            f"None of the weights of {alternative_objective} apply to a component "
            "of the network, inside the country."
        )

    # Merged over the union of the components, linopy overriding the names of all
    # but the first where the component classes happen to carry equally many of them
    return merge(list(terms.values()), join="outer")


def weighted_contributions(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
    decisions: bool = False,
) -> pd.Series:
    """
    Measure what every component contributes to a quantity defined by carrier weights,
    per component class and component: a capacity as it stands unless `decisions` asks
    for what the model decided on, see `objective_weights`, a flow summed over the
    snapshots under their weights. An import feature is measured by its family, see
    `import_contributions`.
    """
    weights = objective_weights(n, weights_config, country, groupers, decisions)

    contributions = []
    for (kind, component, attr), w in weights.items():
        values = solved_values(n, component, attr, kind)
        if kind == STATIC:
            contributions.append(
                pd.concat({component: values[w.index] * w}, names=INDEX)
            )
            continue

        flows = (
            values[w.index]
            .mul(w, axis="columns")
            .mul(n.snapshot_weightings.objective, axis="index")
        )
        contributions.append(pd.concat({component: flows.sum()}, names=INDEX))

    if not contributions:
        return pd.Series(dtype=float)

    return pd.concat(contributions).groupby(level=INDEX).sum()


def on_capacities_alone(weights_config: dict | None) -> bool:
    """
    Whether every weight of a feature sits on a capacity, so that an objective built
    from it touches a few columns of the model and is flat over the rest.
    """
    return bool(weights_config) and set(weights_config) <= {STATIC}
