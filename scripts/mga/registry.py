# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Which family a feature belongs to.

A feature is named in the mga config and is read twice, as an objective function
and as a measurement of the solved network. The families under
`scripts.mga.features` define the two sides of one quantity each; this is where a
name is resolved to the family owning it, so that neither side has to know the
whole list and the machinery below never reaches into a family of its own accord.
"""

from collections.abc import Callable
from functools import partial

import pandas as pd
import pypsa

from scripts.mga.features.carbon import co2_electricity_features, co2_features
from scripts.mga.features.cost import cost_features
from scripts.mga.features.equality.measured import (
    investment_features,
    measured_shares,
)
from scripts.mga.features.equality.measures import EQUALITY_MEASURES
from scripts.mga.features.equality.naming import (
    EQUALITY_INVESTMENT,
    base_feature,
    measures_equality,
    parse_denominator,
)
from scripts.mga.features.imports import base_import_feature, measures_imports
from scripts.mga.features.price import price_features
from scripts.mga.features.weighted import weighted_contributions
from scripts.mga.naming import parse_feature

# A feature naming a part of another one, and the carriers it keeps of it
SUBSET: str = "subset_of"
CARRIERS: str = "carriers"


def defining_feature(features_config: dict, feature: str) -> str:
    """
    The name a variant of a feature is defined under.

    One quantity is read several ways and named after the way it is read, so the
    weights are defined once and borrowed by every variant: `equality_wind_capita`
    and `imports_net_carrier_PE` carry the weights of `equality_wind` and of
    `imports_PE`. A name defined in its own right keeps them, so a variant may always
    override what it would otherwise borrow.

    Parameters
    ----------
    features_config : dict
        Features of the mga config
    feature : str
        Name of the feature, e.g. "imports_net_carrier_PE"

    Returns
    -------
    str
        Name the weights are defined under
    """
    if feature in (features_config or {}):
        return feature

    if measures_imports(feature):
        return base_import_feature(feature)

    return base_feature(feature)


def carries_weights(spec: dict | None) -> bool:
    """
    Whether a feature of the mga config is defined by carrier weights.

    A feature carries them itself or names the part of another one it keeps, see
    `subset_weights`; one that carries neither is measured by a function reserving its
    name, see `built_in_features`.

    Parameters
    ----------
    spec : dict | None
        What the mga config holds for the feature

    Returns
    -------
    bool
        Whether the feature is measured from carrier weights
    """
    spec = spec or {}

    return "weights" in spec or SUBSET in spec


def subset_weights(weights: dict, carriers: list[str]) -> dict:
    """
    Keep the carriers a feature names out of the weights it takes them from.

    A feature measuring a part of a quantity writes down no number of its own: it names
    the carriers it keeps and borrows what they weigh, so that a weight is written once
    and every part of it stays worth the same. Where the feature it borrows from weights
    a whole class rather than carriers of it, as an import feature weights every
    connector crossing the border, the named carriers are what is left of that. A
    carrier no component of a class carries falls away when the weights are spread, see
    `carrier_weights`, so the names need not be told apart by the class holding them.

    Parameters
    ----------
    weights : dict
        Weights per component the subset is taken of
    carriers : list[str]
        Carriers the feature keeps

    Returns
    -------
    dict
        Weights per component, holding the named carriers alone
    """
    subset: dict = {}
    for kind, components in (weights or {}).items():
        for component, attrs in (components or {}).items():
            for attr, named in (attrs or {}).items():
                kept = (
                    {c: w for c, w in named.items() if c in carriers}
                    if named
                    else dict.fromkeys(carriers, 1)
                )
                # An attribute left without a carrier is dropped rather than emptied,
                # an empty one weighting the whole class the feature borrows from
                if kept:
                    subset.setdefault(kind, {}).setdefault(component, {})[attr] = kept

    return subset


def get_feature_weights(features_config: dict, feature: str) -> dict:
    """
    Look up the carrier weights a feature is defined by.

    Parameters
    ----------
    features_config : dict
        Features of the mga config
    feature : str
        Name of the feature, e.g. "imports_net_carrier_PE"

    Returns
    -------
    dict
        Weights per component, split into "static" and "dynamic" attributes
    """
    features = features_config or {}
    name = defining_feature(features, feature)
    if name not in features:
        raise ValueError(
            f"There is no feature {feature} in the mga config to take weights from."
        )

    spec = features[name] or {}
    if SUBSET in spec:
        return subset_weights(
            get_feature_weights(features, spec[SUBSET]), spec[CARRIERS]
        )

    return spec["weights"]


def get_objective_weights(mga_config: dict, alternative_objective: str) -> dict:
    """
    Look up the carrier weights an alternate objective function is built from.

    An objective without weights of its own, given under `mga: alternative_objectives:`,
    optimizes for the feature of the same name, so that a study measuring a quantity can
    search along it without defining it twice.
    The costs and the emissions are measured by an expression of the network instead,
    see `set_mga_objective`, and carry no weights at all, which is what an empty mapping
    stands for.

    Parameters
    ----------
    mga_config : dict
        Configuration for mga study
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-imports_net_carrier_PE"

    Returns
    -------
    dict
        Weights per component, split into "static" and "dynamic" attributes, empty
        where the objective is built from an expression rather than from weights
    """
    objectives = mga_config.get("alternative_objectives", None) or {}
    objective = objectives.get(alternative_objective, None) or {}
    weights = objective.get("weights", None)
    if weights is not None:
        return weights

    features = mga_config.get("features", None) or {}
    feature = defining_feature(features, parse_feature(alternative_objective))
    if not carries_weights(features.get(feature, None)):
        return {}

    return get_feature_weights(features, feature) or {}


def evaluate_weighted_feature(
    n: pypsa.Network,
    features_config: dict,
    feature: str,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
    measure: str = "",
    population: pd.Series | None = None,
) -> float:
    """
    Measure a feature defined by carrier weights on the solved network.

    An equality feature reports how far the regions lie apart in the share of their
    potential they take up, everything else the sum of what the weighted components
    contribute.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    features_config : dict
        Features of the mga config
    feature : str
        Name of the feature
    country : str | None
        Country to measure, or None to measure the whole network
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place
    measure : str
        How an equality feature is read off its shares, see `EQUALITY_MEASURES`
    population : pd.Series | None
        People per region, what a feature spreading a quantity per head is measured
        against, see `EQUALITY_DENOMINATORS`

    Returns
    -------
    float
        Value of the feature
    """
    weights_config = get_feature_weights(features_config, feature)

    if measures_equality(feature):
        return EQUALITY_MEASURES[measure](
            measured_shares(
                n,
                weights_config,
                country,
                groupers,
                parse_denominator(feature),
                population,
            )
        )

    contributions = weighted_contributions(
        n,
        weights_config,
        feature,
        country,
        groupers,
    )

    return float(contributions.sum())


def built_in_features(
    population: pd.Series,
) -> dict[str, Callable[[pypsa.Network], dict[str, pd.Series]]]:
    """
    The features measured by a function of their own rather than by carrier weights.

    Their names are reserved: a feature of the mga config is measured this way unless it
    carries weights. Features sharing a function are measured in one go, so that leaving
    one of them in the config is enough to pay for the whole group.

    Parameters
    ----------
    population : pd.Series
        People per region, see `read_population`

    Returns
    -------
    dict[str, Callable[[pypsa.Network], dict[str, pd.Series]]]
        Function measuring the feature, per feature
    """
    return {
        **{
            f"{EQUALITY_INVESTMENT}_{measure}" if measure else EQUALITY_INVESTMENT: (
                partial(investment_features, population=population)
            )
            for measure in EQUALITY_MEASURES
        },
        "capex": cost_features,
        "opex": cost_features,
        "cost": cost_features,
        "co2_emissions": co2_features,
        "co2_electricity_generated": co2_electricity_features,
        "co2_electricity_imported": co2_electricity_features,
        "co2_electricity_exported": co2_electricity_features,
        "co2_electricity_consumed": co2_electricity_features,
        "electricity_price": price_features,
        "electricity_price_transmission": price_features,
        "electricity_import_share": price_features,
    }
