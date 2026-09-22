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

from scripts.mga.features import carbon, cost, investment, price
from scripts.mga.features.carbon import co2_features
from scripts.mga.features.cost import cost_features
from scripts.mga.features.imports import (
    GROSS,
    IMPORT_NETTINGS,
    NET_TOTAL,
    base_import_feature,
    carries_imports,
    import_contributions,
    import_weights_config,
    measures_imports,
    netted_feature,
)
from scripts.mga.features.inequality.measured import (
    inequality_contributions,
    investment_features,
    measured_shares,
)
from scripts.mga.features.inequality.measures import INEQUALITY_MEASURES
from scripts.mga.features.inequality.naming import (
    INEQUALITY_INVESTMENT,
    base_feature,
    inequality_denominators,
    measures_inequality,
    parse_denominator,
)
from scripts.mga.features.investment import (
    priced_technologies,
    technology_investments,
)
from scripts.mga.features.price import price_features
from scripts.mga.features.weighted import weighted_contributions
from scripts.mga.naming import DIFFERENCE, QUADRATIC, parse_feature

COST_OBJECTIVES: tuple[str, ...] = cost.OBJECTIVES
"""The objectives read off the cost of the network, as the cost family names them."""

CO2_OBJECTIVES: tuple[str, ...] = carbon.OBJECTIVES
"""The objectives read off the emissions of the network, as the carbon family names
them. Everything else is built from the carrier weights of the mga config, see
`get_objective_weights`."""


def defining_feature(features_config: dict, feature: str) -> str:
    """
    The name a variant of a feature is defined under: `inequality_wind_capita` and
    `imports_PE_net_carrier` borrow the weights of `inequality_wind` and `imports_PE`,
    unless the variant is defined in its own right.
    """
    if feature in (features_config or {}):
        return feature

    if measures_imports(feature):
        return base_import_feature(feature)

    return base_feature(feature)


def carries_weights(spec: dict | None) -> bool:
    """
    Whether a feature of the mga config is defined by carrier weights, under `weights`
    or by what enters the country; one that is neither is measured by a function
    reserving its name, see `built_in_features`.
    """
    return "weights" in (spec or {}) or carries_imports(spec)


def get_feature_weights(features_config: dict, feature: str) -> dict:
    """
    The carrier weights a feature is defined by, per attribute kind and component, see
    `defining_feature`.
    """
    features = features_config or {}
    name = defining_feature(features, feature)
    if name not in features:
        raise ValueError(
            f"There is no feature {feature} in the mga config to take weights from."
        )

    spec = features[name] or {}
    if carries_imports(spec):
        return import_weights_config(spec)

    return spec["weights"]


def get_objective_weights(mga_config: dict, alternative_objective: str) -> dict:
    """
    The carrier weights an alternate objective is built from: its own under `mga:
    alternative_objectives:`, else those of the feature of the same name. Empty for the
    costs and the emissions, which are expressions of the network, see
    `set_mga_objective`.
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
    decisions: bool = False,
) -> float:
    """
    Measure a feature defined by carrier weights on the solved network: how far the
    regions lie apart for an inequality feature, read with `measure`, the sum of what
    the weighted components contribute otherwise, an import feature by its family, see
    `import_contributions`. `groupers` keeps the country of every component grouped so
    far, extended in place; `decisions` counts a capacity only where the model decided
    on it, see `weighted_contributions`.
    """
    weights_config = get_feature_weights(features_config, feature)

    if measures_inequality(feature):
        shares = measured_shares(
            n, weights_config, country, groupers, parse_denominator(feature), population
        )
        # No region carries a share where nothing is known of what it is measured against
        return (
            INEQUALITY_MEASURES[measure](shares) if not shares.empty else float("nan")
        )

    if measures_imports(feature):
        contributions = import_contributions(
            n, weights_config, feature, country, groupers
        )
    else:
        contributions = weighted_contributions(
            n, weights_config, country, groupers, decisions
        )

    return float(contributions.sum())


def built_in_features(
    population: pd.Series,
    features_config: dict | None = None,
) -> dict[str, Callable[[pypsa.Network], dict[str, pd.Series]]]:
    """
    The features measured by a function of their own rather than by carrier weights, per
    name. The names are reserved unless the config gives one weights, and features
    sharing a function are measured in one go. The investments are the ones the config
    names itself, see `priced_technologies`.
    """
    technologies = priced_technologies(features_config)
    priced = partial(technology_investments, technologies=technologies)

    return {
        **dict.fromkeys(technologies, priced),
        **{
            variant_name(f"{INEQUALITY_INVESTMENT}_{per}", measure): (
                partial(investment_features, population=population)
            )
            for per in inequality_denominators(INEQUALITY_INVESTMENT)
            for measure in INEQUALITY_MEASURES
        },
        "capex": cost_features,
        "opex": cost_features,
        "cost": cost_features,
        "co2_emissions": co2_features,
        "electricity_price": price_features,
        "electricity_price_transmission": price_features,
        "electricity_import_share": price_features,
    }


def built_in_units() -> dict[str, str]:
    """
    The unit every built-in feature is measured in, as its family states it, so that the
    two cannot drift apart. A weighted feature is worth whatever its weights make of the
    variables and is named by the config instead, see `feature_units`; an inequality
    feature reports a spread whose unit follows the measure, see `INEQUALITY_MEASURES`.
    """
    return cost.UNITS | carbon.UNITS | price.UNITS


def configured_units(features_config: dict) -> dict[str, str]:
    """
    The unit of every feature the mga config names but a family measures: an investment
    carries the currency of the family pricing it, see `technology_investments`.
    """
    return dict.fromkeys(priced_technologies(features_config), investment.UNIT)


def variant_name(feature: str, measure: str) -> str:
    """The name one variant of a feature is reported under, see `feature_variants`."""
    return f"{feature}_{measure}" if measure else feature


def feature_variants(feature: str, weighted: bool = True) -> list[tuple[str, str]]:
    """
    Every way a feature is measured, named the way an objective searching along it would
    be, so that a run searched along one is reported on all: an inequality feature per
    denominator and measure, a weighted import feature per netting, everything else
    once. Only a feature carrying weights is netted: `measures_imports` asks whether a
    name mentions an import at all, which `electricity_import_share` does without
    belonging to the family. Returns the name of every variant and the measure it is
    read with, empty where a family reads one way; `variant_name` joins the two.
    """
    if measures_inequality(feature):
        return [
            (f"{feature}_{per}", measure)
            for per in inequality_denominators(feature)
            for measure in INEQUALITY_MEASURES
            # temporary if (TODO: remove after evaluation)
            if measure not in (DIFFERENCE, "range")
        ]

    if weighted and measures_imports(feature):
        return [
            (netted_feature(feature, netting), "")
            for netting in IMPORT_NETTINGS
            if netting
            not in (GROSS, NET_TOTAL)  # TODO: remove after evaluation (temporary)
        ]

    return [(feature, "")]


def carries_total(feature: str) -> bool:
    """
    Whether what a feature measures per country adds up to one value for the network.
    Imports do not: what a country buys from a neighbour the network as a whole does not
    import.
    """
    return not measures_imports(feature)


def built_into_objective(features_config: dict, feature: str) -> bool:
    """
    Whether an objective searching along a feature is built from the feature itself, so
    the two sides can be read against one another, see `check_objective`: a weighted and
    an inequality feature are, another built-in one is read off `n.statistics`, which
    the objective matches rather than reproduces.
    """
    spec = (features_config or {}).get(defining_feature(features_config, feature)) or {}

    return carries_weights(spec) or measures_inequality(feature)


def weighted_feature_contributions(
    n: pypsa.Network,
    weights_config: dict,
    feature: str,
    country: str | None,
    population: pd.Series | None = None,
    measure: str = QUADRATIC,
    decisions: bool = False,
) -> pd.Series:
    """
    What every component contributes to a feature defined by carrier weights, the per-
    component side of `evaluate_weighted_feature`. An inequality objective charges no
    fixed weight, so what it puts on a component is the gradient of its measure, see
    `inequality_contributions`, and an import feature is measured by its family, see
    `import_contributions`; a capacity counts as it stands unless `decisions` asks for
    what the model decided on.
    """
    if measures_inequality(feature):
        return inequality_contributions(
            n, weights_config, feature, country, population, measure
        )

    if measures_imports(feature):
        return import_contributions(n, weights_config, feature, country)

    return weighted_contributions(n, weights_config, country, decisions=decisions)
