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
from scripts.mga.features.carbon import co2_electricity_features, co2_features
from scripts.mga.features.cost import cost_features
from scripts.mga.features.imports import (
    IMPORT_NETTINGS,
    base_import_feature,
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
from scripts.mga.naming import parse_feature

# A feature naming a part of another one, and the carriers it keeps of it
SUBSET: str = "subset_of"
CARRIERS: str = "carriers"

COST_OBJECTIVES: tuple[str, ...] = cost.OBJECTIVES
"""The objectives read off the cost of the network, as the cost family names them."""

CO2_OBJECTIVES: tuple[str, ...] = carbon.OBJECTIVES
"""The objectives read off the emissions of the network, as the carbon family names
them. Everything else is built from the carrier weights of the mga config, see
`get_objective_weights`."""


def defining_feature(features_config: dict, feature: str) -> str:
    """
    The name a variant of a feature is defined under.

    One quantity is read several ways and named after the way it is read, so the
    weights are defined once and borrowed by every variant: `inequality_wind_capita`
    and `imports_net_carrier_PE` carry the weights of `inequality_wind` and of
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

    An inequality feature reports how far the regions lie apart in the share of their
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
        How an inequality feature is read off its shares, see `INEQUALITY_MEASURES`
    population : pd.Series | None
        People per region, what a feature spreading a quantity per head is measured
        against, see `INEQUALITY_DENOMINATORS`

    Returns
    -------
    float
        Value of the feature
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
    features_config: dict | None = None,
) -> dict[str, Callable[[pypsa.Network], dict[str, pd.Series]]]:
    """
    The features measured by a function of their own rather than by carrier weights.

    Their names are reserved: a feature of the mga config is measured this way unless it
    carries weights. Features sharing a function are measured in one go, so that leaving
    one of them in the config is enough to pay for the whole group.

    The investment of a technology is the one of them the config names itself, so that a
    study may price as many of them as it compares, see `priced_technologies`. They
    share the one function all the same.

    Parameters
    ----------
    population : pd.Series
        People per region, see `read_population`
    features_config : dict | None
        Features of the mga config, what the named ones are read off

    Returns
    -------
    dict[str, Callable[[pypsa.Network], dict[str, pd.Series]]]
        Function measuring the feature, per feature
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
        "co2_electricity_generated": co2_electricity_features,
        "co2_electricity_imported": co2_electricity_features,
        "co2_electricity_exported": co2_electricity_features,
        "co2_electricity_consumed": co2_electricity_features,
        "electricity_price": price_features,
        "electricity_price_transmission": price_features,
        "electricity_import_share": price_features,
    }


def built_in_units() -> dict[str, str]:
    """
    The unit every built-in feature is measured in, as its family states it.

    A family owns the unit of what it measures the way it owns the measurement, so that
    the two cannot drift apart: a family changing what it reports changes the unit
    beside it. A feature measured from carrier weights is worth whatever those weights
    make of the variables they apply to and is named by the mga config instead, see
    `feature_units`.

    An inequality feature is left out: what it reports is a spread, whose unit differs
    by the measure it is read with, see `INEQUALITY_MEASURES`, rather than by the
    family.

    Returns
    -------
    dict[str, str]
        Unit per feature
    """
    return cost.UNITS | carbon.UNITS | price.UNITS


def configured_units(features_config: dict) -> dict[str, str]:
    """
    The unit of every feature the mga config names but a family measures.

    An investment carries the currency of the family pricing it however the study names
    it, see `technology_investments`, rather than the unit of the weights of a feature,
    which only the config can state.

    Parameters
    ----------
    features_config : dict
        Features of the mga config

    Returns
    -------
    dict[str, str]
        Unit per feature
    """
    return dict.fromkeys(priced_technologies(features_config), investment.UNIT)


def variant_name(feature: str, measure: str) -> str:
    """The name one variant of a feature is reported under, see `feature_variants`."""
    return f"{feature}_{measure}" if measure else feature


def feature_variants(feature: str, weighted: bool = True) -> list[tuple[str, str]]:
    """
    Every way a feature is measured, so a run searched along one is reported on all.

    A family reading one quantity several ways names every reading, and names it the way
    an objective searching along it would be: an inequality feature is taken per every
    denominator its family spreads it over and read with every measure, an import
    feature under every netting of what crosses the border. Everything else is measured
    once, under its own name.

    A netting re-reads the carrier weights a feature is defined by, so only a feature
    carrying them is netted. A denominator and a measure apply to
    `INEQUALITY_INVESTMENT` as well, which carries none: its family says what it is
    spread over, see `inequality_denominators`. Saying whether a feature carries weights
    is what keeps a built-in feature out of the netted names: `measures_imports` asks
    whether a name mentions an import at all, which `co2_electricity_imported` and
    `electricity_import_share` do without belonging to the family.

    Parameters
    ----------
    feature : str
        Name of the feature, as the mga config asks for it
    weighted : bool
        Whether the feature is defined by carrier weights, see `carries_weights`

    Returns
    -------
    list[tuple[str, str]]
        The name a variant is measured under and the measure it is read with, the latter
        empty wherever a family reads its quantity one way. `variant_name` puts the two
        together into the name the variant is reported under.
    """
    if measures_inequality(feature):
        return [
            (f"{feature}_{per}", measure)
            for per in inequality_denominators(feature)
            for measure in INEQUALITY_MEASURES
        ]

    if weighted and measures_imports(feature):
        return [(netted_feature(feature, netting), "") for netting in IMPORT_NETTINGS]

    return [(feature, "")]


def carries_total(feature: str) -> bool:
    """
    Whether what a feature measures per country adds up to one value for the network.

    Imports are the one quantity that does not: what a country buys from a neighbour is
    not something the network as a whole imports, and adding the countries up would
    count every flow inside the model twice. Asked of a feature defined by carrier
    weights, the only kind the family owns, see `feature_variants`.

    Parameters
    ----------
    feature : str
        Name of the feature, defined by carrier weights

    Returns
    -------
    bool
        Whether the countries add up to a total
    """
    return not measures_imports(feature)


def built_into_objective(features_config: dict, feature: str) -> bool:
    """
    Whether an objective searching along a feature is built from that feature itself.

    A feature measured from carrier weights and an inequality one are put into the
    objective as the very quantity they measure, so the two sides can be read against
    one another, see `check_objective`. Another built-in feature is read off
    `n.statistics`, which the objective is built to match rather than to reproduce.

    Parameters
    ----------
    features_config : dict
        Features of the mga config
    feature : str
        Name of the feature the objective searches along

    Returns
    -------
    bool
        Whether the objective and the measurement are the same expression
    """
    spec = (features_config or {}).get(defining_feature(features_config, feature)) or {}

    return carries_weights(spec) or measures_inequality(feature)


def weighted_feature_contributions(
    n: pypsa.Network,
    weights_config: dict,
    feature: str,
    country: str | None,
    population: pd.Series | None = None,
) -> pd.Series:
    """
    What every component contributes to a feature defined by carrier weights.

    The per-component side of `evaluate_weighted_feature`, which adds the same
    contributions up. An inequality objective charges no fixed weight, so what it puts
    on a component is read off the gradient of the dispersion instead, see
    `inequality_contributions`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Carrier weights the feature is defined by
    feature : str
        Name of the feature
    country : str | None
        Country to measure, or None to measure the whole network
    population : pd.Series | None
        People per region, what a feature spreading a quantity per head is measured
        against, see `INEQUALITY_DENOMINATORS`

    Returns
    -------
    pd.Series
        Contribution per component class and component
    """
    if measures_inequality(feature):
        return inequality_contributions(n, weights_config, feature, country, population)

    return weighted_contributions(n, weights_config, feature, country)
