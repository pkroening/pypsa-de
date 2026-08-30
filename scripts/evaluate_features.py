# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Measure the features of one near optimal pathway, per country and planning horizon.

A feature is a quantity a decision maker may care about, and the near optimal space
is described by the range each of them takes across the pathways. Every one of them
is defined by the family owning it, see `scripts.mga.features`, and is measured here
for every country, every denominator and every measure, so that a pathway searched
along one of them is reported on all of them.
"""

import logging

import pandas as pd
import pypsa

from scripts._helpers import configure_logging, set_scenario_config
from scripts.mga.features.equality.measured import measured_shares
from scripts.mga.features.equality.measures import EQUALITY_MEASURES
from scripts.mga.features.equality.naming import (
    measures_equality,
    parse_denominator,
)
from scripts.mga.features.equality.shares import EQUALITY_DENOMINATORS
from scripts.mga.features.imports import (
    IMPORT_NETTINGS,
    measures_imports,
    netted_feature,
)
from scripts.mga.labels import NO_COUNTRY, TOTAL
from scripts.mga.naming import (
    parse_feature,
    parse_mga_wildcard,
    parse_optimization_sense,
    parse_range,
)
from scripts.mga.nearoptimal import objective_scale
from scripts.mga.population import read_population
from scripts.mga.registry import (
    built_in_features,
    carries_weights,
    defining_feature,
    evaluate_weighted_feature,
    get_feature_weights,
)

logger = logging.getLogger(__name__)


def evaluate_features(
    n: pypsa.Network, features_config: dict, population: pd.Series
) -> pd.Series:
    """
    Measures what the mga config asks for, in the order it asks for it. A feature
    carrying weights is measured from them, everything else by the function reserving
    its name, see `built_in_features`.

    Imports are the one quantity that has no total: what a country buys from a
    neighbour is not something the network as a whole imports, and adding the countries
    up would count every flow inside the model twice. A built-in feature that cannot be
    added up either, a price among them, carries the total it is measured with.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    features_config : dict
        Features of the mga config
    population : pd.Series
        People per region, see `read_population`

    Returns
    -------
    pd.Series
        Value per feature and region, the regions being the countries of the network,
        the assets belonging to none, and the whole network
    """
    countries = sorted(filter(None, n.buses["country"].dropna().unique()))
    regions = [*countries, NO_COUNTRY, TOTAL]

    requested = features_config or {}
    built_in = built_in_features(population)
    weighted = {feature: carries_weights(spec) for feature, spec in requested.items()}

    unknown = [f for f in requested if not weighted[f] and f not in built_in]
    if unknown:
        raise ValueError(
            f"The features {unknown} carry no weights and none of them is measured by "
            f"a function of its own. Available are {sorted(built_in)}."
        )

    # Every group once, in the order the config asks for it
    measured = {}
    for group in dict.fromkeys(built_in[f] for f in requested if not weighted[f]):
        measured |= group(n)

    groupers = {}
    features = {}
    for feature in requested:
        if not weighted[feature]:
            # The group of a feature yields nothing where the network cannot carry it
            names = (
                [f"{feature}_{m}" if m else feature for m in EQUALITY_MEASURES]
                if measures_equality(feature)
                else [feature]
            )
            for name in names:
                values = measured.get(name, pd.Series(dtype=float))
                values = values.rename(index={"": NO_COUNTRY})
                features[name] = values.reindex(regions)
                if TOTAL not in values.index:
                    # A quantity that is not added up over the countries, a price among
                    # them, brings the total of its own
                    features[name][TOTAL] = values.sum(min_count=1)
            continue

        # An equality feature is read off its shares every way they are taken and
        # every way they are measured, and an import feature every way what crosses
        # the border is netted, so that a run searched along one of them is reported
        # on all of them, each under the name it would be searched under
        if measures_equality(feature):
            variants = [
                (f"{feature}_{per}", measure)
                for per in EQUALITY_DENOMINATORS
                for measure in EQUALITY_MEASURES
            ]
        elif measures_imports(feature):
            variants = [
                (netted_feature(feature, netting), "") for netting in IMPORT_NETTINGS
            ]
        else:
            variants = [(feature, "")]
        for named, measure in variants:
            values = pd.Series(
                {
                    country: evaluate_weighted_feature(
                        n,
                        features_config,
                        named,
                        country,
                        groupers,
                        measure,
                        population,
                    )
                    for country in countries
                }
            ).reindex(regions)
            if not measures_imports(feature):
                # Measured without a country, which leaves every component weighted,
                # rather than added up over the countries, which would drop what
                # belongs to none
                values[TOTAL] = evaluate_weighted_feature(
                    n,
                    features_config,
                    named,
                    None,
                    measure=measure,
                    population=population,
                )
            features[f"{named}_{measure}" if measure else named] = values

    return pd.concat(features, names=["feature", "region"])


def check_objective(
    n: pypsa.Network,
    features_config: dict,
    country: str | None,
    alternative_objective: str,
    features: pd.Series,
    population: pd.Series | None = None,
) -> None:
    """
    Log how far the measured feature is from the objective value it was optimized for.

    The two are the same quantity read off either side of the optimization, so they
    agree up to what the solver leaves between the flows and the variable bounding them.
    An objective carrying a whisper of cost, see `regularise_with_cost`, holds one more
    term than the feature does, and the two part by what that term is worth at the
    solution: what is reported is then the share of the objective the cost carries,
    which is how far the run was pulled off the extreme it is named after. An equality
    objective carries one too, sized by `dispersion_scale` rather than by the
    coefficients of the quadratic, and parts from the measured dispersion the same way;
    it is also normalised by the rate it changes at, see `objective_scale`, which the
    measured dispersion is put on before the two are compared.
    Only the features the objective is built from are checked this way, the ones
    measured from their weights and the equality ones: another built-in feature is read
    off `n.statistics`, which the objective is built to match rather than to reproduce,
    and the `capex` objective leaves out the non-extendable capacities.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    features_config : dict
        Features of the mga config
    country : str | None
        Country the study is about, or None for a study without one
    alternative_objective : str
        Name of the alternate objective function the network was optimized for
    features : pd.Series
        Measured features, see `evaluate_features`
    population : pd.Series | None
        People per region, what a feature spreading a quantity per head is measured
        against, see `EQUALITY_DENOMINATORS`
    """
    feature = parse_feature(alternative_objective)
    spec = (features_config or {}).get(
        defining_feature(features_config, feature), None
    ) or {}
    if not country or (not carries_weights(spec) and not measures_equality(feature)):
        return

    span = parse_range(alternative_objective)
    if span is not None:
        # The run minimizes the cost of holding the regions together, so the objective
        # is that cost and what is left to check is the range it bought
        shares = measured_shares(
            n,
            get_feature_weights(features_config, feature),
            country,
            per=parse_denominator(feature),
            population=population,
        )
        measured = float(shares.max() - shares.min())
        message = (
            f"The regions of {feature} lie {measured:.3e} apart, held within "
            f"{span:.3e} at a cost of {n.objective:.6e}"
        )
        if measured > span * (1 + 1e-2):
            logger.warning(f"{message}: the range does not hold.")
        else:
            logger.info(message)
        return

    # An objective whose coefficients say nothing about its units is normalised before
    # it is solved, see `objective_scale`, and the measured feature is not
    value = (
        parse_optimization_sense(alternative_objective)
        * features[feature, country]
        / objective_scale(n)
    )
    deviation = abs(value - n.objective) / max(abs(n.objective), 1.0)

    regularisation = (n.meta.get("mga") or {}).get("objective_regularisation")
    if regularisation:
        message = (
            f"The cost term carries {deviation:.2%} of the objective of "
            f"{alternative_objective}: {value:.6e} of {feature} against "
            f"{n.objective:.6e} optimized for"
        )
    else:
        message = (
            f"Measured {feature} of {country} deviates by {deviation:.2%} from the "
            f"objective value of {alternative_objective}: {value:.6e} against {n.objective:.6e}"
        )
    if deviation > 1e-2:
        logger.warning(message)
    else:
        logger.info(message)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "evaluate_features",
            clusters="6",
            opts="",
            sector_opts="",
            mga="_min-imports_net_carrier_PE_0.05",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    pypsa.set_option("params.statistics.nice_names", False)
    pypsa.set_option("params.statistics.drop_zero", False)

    features_config = snakemake.params.features
    country = snakemake.params.country
    population = read_population(snakemake.input.clustered_pop_layout)
    alternative_objective, _ = parse_mga_wildcard(snakemake.wildcards.mga)

    features = {}
    for horizon, path in zip(
        snakemake.params.planning_horizons, snakemake.input.networks, strict=True
    ):
        logger.info(f"Measuring features of {path}")

        n = pypsa.Network(path)
        features[horizon] = evaluate_features(n, features_config, population)

        if alternative_objective:
            check_objective(
                n,
                features_config,
                country,
                alternative_objective,
                features[horizon],
                population,
            )

        del n

    pd.DataFrame(features).rename_axis(columns="planning_horizon").to_csv(
        snakemake.output.features
    )
