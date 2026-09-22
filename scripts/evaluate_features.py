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
from scripts.mga.features.inequality.naming import measures_inequality
from scripts.mga.labels import NO_COUNTRY, TOTAL
from scripts.mga.naming import (
    parse_feature,
    parse_measure,
    parse_mga_wildcard,
    parse_optimization_sense,
    parse_range,
)
from scripts.mga.nearoptimal import objective_scale
from scripts.mga.population import read_population
from scripts.mga.registry import (
    built_in_features,
    built_into_objective,
    carries_total,
    carries_weights,
    evaluate_weighted_feature,
    feature_variants,
    variant_name,
)

logger = logging.getLogger(__name__)


def evaluate_features(
    n: pypsa.Network, features_config: dict, population: pd.Series
) -> pd.Series:
    """
    Measure every feature of the mga config on one solved network, per feature and
    region, the regions being the countries, the assets belonging to none and the whole
    network. A feature without weights is read from the function reserving its name,
    features sharing one measured in one go; a weighted one per country and, where its
    countries add up, see `carries_total`, over the whole network. Every variant of a
    feature is reported under the name it would be searched under, see
    `feature_variants`.
    """
    countries = sorted(filter(None, n.buses["country"].dropna().unique()))
    regions = [*countries, NO_COUNTRY, TOTAL]

    requested = {
        f: spec
        for f, spec in (features_config or {}).items()
        # TODO: remove after evaluation (temporary), the feature defines the
        # anchors imports_PE merges and cannot be commented out of the config
        if f != "imports_PE_synfuel"
    }
    built_in = built_in_features(population, features_config)
    weighted = {feature: carries_weights(spec) for feature, spec in requested.items()}

    # A feature without weights is reserved under the names its family reports it by
    reported_names = {
        f: [variant_name(*variant) for variant in feature_variants(f)]
        for f in requested
        if not weighted[f]
    }
    unknown = [
        f
        for f, names in reported_names.items()
        if any(v not in built_in for v in names)
    ]
    if unknown:
        raise ValueError(
            f"The features {unknown} carry no weights and none of them is measured by "
            f"a function of its own. Available are {sorted(built_in)}."
        )

    # Every group once, in the order the config asks for it
    measured = {}
    for group in dict.fromkeys(
        built_in[v] for names in reported_names.values() for v in names
    ):
        measured |= group(n)

    groupers = {}
    features = {}
    for feature in requested:
        # Every way the family owning a feature reads it, so that a run searched along
        # one of them is reported on all, each under the name it would be searched under
        for named, measure in feature_variants(feature):
            reported = variant_name(named, measure)

            if not weighted[feature]:
                # The group of a feature yields nothing where the network cannot carry it
                values = measured.get(reported, pd.Series(dtype=float))
                values = values.rename(index={"": NO_COUNTRY})
                features[reported] = values.reindex(regions)
                if TOTAL not in values.index:
                    # A quantity that is not added up over the countries, a price among
                    # them, brings the total of its own
                    features[reported][TOTAL] = values.sum(min_count=1)
                continue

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
            if carries_total(feature):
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
            features[reported] = values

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
    Log how far the measured feature lies from the objective value the run was optimized
    for. The two are one quantity read off either side of the optimization and agree up
    to the tolerance of the solver; a whisper of cost, see `regularise_with_cost`, parts
    them by what it is worth at the solution, reported then as the share of the
    objective the cost carries. An inequality objective is normalised by
    `objective_scale`, which the measured spread, read with the measure it names, is put
    on first; a range run is checked on whether the range it bought holds. Only the
    features the objective is built from are checked, see `built_into_objective`; a
    capacity is reported as it stands while the objective moves what the model decides
    on, so that part is read again for the comparison.
    """
    feature = parse_feature(alternative_objective)
    if not country or not built_into_objective(features_config, feature):
        return

    if n.meta.get("foresight") == "perfect":
        # A perfect foresight run is optimized over the pathway and the feature is measured per horizone.
        logger.info(
            f"Skipping `check_objective` for perfect foresight. Skipped feature: {alternative_objective}"
        )
        return

    span = parse_range(alternative_objective)
    if span is not None:
        # The run minimizes the cost of holding the regions together, so the objective
        # is that cost and what is left to check is the range it bought
        measured = evaluate_weighted_feature(
            n,
            features_config,
            feature,
            country,
            measure="range",
            population=population,
        )
        message = (
            f"The regions of {feature} lie {measured:.3e} apart, held within "
            f"{span:.3e} at a cost of {n.objective:.6e}"
        )
        if measured > span * (1 + 1e-2):
            logger.warning(f"{message}: the range does not hold.")
        else:
            logger.info(message)
        return

    if measures_inequality(feature):
        # An objective whose coefficients say nothing about its units is normalised
        # before it is solved, see `objective_scale`, and the measured feature is not
        reported = variant_name(feature, parse_measure(alternative_objective))
        measured = features[reported, country] / objective_scale(n)
    else:
        measured = evaluate_weighted_feature(
            n, features_config, feature, country, decisions=True
        )
    value = parse_optimization_sense(alternative_objective) * measured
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
            mga="",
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
