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
    built_in = built_in_features(population, features_config)
    weighted = {feature: carries_weights(spec) for feature, spec in requested.items()}

    # A feature without weights is reserved under the names its family reports it by
    reported_names = {
        f: [variant_name(*variant) for variant in feature_variants(f, weighted=False)]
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
        for named, measure in feature_variants(feature, weighted[feature]):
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
    Log how far the measured feature is from the objective value it was optimized for.

    The two are the same quantity read off either side of the optimization, so they
    agree up to what the solver leaves between the flows and the variable bounding them.
    An objective carrying a whisper of cost, see `regularise_with_cost`, holds one more
    term than the feature does, and the two part by what that term is worth at the
    solution: what is reported is then the share of the objective the cost carries,
    which is how far the run was pulled off the extreme it is named after. An inequality
    objective carries one too, sized by `dispersion_scale` or `difference_scale` rather
    than by its own coefficients, and parts from the measured spread the same way; it is
    also normalised by the rate it changes at, see `objective_scale`, which the measured
    spread, read with the measure the objective names, is put on before the two are
    compared. Only the features the objective is built from are checked this way, the
    ones measured from their weights and the inequality ones: another built-in feature
    is read off `n.statistics`, which the objective is built to match rather than to
    reproduce, and the `capex` objective leaves out the non-extendable capacities. A
    capacity is reported as it stands while the objective moves only what the model
    decides on, so that part is read again for the comparison.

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
        against, see `INEQUALITY_DENOMINATORS`
    """
    feature = parse_feature(alternative_objective)
    if not country or not built_into_objective(features_config, feature):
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
