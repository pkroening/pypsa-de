# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Measure the features of one near optimal pathway, per country and planning horizon.

A feature is a quantity a decision maker may care about, and the near optimal space is
described by the range each of them takes across the pathways. Costs, emissions and
prices are built in; everything else is defined by the carrier weights of the mga
config, the way the alternate objective functions are, see `_mga`. A feature naming
itself an equality is measured as the spread of those weights over the regions rather
than as their sum. A pathway optimized
for one of them therefore reports its own objective value under that feature.
"""

import logging
from collections.abc import Callable

import pandas as pd
import pypsa

from scripts._carbon_flow import traded_emissions
from scripts._helpers import configure_logging, set_scenario_config
from scripts._mga import (
    NO_COUNTRY,
    STATIC,
    equality_dispersion,
    equality_shares,
    get_feature_weights,
    measures_equality,
    measures_imports,
    near_optimal_mu,
    objective_weights,
    parse_feature,
    parse_mga_wildcard,
    parse_optimization_sense,
)
from scripts._regional import country_grouper

logger = logging.getLogger(__name__)

TOTAL: str = "total"
INDEX: list[str] = ["component", "name"]
ELECTRICITY: list[str] = ["AC", "low voltage"]


def solved_values(
    n: pypsa.Network, component: str, attr: str, kind: str
) -> pd.DataFrame | pd.Series:
    """
    Read the optimized values of the variable a weight applies to.

    The counterpart of `n.model[f"{component}-{attr}"]`, which `objective_weights` is
    written against, see `pypsa.optimize.assign_solution`. A passive branch stores its
    flow as the one of its first port rather than under the name of its variable.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    component : str
        Name of the component class
    attr : str
        Name of the attribute
    kind : str
        Either "static" or "dynamic"

    Returns
    -------
    pd.DataFrame | pd.Series
        Snapshots by component for a dynamic attribute, value per component for a
        static one
    """
    c = n.components[component]

    if kind == STATIC:
        return c.static[f"{attr}_opt"]
    if component in n.passive_branch_components and attr == "s":
        return c.dynamic["p0"]

    return c.dynamic[attr]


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


def measured_shares(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
) -> pd.Series:
    """
    Measure the share of its potential every region takes up on the solved network.

    The counterpart of the expressions `build_equality_objective` spreads a quantity
    over the regions with, read off the optimized capacities.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Weights per component, of a feature or of an objective function
    country : str | None
        Country to measure, or None to measure the whole network
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    Returns
    -------
    pd.Series
        Share of its potential taken up, per region
    """
    shares = equality_shares(n, weights_config, country, groupers)
    if shares.empty:
        return pd.Series(dtype=float)

    contributions = []
    for (component, attr), assets in shares.groupby(level=["component", "attr"]):
        names = assets.index.get_level_values("name")
        values = solved_values(n, component, attr, STATIC).loc[names]
        contributions.append(
            pd.Series(assets["weight"].values * values.values, index=assets["region"])
        )

    return pd.concat(contributions).groupby(level=0).sum()


def evaluate_weighted_feature(
    n: pypsa.Network,
    features_config: dict,
    feature: str,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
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

    Returns
    -------
    float
        Value of the feature
    """
    weights_config = get_feature_weights(features_config, feature)

    if measures_equality(feature):
        return equality_dispersion(
            measured_shares(n, weights_config, country, groupers)
        )

    contributions = weighted_contributions(
        n,
        weights_config,
        measures_imports(feature),
        country,
        groupers,
    )

    return float(contributions.sum())


def cost_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    Measure what the network spends, per country.

    The counterpart of the cost rows `set_mga_constraints` keeps near the optimum.
    Unlike the `capex` objective these cover the non-extendable capacities as well,
    which are a constant of the horizon rather than something the optimization moves.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Expenditures per country, per feature
    """
    capex = n.statistics.capex(groupby=country_grouper, groupby_method="sum")
    opex = n.statistics.opex(groupby=country_grouper, groupby_method="sum")
    capex = capex.groupby(level="country").sum()
    opex = opex.groupby(level="country").sum()

    return {"capex": capex, "opex": opex, "cost": capex.add(opex, fill_value=0.0)}


def co2_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    Measure the CO2 a country puts into the atmosphere itself, its scope 1.

    The counterpart of the `co2_emissions` objective. Networks without an atmosphere
    bus, electricity only ones, yield nothing: their emissions are an attribute of the
    generator carriers rather than a flow.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Emissions per country, per feature
    """
    if "co2" not in n.buses.carrier.values:
        return {}

    emissions = n.statistics.energy_balance(
        components=["Link"], bus_carrier="co2", groupby=country_grouper
    )

    return {"co2_emissions": emissions.groupby(level="country").sum()}


def co2_electricity_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    Measure the CO2 of the power sector, before and after trade, per country.

    Splits the power sector off the emissions of a country and follows it across the
    border, see `_carbon_flow.traded_emissions`: what a country buys is scope 2 of its
    electricity, and netting it against what it sold on leaves the consumption based
    figure. Yields nothing on a network without an atmosphere bus, as `co2_features`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Emissions per country, per feature
    """
    if "co2" not in n.buses.carrier.values:
        return {}

    traded = traded_emissions(n)

    return {
        f"co2_electricity_{quantity}": traded[quantity] for quantity in traded.columns
    }


def price_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    Measure what a MWh of electricity costs the consumers of a country.

    The nodal prices of an mga run are multipliers of its own objective and are divided
    by the multiplier of the near optimal cost row to become prices again, see
    `near_optimal_mu`: what comes out is the price of the market whose cost optimum the
    alternative is. A run whose row does not bind is left without prices.

    Averaged over what the loads on the electricity buses of a country pay, so that an
    hour weighs as much as is consumed in it, and over all of them for the total.

    Only the country the study is about is priced this way. A national objective leaves
    the costs of a neighbour in the run only through the row bounding them, see
    `set_mga_constraints`, so its prices come out scaled by the ratio of the two
    multipliers rather than in currency, and are far below what a market would pay
    wherever that row is slack. `evaluate_constraints` reports the ratio.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Price per country, per feature
    """
    consumers = {
        "components": ["Load"],
        "bus_carrier": ELECTRICITY,
        "groupby": country_grouper,
    }

    # A load is paid for rather than paid, which is what the sign of its revenue says
    paid = -n.statistics.revenue(**consumers).groupby(level="country").sum()
    demand = n.statistics.withdrawal(**consumers).groupby(level="country").sum()

    mu = near_optimal_mu(n)
    price = paid.div(demand) / mu
    price[TOTAL] = paid.sum() / demand.sum() / mu

    return {"electricity_price": price}


def built_in_features() -> dict[str, Callable[[pypsa.Network], dict[str, pd.Series]]]:
    """
    The features measured by a function of their own rather than by carrier weights.

    Their names are reserved: a feature of the mga config is measured this way unless it
    carries weights. Features sharing a function are measured in one go, so that leaving
    one of them in the config is enough to pay for the whole group.

    Returns
    -------
    dict[str, Callable[[pypsa.Network], dict[str, pd.Series]]]
        Function measuring the feature, per feature
    """
    return {
        "capex": cost_features,
        "opex": cost_features,
        "cost": cost_features,
        "co2_emissions": co2_features,
        "co2_electricity_generated": co2_electricity_features,
        "co2_electricity_imported": co2_electricity_features,
        "co2_electricity_exported": co2_electricity_features,
        "co2_electricity_consumed": co2_electricity_features,
        "electricity_price": price_features,
    }


def evaluate_features(n: pypsa.Network, features_config: dict) -> pd.Series:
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

    Returns
    -------
    pd.Series
        Value per feature and region, the regions being the countries of the network,
        the assets belonging to none, and the whole network
    """
    countries = sorted(filter(None, n.buses["country"].dropna().unique()))
    regions = [*countries, NO_COUNTRY, TOTAL]

    requested = features_config or {}
    built_in = built_in_features()
    weighted = {
        feature: "weights" in (spec or {}) for feature, spec in requested.items()
    }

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
            values = measured.get(feature, pd.Series(dtype=float))
            values = values.rename(index={"": NO_COUNTRY})
            features[feature] = values.reindex(regions)
            if TOTAL not in values.index:
                # A quantity that is not added up over the countries, a price among
                # them, brings the total of its own
                features[feature][TOTAL] = values.sum(min_count=1)
            continue

        values = pd.Series(
            {
                country: evaluate_weighted_feature(
                    n, features_config, feature, country, groupers
                )
                for country in countries
            }
        ).reindex(regions)
        if not measures_imports(feature):
            # Measured without a country, which leaves every component weighted, rather
            # than added up over the countries, which would drop what belongs to none
            values[TOTAL] = evaluate_weighted_feature(n, features_config, feature, None)
        features[feature] = values

    return pd.concat(features, names=["feature", "region"])


def check_objective(
    n: pypsa.Network,
    features_config: dict,
    country: str | None,
    alternative_objective: str,
    features: pd.Series,
) -> None:
    """
    Log how far the measured feature is from the objective value it was optimized for.

    The two are the same quantity read off either side of the optimization, so they
    agree up to what the solver leaves between the flows and the variable bounding them.
    Only the features measured from their weights are checked this way: a built-in one
    is read off `n.statistics`, which the objective is built to match rather than to
    reproduce, and the `capex` objective leaves out the non-extendable capacities.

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
    """
    feature = parse_feature(alternative_objective)
    spec = (features_config or {}).get(feature, None) or {}
    if "weights" not in spec or not country:
        return

    value = parse_optimization_sense(alternative_objective) * features[feature, country]
    deviation = abs(value - n.objective) / max(abs(n.objective), 1.0)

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
            mga="_min-imports_PE_0.05",
            configfiles=[
                "config/myopic-mga/config.default.yaml",
                "config/myopic-mga/config.test.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    pypsa.set_option("params.statistics.nice_names", False)
    pypsa.set_option("params.statistics.drop_zero", False)

    features_config = snakemake.params.features
    country = snakemake.params.country
    alternative_objective, _ = parse_mga_wildcard(snakemake.wildcards.mga)

    features = {}
    for horizon, path in zip(
        snakemake.params.planning_horizons, snakemake.input.networks, strict=True
    ):
        logger.info(f"Measuring features of {path}")

        n = pypsa.Network(path)
        features[horizon] = evaluate_features(n, features_config)

        if alternative_objective:
            check_objective(
                n, features_config, country, alternative_objective, features[horizon]
            )

        del n

    pd.DataFrame(features).rename_axis(columns="planning_horizon").to_csv(
        snakemake.output.features
    )
