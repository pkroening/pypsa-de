# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Measure the features of one near optimal pathway, per country and planning horizon.

A feature is a quantity a decision maker may care about, and the near optimal space is
described by the range each of them takes across the pathways. Costs and emissions are
built in; everything else is defined by the carrier weights of the mga config, the way
the alternate objective functions are, see `_mga`. A pathway optimized for one of them
therefore reports its own objective value under that feature.
"""

import logging

import pandas as pd
import pypsa

from scripts._carbon_flow import traded_emissions
from scripts._helpers import configure_logging, set_scenario_config
from scripts._mga import (
    NO_COUNTRY,
    STATIC,
    get_feature_weights,
    measures_imports,
    objective_weights,
    parse_feature,
    parse_optimization_sense,
)
from scripts._regional import country_grouper

logger = logging.getLogger(__name__)

TOTAL: str = "total"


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
        Either "static" or "varying"

    Returns
    -------
    pd.DataFrame | pd.Series
        Snapshots by component for a varying attribute, value per component for a
        static one
    """
    c = n.components[component]

    if kind == STATIC:
        return c.static[f"{attr}_opt"]
    if component in n.passive_branch_components and attr == "s":
        return c.dynamic["p0"]

    return c.dynamic[attr]


def evaluate_weighted_feature(
    n: pypsa.Network,
    mga_config: dict,
    feature: str,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
) -> float:
    """
    Measure a feature defined by carrier weights on the solved network.

    Import features count only the positive part of every flow, so that exports on one
    connector cannot offset imports on another, and take it per component and snapshot,
    the way `build_weighted_objective` bounds the flows.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    mga_config : dict
        Configuration for mga study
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
    imports = measures_imports(feature)
    weights = objective_weights(
        n,
        get_feature_weights(mga_config, feature),
        country,
        imports=imports,
        groupers=groupers,
    )

    value = 0.0
    flows = []
    for (kind, component, attr), w in weights.items():
        values = solved_values(n, component, attr, kind)
        if kind == STATIC:
            value += (values[w.index] * w).sum()
        else:
            flows.append(
                values[w.index]
                .mul(w, axis="columns")
                .mul(n.snapshot_weightings.objective, axis="index")
            )

    if not flows:
        return value

    flows = pd.concat(flows, axis="columns", sort=False)
    if imports:
        # A component weighted twice contributes to the same flow, so the positive part
        # is taken once the weights it carries are added up
        if flows.columns.has_duplicates:
            flows = flows.T.groupby(level=0).sum().T
        flows = flows.clip(lower=0)

    return value + flows.to_numpy().sum()


def cost_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    Measure what the network spends, per country.

    The counterpart of the cost rows `set_mga_constraint` keeps near the optimum. Unlike
    the `capex` objective these cover the non-extendable capacities as well, which are a
    constant of the horizon rather than something the optimization moves.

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
    Measure what the network emits, per country.

    `co2_emissions` is the CO2 a country puts into the atmosphere itself, its scope 1,
    and the counterpart of the `co2_emissions` objective. The `co2_electricity` features
    split the power sector off it and follow it across the border, see
    `_carbon_flow.traded_emissions`: what a country buys is scope 2 of its electricity,
    and netting it against what it sold on leaves the consumption based figure.

    Networks without an atmosphere bus, electricity only ones, yield nothing: their
    emissions are an attribute of the generator carriers rather than a flow.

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

    emissions = (
        n.statistics.energy_balance(
            components=["Link"], bus_carrier="co2", groupby=country_grouper
        )
        .groupby(level="country")
        .sum()
    )
    traded = traded_emissions(n)

    return {"co2_emissions": emissions} | {
        f"co2_electricity_{quantity}": traded[quantity] for quantity in traded.columns
    }


def evaluate_features(n: pypsa.Network, mga_config: dict) -> pd.Series:
    """
    Measure every feature of the solved network.

    Imports are the one quantity that has no total: what a country buys from a
    neighbour is not something the network as a whole imports, and adding the countries
    up would count every flow inside the model twice.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    mga_config : dict
        Configuration for mga study

    Returns
    -------
    pd.Series
        Value per feature and region, the regions being the countries of the network,
        the assets belonging to none, and the whole network
    """
    countries = sorted(filter(None, n.buses["country"].dropna().unique()))
    regions = [*countries, NO_COUNTRY, TOTAL]

    features = {}
    for feature, values in (cost_features(n) | co2_features(n)).items():
        measured = values.rename(index={"": NO_COUNTRY}).reindex(regions)
        measured[TOTAL] = values.sum()
        features[feature] = measured

    groupers = {}
    for feature in mga_config.get("features", None) or {}:
        measured = pd.Series(
            {
                country: evaluate_weighted_feature(
                    n, mga_config, feature, country, groupers
                )
                for country in countries
            }
        ).reindex(regions)
        if not measures_imports(feature):
            # Measured without a country, which leaves every component weighted, rather
            # than added up over the countries, which would drop what belongs to none
            measured[TOTAL] = evaluate_weighted_feature(n, mga_config, feature, None)
        features[feature] = measured

    return pd.concat(features, names=["feature", "region"])


def check_objective(
    n: pypsa.Network, mga_config: dict, alternative_objective: str, features: pd.Series
) -> None:
    """
    Log how far the measured feature is from the objective value it was optimized for.

    The two are the same quantity read off either side of the optimization, so they
    agree up to what the solver leaves between the flows and the variable bounding them.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    mga_config : dict
        Configuration for mga study
    alternative_objective : str
        Name of the alternate objective function the network was optimized for
    features : pd.Series
        Measured features, see `evaluate_features`
    """
    feature = parse_feature(alternative_objective)
    country = mga_config.get("country", None)
    if feature not in (mga_config.get("features", None) or {}) or not country:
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
            "evaluate_feature",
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

    mga_config = snakemake.params.mga
    alternative_objective = snakemake.wildcards.mga.removeprefix("_").rsplit("_", 1)[0]

    features = {}
    for horizon, path in zip(
        snakemake.params.planning_horizons, snakemake.input.networks, strict=True
    ):
        logger.info(f"Measuring features of {path}")

        n = pypsa.Network(path)
        features[horizon] = evaluate_features(n, mga_config)

        if alternative_objective:
            check_objective(n, mga_config, alternative_objective, features[horizon])

        del n

    pd.DataFrame(features).rename_axis(columns="planning_horizon").to_csv(
        snakemake.output.features
    )
