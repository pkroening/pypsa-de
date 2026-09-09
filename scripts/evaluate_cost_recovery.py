# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Put what the assets of one near optimal pathway earn next to what they cost.

At the prices of a cost minimisation an asset the optimization is free to build recovers
exactly its cost, the rent of a binding potential aside. An mga run is the cost
minimisation of a market whose unit costs carry a premium on whatever its objective
weights, so an asset of an alternative is short of exactly that premium: it is the
support that makes a profit maximising investor choose the alternative by itself, and
what is left over is what scarcity earns. Finke, Weber and Bertsch (2026),
https://doi.org/10.1016/j.ejor.2026.03.032.

A range run minimises the cost itself under a range on how evenly a quantity is spread,
see `constrain_inequality_range`, so its assets face no premium: what holding the
regions together costs or earns them is the rent of the range rows, and stays in the
surplus.

Revenue is read off the nodal prices of the run and the premium off the weights of its
objective function, both of them multipliers of that objective rather than money. They
are divided by the multiplier of the near optimal cost row, see `near_optimal_mu`, which
states them in the currency the expenditures are in already. A run whose row does not
bind is left without any of it.

Only what is decided in the horizon recovers its cost: a capacity carried over from an
earlier one is sunk, the myopic pathway never revisits it, and what it earns is its own
matter rather than a condition on the alternative.
"""

import logging

import pandas as pd
import pypsa

from scripts._helpers import configure_logging, set_scenario_config
from scripts.mga.features.inequality.naming import measures_inequality
from scripts.mga.naming import (
    QUADRATIC,
    parse_feature,
    parse_measure,
    parse_mga_wildcard,
    parse_optimization_sense,
    parse_range,
)
from scripts.mga.nearoptimal import near_optimal_mu, objective_scale
from scripts.mga.population import read_population
from scripts.mga.registry import (
    CO2_OBJECTIVES,
    COST_OBJECTIVES,
    weighted_feature_contributions,
)
from scripts.regional.components import country_grouper

logger = logging.getLogger(__name__)

ASSETS: list[str] = ["Generator", "StorageUnit", "Store", "Line", "Link"]
GROUPBY: list = [country_grouper, "carrier"]
LEVELS: list[str] = ["component", "country", "carrier"]


def no_contributions() -> pd.Series:
    """
    An empty measurement, grouped the way the statistics of a network are.

    Returns
    -------
    pd.Series
        Nothing, per component class, country and carrier
    """
    return pd.Series(
        dtype=float, index=pd.MultiIndex.from_arrays([[], [], []], names=LEVELS)
    )


def group_contributions(n: pypsa.Network, contributions: pd.Series) -> pd.Series:
    """
    Group what the components contribute the way the statistics of the network are.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    contributions : pd.Series
        Contribution per component class and component, see `weighted_contributions`

    Returns
    -------
    pd.Series
        Contribution per component class, country and carrier
    """
    grouped = []
    for component, values in contributions.groupby(level="component"):
        values = values.droplevel("component")
        grouped.append(
            values.set_axis(
                pd.MultiIndex.from_arrays(
                    [
                        pd.Index([component] * len(values), name="component"),
                        country_grouper(n, component).reindex(values.index),
                        n.components[component].static["carrier"].reindex(values.index),
                    ]
                )
            )
        )

    if not grouped:
        return no_contributions()

    return pd.concat(grouped).groupby(level=LEVELS).sum()


def objective_premium(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    alternative_objective: str,
    mu: float,
    population: pd.Series | None = None,
) -> pd.Series:
    """
    Measure the premium the alternate objective function puts on what it weights.

    The weight of a decision variable, divided by the multiplier of the cost row, is the
    change in unit costs that makes the alternative the cost optimum of a market: a
    charge on what a `min-` objective holds down and a support for what a `max-` one
    calls for. Times the value the variable takes it is what the assets of a carrier are
    charged or paid over the horizon.

    Read off whatever the objective is built from, the way `set_mga_objective` builds
    it: the costs and the emissions of the country for the objectives named after them,
    see `COST_OBJECTIVES` and `CO2_OBJECTIVES`, and the carrier weights of the mga
    config for the rest, see `weighted_feature_contributions`, on the capacities the
    run decided on alone, the rest of the fleet standing outside the objective. Nothing
    on a range run, whose objective is the cost itself.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Carrier weights of the alternate objective function
    country : str | None
        Country the study is about, or None for a study without one
    alternative_objective : str
        Name of the alternate objective function the network was optimized for, empty
        on the cost optimal run
    mu : float
        Multiplier of the near optimal cost row, see `near_optimal_mu`
    population : pd.Series | None
        People per region, needed by the objectives spreading a quantity per head

    Returns
    -------
    pd.Series
        Premium per component class, country and carrier
    """
    if not alternative_objective or parse_range(alternative_objective) is not None:
        return no_contributions()

    feature = parse_feature(alternative_objective)

    def home(contribution: pd.Series) -> pd.Series:
        """What the country spends or emits, the way the objective is split."""
        if not country:
            return contribution
        return contribution[contribution.index.get_level_values("country") == country]

    if feature in COST_OBJECTIVES:
        contribution = home(
            getattr(n.statistics, feature)(components=ASSETS, groupby=GROUPBY)
        )
    elif feature in CO2_OBJECTIVES:
        emissions = n.statistics.energy_balance(
            components=["Link"], bus_carrier="co2", groupby=GROUPBY
        )
        contribution = emissions if feature.endswith("total") else home(emissions)
    else:
        contribution = group_contributions(
            n,
            weighted_feature_contributions(
                n,
                weights_config,
                feature,
                country,
                population,
                parse_measure(alternative_objective) or QUADRATIC,
                decisions=True,
            ),
        )
        if measures_inequality(feature):
            # An inequality objective is solved normalised by the rate it changes at,
            # see `set_mga_objective`, so its weights are on that scale
            contribution = contribution / objective_scale(n)

    return parse_optimization_sense(alternative_objective) * contribution / mu


def evaluate_cost_recovery(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    alternative_objective: str,
    population: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Check the assets of one solved network against the prices they face.

    The revenue of an asset is what it sells minus what it buys, both at the prices of
    the run, so a converter is left with the spread it earns and a store with what it
    makes on the price it moves energy across.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Carrier weights of the alternate objective function
    country : str | None
        Country the study is about, or None for a study without one
    alternative_objective : str
        Name of the alternate objective function the network was optimized for, empty
        on the cost optimal run
    population : pd.Series | None
        People per region, needed by the objectives spreading a quantity per head

    Returns
    -------
    pd.DataFrame
        Revenue, expenditure, premium and what is left over, per component class,
        country and carrier
    """
    mu = near_optimal_mu(n)

    # The rate belongs to the capital layer of the costs, see `near_optimal_mu`, which
    # is what a revenue is earned on wherever a price is set by capacity rather than by
    # fuel. An objective naming one layer alone, `min-capex` or `min-opex`, prices the
    # other a factor away, and the premium below is read off the weights of that
    # objective: what it states for those two is the distortion seen from this layer,
    # not the surcharge a market would put on the assets. Left as it is until the
    # premium is worked out per layer.
    capex = n.statistics.capex(components=ASSETS, groupby=GROUPBY)
    opex = n.statistics.opex(components=ASSETS, groupby=GROUPBY)

    recovery = pd.concat(
        {
            "revenue": n.statistics.revenue(components=ASSETS, groupby=GROUPBY) / mu,
            "expenditure": capex.add(opex, fill_value=0.0),
            "premium": objective_premium(
                n, weights_config, country, alternative_objective, mu, population
            ),
        },
        axis="columns",
    ).fillna(0.0)
    recovery["surplus"] = (
        recovery["revenue"] - recovery["expenditure"] - recovery["premium"]
    )

    return recovery.sort_index()


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "evaluate_cost_recovery",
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

    weights_config = snakemake.params.objective_weights
    country = snakemake.params.country
    population = read_population(snakemake.input.clustered_pop_layout)
    alternative_objective, _ = parse_mga_wildcard(snakemake.wildcards.mga)

    recovery = {}
    for horizon, path in zip(
        snakemake.params.planning_horizons, snakemake.input.networks, strict=True
    ):
        logger.info(f"Checking the cost recovery of {path}")

        n = pypsa.Network(path)
        recovery[horizon] = evaluate_cost_recovery(
            n, weights_config, country, alternative_objective, population
        )

        del n

    pd.concat(recovery, names=["planning_horizon"]).to_csv(
        snakemake.output.cost_recovery
    )
