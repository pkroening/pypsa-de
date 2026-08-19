# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Calculate cumulative costs for myopic foresight scenarios.
"""

import logging

import numpy as np
import pandas as pd

try:
    from numpy import trapezoid
except ImportError:
    # before numpy 2.0
    from numpy import trapz as trapezoid

from scripts._helpers import configure_logging, set_scenario_config
from scripts.make_global_summary import LEVELS

idx = pd.IndexSlice
logger = logging.getLogger(__name__)


def calculate_cumulative_cost(costs, planning_horizons):
    cumulative_cost = pd.DataFrame(
        index=costs.sum().index,
        columns=pd.Series(data=np.arange(0, 0.1, 0.01), name="social discount rate"),
    )

    # discount cost and express them in money value of planning_horizons[0]
    for r in cumulative_cost.columns:
        cumulative_cost[r] = [
            costs.sum()[index] / ((1 + r) ** (index[-1] - planning_horizons[0]))
            for index in cumulative_cost.index
        ]

    # integrate cost throughout the transition path
    scenarios = cumulative_cost.index.droplevel("planning_horizon").unique()
    for r in cumulative_cost.columns:
        for scenario in scenarios:
            cumulative_cost.loc[(*scenario, "cumulative cost"), r] = trapezoid(
                cumulative_cost.loc[idx[(*scenario, planning_horizons)], r].values,
                x=planning_horizons,
            )

    return cumulative_cost


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "make_cumulative_costs",
            configfiles=[
                "config/myopic-mga/config.default.yaml",
                "config/myopic-mga/config.test.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    costs = pd.read_csv(
        snakemake.input.costs, index_col=[0, 1, 2], header=list(range(len(LEVELS)))
    )

    # clean multiindex: handle empty scenario levels & make planning horizons numeric
    costs.columns = pd.MultiIndex.from_tuples(
        [
            tuple(
                pd.to_numeric(value)
                if level == "planning_horizon"
                else ("" if str(value).startswith("Unnamed:") else value)
                for level, value in zip(LEVELS, column)
            )
            for column in costs.columns
        ],
        names=LEVELS,
    )

    planning_horizons = snakemake.params.scenario["planning_horizons"]

    cumulative_cost = calculate_cumulative_cost(costs, planning_horizons)
    cumulative_cost.to_csv(snakemake.output[0])
