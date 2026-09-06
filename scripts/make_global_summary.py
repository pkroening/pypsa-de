# SPDX-FileCopyrightText: : 2025 The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Create summary CSV files for all scenario runs including costs, capacities,
capacity factors, curtailment, energy balances, prices and other metrics.
"""

import logging

import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config

logger = logging.getLogger(__name__)

INDEX_COLS = {
    "nodal_costs": 4,
    "nodal_capacities": 3,
    "nodal_capacity_factors": 3,
    "capacity_factors": 2,
    "costs": 3,
    "capacities": 2,
    "curtailment": 1,
    "energy": 2,
    "energy_balance": 3,
    "nodal_energy_balance": 4,
    "prices": 1,
    "weighted_prices": 1,
    "market_values": 1,
    "metrics": 1,
}

LEVELS = ["cluster", "opt", "alternative_objectives", "slack", "planning_horizon"]


def individual_files(
    kind: str,
    scenario: dict,
    mga_wildcards: dict[tuple[str, str], str],
    rdir: str,
    per_horizon: bool = True,
) -> dict[tuple, str]:
    """
    Locate the individual result of every run the study spans, see `mga_wildcards`.

    A rule writing one file per planning horizon is collected with the horizon in the
    key, one writing the whole pathway at once carries its horizons in the columns of
    the file already and is collected without it.

    Parameters
    ----------
    kind : str
        Name of the result, the subdirectory of `csvs/individual` holding it
    scenario : dict
        Configuration of the scenario wildcards
    mga_wildcards : dict[tuple[str, str], str]
        The `{mga}` wildcard of every run, see `mga_wildcards`
    rdir : str
        Results directory of the run
    per_horizon : bool
        Whether the rule writes one file per planning horizon

    Returns
    -------
    dict[tuple, str]
        File per run, keyed by the wildcards it was written for, in the order of `LEVELS`
    """
    horizons = (
        [((horizon,), f"_{horizon}") for horizon in scenario["planning_horizons"]]
        if per_horizon
        else [((), "")]
    )

    return {
        (cluster, opt + sector_opt, *alternative, *key): (
            f"results/{rdir}csvs/individual/{kind}/"
            f"wildcards-{cluster}_{opt}_{sector_opt}{horizon}{suffix}.csv"
        )
        for cluster in scenario["clusters"]
        for opt in scenario["opts"]
        for sector_opt in scenario["sector_opts"]
        for key, horizon in horizons
        for alternative, suffix in mga_wildcards.items()
    }


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake("make_global_summary")

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    for kind in snakemake.output.keys():
        logger.info(f"Creating global summary for {kind}")

        summaries_dict = individual_files(
            kind,
            snakemake.params.scenario,
            snakemake.params.mga_wildcards,
            snakemake.params.RDIR,
        )

        columns = pd.MultiIndex.from_tuples(
            summaries_dict.keys(),
            names=LEVELS,
        )

        summaries = []
        for _, filename in summaries_dict.items():
            s = pd.read_csv(filename, index_col=list(range(INDEX_COLS[kind])))
            summaries.append(s)

        summaries = pd.concat(summaries, axis=1)

        summaries.columns = columns

        summaries.sort_index().to_csv(snakemake.output[kind])

        del summaries
