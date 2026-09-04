# SPDX-FileCopyrightText: : 2025 The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Create summary CSV files for all scenario runs including costs, capacities,
capacity factors, curtailment, energy balances, prices and other metrics.
"""

import logging
from pathlib import Path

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

UNSOLVED = "unsolved"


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


def collected(files: dict[tuple, str], held) -> dict[tuple, str]:
    """
    The runs of the study the collector was handed a result of, see `study_files`.

    A run that did not solve is left out of the DAG rather than waited on, so what the
    collector reads is what its own inputs name; the runs are laid out over the whole
    study, see `individual_files`, and cut down to those.

    Parameters
    ----------
    files : dict[tuple, str]
        File per run of the study, see `individual_files`
    held : Iterable[str]
        Files the collecting rule was given, absolute or relative to the workflow

    Returns
    -------
    dict[tuple, str]
        File per run, keyed by the wildcards it was written for
    """
    held = {Path(file).resolve() for file in held}
    collected = {
        label: file for label, file in files.items() if Path(file).resolve() in held
    }
    for label in sorted(files.keys() - collected.keys()):
        logger.warning(f"No result of run {label}, which did not solve.")

    return collected


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake("make_global_summary")

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    unsolved = set()

    for kind in INDEX_COLS:
        logger.info(f"Creating global summary for {kind}")

        summaries_dict = individual_files(
            kind,
            snakemake.params.scenario,
            snakemake.params.mga_wildcards,
            snakemake.params.RDIR,
        )
        held = collected(summaries_dict, snakemake.input[kind])
        unsolved |= summaries_dict.keys() - held.keys()
        summaries_dict = held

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

    pd.DataFrame(sorted(unsolved), columns=LEVELS).to_csv(
        snakemake.output[UNSOLVED], index=False
    )
