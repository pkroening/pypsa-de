# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Collect the measured features of every near optimal pathway into one summary.
"""

import logging

import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config
from scripts.make_global_summary import LEVELS

logger = logging.getLogger(__name__)


def pathway_files(scenario: dict, mga_wildcards: dict, rdir: str) -> dict[tuple, str]:
    """
    Locate the measured features of every pathway, near optimal and cost optimal.

    Parameters
    ----------
    scenario : dict
        Configuration of the scenario wildcards
    mga_wildcards : dict
        The `{mga}` wildcard of every run, see `_mga.mga_wildcards`
    rdir : str
        Results directory of the run

    Returns
    -------
    dict[tuple, str]
        File per pathway, keyed by the wildcards it was measured for
    """
    return {
        (cluster, opt + sector_opt, *alternative): (
            f"results/{rdir}csvs/individual/features_s_{cluster}_{opt}_{sector_opt}{suffix}.csv"
        )
        for cluster in scenario["clusters"]
        for opt in scenario["opts"]
        for sector_opt in scenario["sector_opts"]
        for alternative, suffix in mga_wildcards.items()
    }


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "make_feature_summary",
            configfiles=[
                "config/myopic-mga/config.default.yaml",
                "config/myopic-mga/config.test.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    files = pathway_files(
        snakemake.params.scenario, snakemake.params.mga_wildcards, snakemake.params.RDIR
    )

    pathways = []
    for label, filename in files.items():
        logger.info(f"Collecting features of pathway {label}, from {filename}")

        features = pd.read_csv(filename, index_col=[0, 1])
        features.columns = pd.MultiIndex.from_tuples(
            [(*label, horizon) for horizon in features.columns], names=LEVELS
        )
        pathways.append(features)

    pd.concat(pathways, axis="columns").to_csv(snakemake.output.features)
