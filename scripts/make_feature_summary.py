# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Collect the measured features of every near optimal pathway into one summary.
"""

import logging

import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config

logger = logging.getLogger(__name__)

LEVELS = [
    "cluster",
    "opt",
    "sector_opt",
    "planning_horizon",
    "alternative_objectives",
    "slack",
]


def pathway_files(scenario: dict, mga: dict, rdir: str) -> dict[tuple, str]:
    """
    Locate the measured features of every pathway, near optimal and cost optimal.

    Parameters
    ----------
    scenario : dict
        Configuration of the scenario wildcards
    mga : dict
        Configuration for mga study
    rdir : str
        Results directory of the run

    Returns
    -------
    dict[tuple, str]
        File per pathway, keyed by the wildcards it was measured for
    """
    runs = [
        (cluster, opt, sector_opt)
        for cluster in scenario["clusters"]
        for opt in scenario["opts"]
        for sector_opt in scenario["sector_opts"]
    ]
    alternatives = [("", "")] + [
        (alternative_objectives, slack)
        for alternative_objectives in mga["alternative_objectives"]
        for slack in mga["slack"]
    ]

    return {
        (*run, alternative_objectives, slack): (
            f"results/{rdir}csvs_mga/individual/features_s_{'_'.join(map(str, run))}"
            + (f"_{alternative_objectives}_{slack}" if alternative_objectives else "")
            + ".csv"
        )
        for run in runs
        for alternative_objectives, slack in alternatives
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
        snakemake.params.scenario, snakemake.params.mga, snakemake.params.RDIR
    )

    pathways = []
    for label, filename in files.items():
        logger.info(f"Collecting features of pathway {label}, from {filename}")

        features = pd.read_csv(filename, index_col=[0, 1])
        cluster, opt, sector_opt, alternative_objectives, slack = label
        features.columns = pd.MultiIndex.from_tuples(
            [
                (
                    cluster,
                    opt,
                    sector_opt,
                    horizon,
                    alternative_objectives,
                    slack,
                )
                for horizon in features.columns
            ],
            names=LEVELS,
        )
        pathways.append(features)

    pd.concat(pathways, axis="columns").to_csv(snakemake.output.features)
