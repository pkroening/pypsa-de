# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Collect the measured features of every near optimal pathway into one summary.
"""

import logging

import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config
from scripts.make_global_summary import LEVELS, individual_files

logger = logging.getLogger(__name__)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "make_feature_summary",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    files = individual_files(
        "features",
        snakemake.params.scenario,
        snakemake.params.mga_wildcards,
        snakemake.params.RDIR,
        per_horizon=False,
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
