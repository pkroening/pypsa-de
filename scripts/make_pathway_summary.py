# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Collect what was measured of every near optimal pathway into one summary per kind.

A pathway is evaluated as a whole rather than horizon by horizon, see
`evaluate_features`, `evaluate_constraints` and `evaluate_cost_recovery`, so one file
already holds every planning horizon of one run. Collecting them is putting the runs
side by side under the columns the rest of the study is read by, see `LEVELS`.

The features of a pathway are written with the horizons in the columns already and the
other two with them in the index, beside several measured quantities. Those are turned
around here, so that every summary of the study carries `LEVELS` in its columns and can
be read by the same machinery: the quantity becomes the first level of the index, the
way `nodal_costs` carries the two layers of a cost.

Putting the runs side by side is what first makes the study a study, so what is measured
of the study rather than of one pathway is written here as well, see `with_flexibility`.
"""

import logging

import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config
from scripts.make_global_summary import LEVELS, collected, individual_files
from scripts.mga.flexibility import with_flexibility
from scripts.mga.labels import named_rows

logger = logging.getLogger(__name__)

INDEX_COLS: dict[str, int] = {
    "features": 2,
    "constraints": 3,
    "cost_recovery": 4,
}

HORIZON: str = "planning_horizon"
MEASURE: str = "measure"
FEATURES: str = "features"


def read_pathway(file_path: str, index_cols: int) -> pd.DataFrame:
    """
    Read what was measured of one pathway, with its planning horizons in the columns.

    A file carrying the horizons in its index is turned around, which moves the
    quantities it measures into the index in their place. Counts come back as floats
    that way, the price of holding them next to the multipliers they belong to.

    Parameters
    ----------
    file_path : str
        Measurements of one pathway, see `evaluate_features` and its siblings
    index_cols : int
        Number of index columns the file carries, see `INDEX_COLS`

    Returns
    -------
    pd.DataFrame
        Value per measured row and planning horizon
    """
    pathway = pd.read_csv(file_path, index_col=list(range(index_cols)))
    pathway.index = named_rows(pathway.index)
    if HORIZON not in pathway.index.names:
        return pathway

    rows = [level for level in pathway.index.names if level != HORIZON]

    return (
        pathway.rename_axis(columns=MEASURE)
        .stack()
        .unstack(HORIZON)
        .reorder_levels([MEASURE, *rows])
    )


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "make_pathway_summary",
            kind="features",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    kind = snakemake.wildcards.kind
    files = individual_files(
        kind,
        snakemake.params.scenario,
        snakemake.params.mga_wildcards,
        snakemake.params.RDIR,
        per_horizon=False,
    )

    files = collected(files, snakemake.input.pathways)

    pathways = []
    for label, filename in files.items():
        logger.info(f"Collecting the {kind} of pathway {label}, from {filename}")

        pathway = read_pathway(filename, INDEX_COLS[kind])
        pathway.columns = pd.MultiIndex.from_tuples(
            [(*label, horizon) for horizon in pathway.columns], names=LEVELS
        )
        pathways.append(pathway)

    summary = pd.concat(pathways, axis="columns")
    if kind == FEATURES:
        summary = with_flexibility(
            summary, snakemake.params.projections, snakemake.params.country
        )

    summary.to_csv(snakemake.output.summary)
