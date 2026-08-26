# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Measure the design flexibility the near optimal pathways leave, per horizon and slack.

Unlike a feature, which every run carries one of, flexibility is a property of the
study as a whole: it takes the whole set of runs to say how far apart the designs of a
horizon lie. What the runs span is read here once the summary has collected them, see
`_flexibility` for the geometry and for what the hull of them does and does not bound.

Near optimal spaces are nested, a design within 2.5 % of the optimum being within 5 %
of it as well, so the designs of the tighter slacks are counted towards the wider ones
unless the config says otherwise. They rarely reach the boundary there, but they cost
nothing and a hull needs one design more than the space has dimensions to have any
volume at all.
"""

import logging

import pandas as pd

from scripts._flexibility import design_coordinates, design_variables, hull_measures
from scripts._helpers import configure_logging, set_scenario_config
from scripts._mga import clean_columns
from scripts.make_global_summary import LEVELS

logger = logging.getLogger(__name__)

HULL_LEVELS: list[str] = ["cluster", "opt", "slack", "planning_horizon"]


def read_capacities(file_path: str) -> pd.DataFrame:
    """
    Read the optimal capacities of every run back off the summary.

    Parameters
    ----------
    file_path : str
        Summary of all pathways, see `make_global_summary`

    Returns
    -------
    pd.DataFrame
        Capacity per component, location and carrier, of every run of the study
    """
    capacities = pd.read_csv(
        file_path, index_col=[0, 1, 2], header=list(range(len(LEVELS)))
    )
    capacities.columns = clean_columns(capacities.columns)

    return capacities


def measure_flexibility(
    coordinates: pd.DataFrame, nested_slacks: bool = True
) -> pd.DataFrame:
    """
    Measure the room the designs of every horizon and slack leave each other.

    The cost optimal design is near optimal at every slack and enters every hull. What
    a design variable is scaled by is the most any run of the study puts up of it, so
    that the measures of the horizons and slacks are on one scale and can be compared.

    Parameters
    ----------
    coordinates : pd.DataFrame
        Coordinate per design variable, of every run of the study, see
        `design_coordinates`
    nested_slacks : bool
        Whether the designs of the tighter slacks are counted towards the wider ones

    Returns
    -------
    pd.DataFrame
        Value per measure and design variable, of every run, slack and horizon
    """
    scale = coordinates.max(axis="columns").replace(0.0, 1.0)
    slacks = sorted(
        {slack for slack in coordinates.columns.get_level_values("slack") if slack},
        key=float,
    )
    if not slacks:
        raise ValueError(
            "The summary holds the cost optimal run alone, which is one design and "
            "spans no space."
        )

    grouped = coordinates.T.groupby(
        level=["cluster", "opt", "planning_horizon"], sort=False
    )

    measures = {}
    for (cluster, opt, horizon), designs in grouped:
        searched = designs.index.get_level_values("slack")
        for slack in slacks:
            within = [
                not s or (float(s) <= float(slack) if nested_slacks else s == slack)
                for s in searched
            ]
            logger.info(
                f"Measuring the flexibility of {horizon} at a slack of {slack}, over "
                f"{sum(within)} designs"
            )
            measures[(cluster, opt, slack, horizon)] = hull_measures(
                designs[within], scale
            )

    return pd.DataFrame(measures).rename_axis(columns=HULL_LEVELS)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "evaluate_flexibility",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    flexibility = snakemake.params.flexibility or {}
    features_config = snakemake.params.features

    variables = design_variables(features_config, flexibility.get("design_variables"))
    logger.info(
        f"Spanning the design space of {snakemake.params.country} by {variables}"
    )

    coordinates = design_coordinates(
        read_capacities(snakemake.input.nodal_capacities),
        features_config,
        variables,
        snakemake.params.country,
    )
    coordinates.to_csv(snakemake.output.design_space)

    measures = measure_flexibility(coordinates, flexibility.get("nested_slacks", True))
    measures.to_csv(snakemake.output.flexibility)
