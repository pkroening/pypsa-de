# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
How much of a design space every near optimal pathway leaves the study.

Equation (6) of Van Greevenbroek, Grochowicz, Zeyringer and Benth (2025),
https://doi.org/10.1038/s41893-025-01556-2, see `flexibility`, read at the value a
pathway takes rather than swept: committing to what one pathway does in one feature
leaves the space of the others as wide as the indicator says, one where the study is
freest and zero where the choice pins everything else down.

The indicator is a property of the study rather than of a solved network, the hull of
every pathway a slack holds being what it is measured on, so it is written where the
study first exists in one frame, see `make_pathway_summary`, in the same rows and
columns as the features, named `flex_` after the feature held fixed and after the space
as a whole. The cost optimal pathway is held by every slack and carries a column per
slack, see `scenario_frame`. The value is read off the swept curve rather than at the
point itself: an alternative sits on the boundary of the hull, where a slice either
resolves a whole facet or collapses, see `mean_widths`.
"""

import logging

import numpy as np
import pandas as pd

from scripts.make_global_summary import LEVELS
from scripts.mga.hull import (
    SLICE_LEVELS,
    flexibility,
    projection,
    projection_spaces,
)
from scripts.mga.study import COST_OPTIMAL, Study, by_scenario, clouds_of

logger = logging.getLogger(__name__)

PREFIX: str = "flex_"
REGION: str = "region"


def indicator_name(feature: str) -> str:
    """Name the flexibility a feature is committed to after the feature itself."""
    return PREFIX + feature


def measured_pathways(cloud: pd.DataFrame, objectives: list[str]) -> list[str]:
    """
    The pathways of a cloud written at the slack it was pooled for, the cost optimal one
    included: a pathway of a tighter search says something about a wider space, see
    `clouds_of`, but is written in the column of its own slack.
    """
    return [
        scenario
        for scenario in cloud.index
        if scenario == COST_OPTIMAL or scenario in objectives
    ]


def cloud_flexibility(
    cloud: pd.DataFrame,
    spaces: dict[str, list[str]],
    objectives: list[str],
    levels: int,
) -> pd.DataFrame:
    """
    The flexibility every pathway of one cloud leaves in every feature of its space, the
    share of the widest mean width per scenario and indicator, read off the swept curve
    of `flexibility` at the value the pathway takes. A space is measured as a whole
    beside its features, by the mean over them, one number to read a horizon by.
    """
    scenarios = measured_pathways(cloud, objectives)
    indicators: dict[str, pd.Series] = {}
    measured: set[str] = set()

    for space, dims in spaces.items():
        points = projection(cloud, tuple(dims))
        held = [scenario for scenario in scenarios if scenario in points.index]
        spanned = {}

        for dim in dims:
            if dim in measured:
                logger.warning(f"{dim} spans more than one space, measured in one.")
                continue

            curve = flexibility(points, dim, levels)
            if curve.empty:
                continue

            measured.add(dim)
            spanned[indicator_name(dim)] = pd.Series(
                np.interp(
                    points.loc[held, dim].to_numpy(),
                    curve.index.to_numpy(),
                    curve.to_numpy(),
                ),
                index=held,
            )

        if not spanned:
            logger.warning(f"Nothing of {space} is left to measure its flexibility by.")
            continue

        indicators[indicator_name(space)] = pd.DataFrame(spanned).mean(axis="columns")
        indicators |= spanned

    return pd.DataFrame(indicators)


def study_flexibility(
    features: pd.DataFrame, spaces: dict[str, list[str]], study: Study, levels: int
) -> pd.DataFrame:
    """
    Measure every pathway of a study, see `cloud_flexibility`, per indicator and
    scenario, the cost optimal pathway carried once per slack.
    """
    scenarios = by_scenario(features, study.horizons)
    columns = {}

    for run in study.runs:
        clouds = clouds_of(scenarios, study, run)

        for horizon, by_slack in clouds.items():
            for slack, cloud in by_slack.items():
                logger.info(f"Measuring the flexibility of {horizon} at s={slack}")
                measured = cloud_flexibility(cloud, spaces, study.objectives, levels)

                for scenario, values in measured.iterrows():
                    objective = "" if scenario == COST_OPTIMAL else scenario
                    columns[(*run, objective, slack, horizon)] = values

    if not columns:
        return pd.DataFrame(
            columns=pd.MultiIndex.from_arrays([[]] * len(LEVELS), names=LEVELS)
        )

    return pd.DataFrame(columns).rename_axis(columns=LEVELS)


def with_flexibility(
    summary: pd.DataFrame,
    projections_config: dict,
    region: str,
    levels: int = SLICE_LEVELS,
) -> pd.DataFrame:
    """
    Write the flexibility of every pathway of `region` underneath the features it was
    measured for, one row per indicator; the summary unchanged where the study spans no
    space to measure one in.
    """
    study = Study.spanned_by(summary.columns)
    if not study.spans_alternatives:
        logger.warning("No near optimal pathways found, skipping the flexibility.")
        return summary

    if region not in summary.index.get_level_values(REGION):
        logger.warning(f"No features measured for {region}, skipping the flexibility.")
        return summary

    features = summary.xs(region, level=REGION).dropna(how="all")
    spaces = projection_spaces(projections_config, features.index)
    if not spaces:
        logger.warning("No space is spanned by what the study measured.")
        return summary

    indicators = study_flexibility(features, spaces, study, levels)
    if indicators.empty:
        logger.warning("No space the study spans holds a body to measure.")
        return summary

    indicators.index = pd.MultiIndex.from_product(
        [indicators.index, [region]], names=summary.index.names
    )

    return pd.concat([summary, indicators])
