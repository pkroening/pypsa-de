# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The shape the explored near optimal pathways span, a few features at a time.

Every alternative pushes a pathway to the extreme of one feature, so the pathways of a
study are points on the boundary of the near optimal space and the convex hull of them
is what the study has shown to be reachable. It is an inner approximation twice over:
the search runs along the features it names rather than in every direction, so a corner
between two of them is cut off, and a myopic pathway carries its own cost bound per
horizon, so a point between two pathways is not by itself one that was solved. Read as
what the study found, not as the near optimal space itself. Van Greevenbroek, Grochowicz,
Zeyringer and Benth (2025), https://doi.org/10.1038/s41893-025-01556-2, approximate the
space properly, with hundreds of directions drawn in the plane they project onto.

The study measures far more features than a shape can be read in, and most of them
answer a question of their own rather than spanning a design space with the others. So
the dimensions are named rather than collected: the mga config gives one list per space,
see `projection_spaces`, and both the projections and the indicators read within a
space. Every space holds one unit, which is what lets a width of one dimension be put
next to a width of another; the reference does the same, pricing all eight of its axes
in billions of euro.

A pair of features carries values orders of magnitude apart even in one unit, and qhull
works off one tolerance for all of them, so the points are put on the unit square before
the hull is taken and the vertices are read back off the points themselves.
"""

import logging
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

logger = logging.getLogger(__name__)

TRIANGLE: int = 3


def projection_spaces(
    projections_config: dict, measured: pd.Index
) -> dict[str, list[str]]:
    """
    The features spanning every space the study is looked at in.

    Parameters
    ----------
    projections_config : dict
        Features per space, given under `mga: projections:`
    measured : pd.Index
        Features the study holds, see `evaluate_features`

    Returns
    -------
    dict[str, list[str]]
        Features per space, the ones the study did not measure dropped and a space
        left without a plane to span with them
    """
    spaces = {}
    for space, dims in (projections_config or {}).items():
        held = [dim for dim in dims or [] if dim in measured]
        missing = [dim for dim in dims or [] if dim not in measured]
        if missing:
            logger.warning(f"The study measures no {missing} to span {space} with.")
        if len(held) < 2:
            logger.warning(f"Skipping {space}, which {held} spans no projection of.")
            continue
        spaces[space] = held

    return spaces


def dimension_pairs(dims: list[str]) -> list[tuple[str, str]]:
    """Every plane a space is projected onto, in the order the config names it."""
    return list(combinations(dims, 2))


def projection(cloud: pd.DataFrame, dims: tuple[str, ...]) -> pd.DataFrame:
    """
    The pathways of a study in a few of their features.

    Parameters
    ----------
    cloud : pd.DataFrame
        Value per scenario and feature, see `scenario_frame`
    dims : tuple[str, ...]
        The features spanning the space

    Returns
    -------
    pd.DataFrame
        Value per scenario and feature, the pathways missing any one of them dropped
    """
    return cloud.reindex(columns=list(dims)).dropna()


def hull_polygon(points: pd.DataFrame) -> pd.DataFrame:
    """
    Walk the outline of a projected set of pathways.

    A study whose points fall on a line or on top of one another spans no area, and
    qhull refuses to build a hull of it; what is drawn then is the segment its two
    extremes span, which is the outline just the same.

    Parameters
    ----------
    points : pd.DataFrame
        Value per scenario and feature, in exactly two features, see `projection`

    Returns
    -------
    pd.DataFrame
        The scenarios sitting on the outline, in the order they are walked, open: the
        last vertex is not the first one again
    """
    if len(points.columns) != 2:
        raise ValueError(
            f"A plane is spanned by two features, got {list(points.columns)}"
        )

    if len(points) < TRIANGLE:
        return points

    scaled = unit_square(points)
    try:
        hull = ConvexHull(scaled.to_numpy())
    except QhullError:
        return points.loc[extremes(scaled)]

    return points.iloc[hull.vertices]


def unit_square(points: pd.DataFrame) -> pd.DataFrame:
    """Put every feature on [0, 1], one the study cannot move at zero."""
    low, high = points.min(), points.max()
    span = (high - low).where(lambda s: s > 0, 1.0)

    return points.sub(low).div(span)


def extremes(scaled: pd.DataFrame) -> pd.Index:
    """The two pathways furthest apart, what a degenerate projection is outlined by."""
    along = scaled.to_numpy() @ principal_direction(scaled)
    ends = dict.fromkeys([int(np.argmin(along)), int(np.argmax(along))])

    return scaled.index[list(ends)]


def principal_direction(scaled: pd.DataFrame) -> np.ndarray:
    """The direction a flat set of points is spread along."""
    centered = scaled.to_numpy() - scaled.to_numpy().mean(axis=0)
    _, _, right = np.linalg.svd(centered, full_matrices=False)

    return right[0]
