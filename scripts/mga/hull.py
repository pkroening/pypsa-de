# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The shape the explored near optimal pathways span, two features at a time.

Every alternative pushes a pathway to the extreme of one feature, so the pathways of a
study are points on the boundary of the near optimal space and the convex hull of them
is what the study has shown to be reachable. It is an inner approximation twice over:
the search runs along the features it names rather than in every direction, so a corner
between two of them is cut off, and a myopic pathway carries its own cost bound per
horizon, so a point between two pathways is not by itself one that was solved. Read as
what the study found, not as the near optimal space itself. Van Greevenbroek, Grochowicz,
Zeyringer and Benth (2025), https://doi.org/10.1038/s41893-025-01556-2, approximate the
space properly, with hundreds of directions drawn in the plane they project onto.

A pair of features carries two incomparable units, and qhull works off one tolerance for
all of them, so the points are put on the unit square before the hull is taken and the
vertices are read back off the points themselves.
"""

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from scripts.mga.naming import parse_feature

TRIANGLE: int = 3


def searched_features(objectives: list[str]) -> list[str]:
    """
    The features the study put a vertex on, in the order it searched them.

    A projection is only worth as much as the search that spans it: a feature no
    objective names is measured along for the ride and takes whatever the extremes of
    the others leave it, so the hull says nothing about how far it could have gone.

    Parameters
    ----------
    objectives : list[str]
        Names of the alternate objective functions, see `Study`

    Returns
    -------
    list[str]
        Name of the feature every objective is searched along, each of them once
    """
    return list(dict.fromkeys(parse_feature(objective) for objective in objectives))


def projection(cloud: pd.DataFrame, dims: tuple[str, str]) -> pd.DataFrame:
    """
    The pathways of a study in two of their features.

    Parameters
    ----------
    cloud : pd.DataFrame
        Value per scenario and feature, see `scenario_frame`
    dims : tuple[str, str]
        The two features spanning the plane

    Returns
    -------
    pd.DataFrame
        Value per scenario and feature, the pathways missing either one dropped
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
    """Put both features on [0, 1], a feature the study cannot move at zero."""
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
