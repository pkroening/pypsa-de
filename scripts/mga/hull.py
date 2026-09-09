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
space properly, with hundreds of directions drawn in the plane they project onto;
Turan et al. (2026), https://doi.org/10.1016/j.compchemeng.2026.109630, bound it from
inside and outside at once.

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
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

logger = logging.getLogger(__name__)

TRIANGLE: int = 3
SLICE_LEVELS: int = 50
SLICE_INSET: float = 0.01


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


def hull_halfspaces(points: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """
    The hull of a space as the inequalities `A x <= b` bounding it.

    Parameters
    ----------
    points : pd.DataFrame
        Value per scenario and feature, see `projection`

    Returns
    -------
    tuple[np.ndarray, np.ndarray] | None
        Left and right hand side of the inequalities, None where the pathways span no
        body of the space they are read in
    """
    try:
        hull = ConvexHull(points.to_numpy())
    except QhullError:
        logger.warning(
            f"The study spans no body in {list(points.columns)}, so it is not sliced."
        )
        return None

    return hull.equations[:, :-1], -hull.equations[:, -1]


def slice_widths(
    halfspaces: tuple[np.ndarray, np.ndarray],
    columns: pd.Index,
    dim: str,
    at: float,
) -> pd.Series:
    """
    How far the space still reaches in every other feature once one is fixed.

    The width of a slice in a feature is what a linear program run both ways over the
    inequalities of the hull reaches, see `hull_halfspaces`. A slice the space does not
    reach is empty and carries no width, the convention of the reference, and neither
    does one it only touches.

    Parameters
    ----------
    halfspaces : tuple[np.ndarray, np.ndarray]
        Inequalities bounding the space, see `hull_halfspaces`
    columns : pd.Index
        The features spanning it, in the order the inequalities are written in
    dim : str
        Feature held fixed
    at : float
        Value it is held at

    Returns
    -------
    pd.Series
        Width per remaining feature
    """
    left, right = halfspaces
    fixed = np.eye(len(columns))[columns.get_loc(dim)]

    widths = {}
    for other in columns.drop(dim):
        along = np.eye(len(columns))[columns.get_loc(other)]
        ends = [
            linprog(
                sense * along,
                A_ub=left,
                b_ub=right,
                A_eq=[fixed],
                b_eq=[at],
                bounds=(None, None),
            )
            for sense in (1.0, -1.0)
        ]
        low, high = ends
        # A slice the space only touches is a point, and the tolerance the hull is
        # described to can put the two ends of it the wrong way around
        widths[other] = (
            max(-high.fun - low.fun, 0.0) if low.success and high.success else 0.0
        )

    return pd.Series(widths)


def mean_widths(
    points: pd.DataFrame, dim: str, levels: int = SLICE_LEVELS
) -> pd.Series:
    """
    The mean width of the explored space as one of its features is swept.

    Equation (5) of the reference, read on the one region the study explores: one
    feature is held at a value, and what is left of the space is measured by the mean
    of its widths in the features that are not. A space holds one unit, see
    `projection_spaces`, which is what those widths are averaged in.

    The hull is put on one scale before it is cut, the same for every feature, so that
    the shape it is measured on is the one the study found.

    The sweep stops short of the two ends, `SLICE_INSET` of the way in, the way the
    reference does. A cut laid exactly on the extreme of a feature sits on the boundary
    of the hull, where a facet either resolves or collapses depending on how the
    inequalities condition: the same cut of a hull and of a hull built from more points
    was seen to read a whole facet in one case and nothing in the other. What that
    would cost is not one stray value but the whole curve, the widest mean width being
    what `flexibility` divides by.

    Parameters
    ----------
    points : pd.DataFrame
        Value per scenario and feature, see `projection`
    dim : str
        Feature held fixed, swept between the lowest and the highest value the study
        reached, stopping `SLICE_INSET` short of either
    levels : int
        Number of values it is held at

    Returns
    -------
    pd.Series
        Mean width per value the feature is held at, in the unit of the space, empty
        where the study spans no body
    """
    scale = float(np.abs(points.to_numpy()).max()) or 1.0
    halfspaces = hull_halfspaces(points / scale)
    if halfspaces is None:
        return pd.Series(dtype=float, name=dim)

    low, high = points[dim].min(), points[dim].max()
    cuts = low + np.linspace(SLICE_INSET, 1 - SLICE_INSET, levels) * (high - low)

    return pd.Series(
        {
            cut: slice_widths(halfspaces, points.columns, dim, cut / scale).mean()
            * scale
            for cut in cuts
        },
        name=dim,
    )


def flexibility(
    points: pd.DataFrame, dim: str, levels: int = SLICE_LEVELS
) -> pd.Series:
    """
    How much of the design flexibility of a study is left at a value of one feature.

    Equation (6) of the reference: the mean width of the space, see `mean_widths`,
    against the widest it gets over the feature swept. One where the study is freest in
    everything else, zero where fixing this feature leaves it nothing.

    Parameters
    ----------
    points : pd.DataFrame
        Value per scenario and feature, see `projection`
    dim : str
        Feature held fixed
    levels : int
        Number of values it is held at

    Returns
    -------
    pd.Series
        Share of the widest mean width, per value the feature is held at
    """
    widths = mean_widths(points, dim, levels)
    widest = widths.max()

    return widths / widest if widest > 0 else widths
