# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The shape the explored near optimal pathways span, a few features at a time.

Every alternative pushes a pathway to the extreme of one feature, so the pathways of a
study are points on the boundary of the near optimal space and their convex hull is what
the study has shown to be reachable. It is an inner approximation twice over: the search
runs along the named features rather than in every direction, so a corner between two of
them is cut off, and a myopic pathway carries its own cost bound per horizon, so a point
between two pathways was not itself solved. Read as what the study found, not as the
space itself. Van Greevenbroek, Grochowicz, Zeyringer and Benth (2025),
https://doi.org/10.1038/s41893-025-01556-2, approximate the space with hundreds of
directions drawn in the plane they project onto; Turan et al. (2026),
https://doi.org/10.1016/j.compchemeng.2026.109630, bound it from inside and outside at
once.

The dimensions are named rather than collected: the mga config gives one list per space,
see `projection_spaces`, every space holding one unit so that a width of one dimension
can be put next to a width of another, the way the reference prices all of its axes in
billions of euro. Two features lie orders of magnitude apart even in one unit and qhull
works off one tolerance, so the points are put on the unit square before the hull is
taken and the vertices are read back off the points themselves.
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
    The features spanning every space of `mga: projections:`, the ones the study did not
    measure dropped and a space left with fewer than two skipped.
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
    The pathways of a study in the features `dims`, the ones missing any of them
    dropped.
    """
    return cloud.reindex(columns=list(dims)).dropna()


def hull_polygon(points: pd.DataFrame) -> pd.DataFrame:
    """
    The scenarios on the outline of a plane, in the order they are walked, open. Points
    on a line or on top of one another span no area, which qhull refuses; the segment
    between the two extremes is the outline then.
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
    The hull of a space as the inequalities `A x <= b` bounding it, None where the
    pathways span no body of the space.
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
    How far the space reaches in every other feature once `dim` is held at `at`: a
    linear program run both ways over the inequalities of the hull, the columns in the
    order the inequalities are written in. A slice the space does not reach, or only
    touches, carries no width, the convention of the reference.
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
    The mean width of the explored space as `dim` is swept, equation (5) of the
    reference on the one region the study explores: the feature is held at `levels`
    values between the lowest and the highest it reached and what is left of the space
    is the mean of its widths in the other features, in the unit of the space. The hull
    is put on one scale before it is cut. The sweep stops `SLICE_INSET` short of both
    ends: a cut on the boundary of the hull resolves or collapses with the conditioning
    of the inequalities, and the widest mean width is what `flexibility` divides by.
    Empty where the study spans no body.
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
    How much of the design flexibility is left at a value of `dim`, equation (6) of the
    reference: the mean width of the space, see `mean_widths`, against the widest it
    gets over the sweep. One where the study is freest in everything else, zero where
    fixing the feature leaves it nothing.
    """
    widths = mean_widths(points, dim, levels)
    widest = widths.max()

    return widths / widest if widest > 0 else widths
