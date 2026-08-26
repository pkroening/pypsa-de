# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The design space the near optimal pathways span, and how much room is left in it.

Every run of the study reports one design, and a run searching a technology to one of
its ends reports the design at that end. Read together they are a cloud of points in
the space a handful of design variables span, and the convex hull of that cloud is what
the study has shown of the near optimal space, after van Greevenbroek, Grochowicz,
Zeyringer and Benth (2025), https://doi.org/10.1038/s41893-025-01556-2.

The design variables are the technology features of the mga config, so that the space
is spanned by the very directions the study searched along, see `_mga`: a coordinate
nothing was optimized for leaves the cloud flat and the hull without volume.

What the hull holds is the spread of the designs the study reached rather than the
feasible set of one optimization. Every vertex is a design the model solved, so the
width of the cloud is a lower bound on the width of the near optimal space. Its volume
bounds nothing: the search visits the ends of a handful of directions rather than the
whole boundary, which leaves the hull inside the space, and a myopic pathway carries
the capacities of its own past into the horizon, which leaves the designs reachable
there short of a convex set.
"""

import logging

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from scripts._mga import STATIC, get_feature_weights, measures_equality

logger = logging.getLogger(__name__)

TOTAL: str = "total"
MEASURE_LEVELS: list[str] = ["measure", "design_variable"]
RANK_TOLERANCE: float = 1e-9


def design_variables(
    features_config: dict, requested: list[str] | None = None
) -> list[str]:
    """
    The features spanning the design space, in the order they are read.

    A design variable is a feature carrying static weights, a capacity the study can
    search along; a flow, a cost or a dispersion is measured on a design rather than
    being one of its coordinates. Without a list of its own the space is spanned by
    every one of them.

    Parameters
    ----------
    features_config : dict
        Features of the mga config
    requested : list[str] | None
        Features to span the space with, or None for all of them

    Returns
    -------
    list[str]
        Name of every design variable
    """
    available = [
        feature
        for feature, spec in (features_config or {}).items()
        if STATIC in ((spec or {}).get("weights") or {})
        and not measures_equality(feature)
    ]

    if requested is None:
        return available

    unknown = [variable for variable in requested if variable not in available]
    if unknown:
        raise ValueError(
            f"The design variables {unknown} name no feature carrying static weights, "
            f"none of them is a capacity the study searches along. Available are "
            f"{available}."
        )

    return list(requested)


def design_coordinates(
    capacities: pd.DataFrame,
    features_config: dict,
    variables: list[str],
    country: str,
) -> pd.DataFrame:
    """
    Place every run of the study at a point of the design space.

    The capacities the summary reports are weighted the way the objective functions
    weigh them and added up over the regions of the country, so that a coordinate is
    the quantity the runs bounding it were optimized for. Only the country the study is
    about is a design: the capacities of its neighbours are fixed over the runs, see
    `prepare_mga`, and would span nothing.

    Parameters
    ----------
    capacities : pd.DataFrame
        Optimal capacity per component, location and carrier, of every run of the
        study, see `make_global_summary`
    features_config : dict
        Features of the mga config
    variables : list[str]
        Design variables spanning the space, see `design_variables`
    country : str
        Country the study is about

    Returns
    -------
    pd.DataFrame
        Coordinate per design variable, of every run of the study
    """
    home = capacities[
        capacities.index.get_level_values("location").str.startswith(country)
    ]
    carriers = pd.MultiIndex.from_arrays(
        [
            home.index.get_level_values("component"),
            home.index.get_level_values("carrier"),
        ]
    )

    coordinates = {}
    for variable in variables:
        weights = {
            (component, carrier): weight
            for component, attributes in get_feature_weights(features_config, variable)[
                STATIC
            ].items()
            for weighted in attributes.values()
            for carrier, weight in (weighted or {}).items()
        }
        weighted = pd.Series(carriers.map(weights), index=home.index)
        if weighted.isna().all():
            logger.warning(
                f"None of the carriers of {variable} is installed in {country}, which "
                "leaves the design space flat in that direction."
            )
        coordinates[variable] = home.mul(weighted, axis="index").sum()

    return pd.DataFrame(coordinates).T.rename_axis(index="design_variable")


def affine_rank(points: np.ndarray) -> int:
    """
    The number of directions the cloud of designs actually spans.

    A hull has volume only where the cloud fills its space: fewer designs than the
    space has dimensions, or a design variable every run agrees on, leave it lying in a
    plane of the space and qhull without an initial simplex to grow from.

    Parameters
    ----------
    points : np.ndarray
        One row per design, one column per design variable

    Returns
    -------
    int
        Dimension of the affine hull of the cloud
    """
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    if not singular.size or not singular[0]:
        return 0

    return int((singular > RANK_TOLERANCE * singular[0]).sum())


def hull_volume(points: np.ndarray) -> tuple[float, int]:
    """
    The volume of the convex hull of the cloud of designs.

    Parameters
    ----------
    points : np.ndarray
        One row per design, one column per design variable

    Returns
    -------
    tuple[float, int]
        Volume of the hull and the number of designs sitting on it
    """
    try:
        hull = ConvexHull(points)
    except QhullError as error:
        logger.warning(f"Qhull found no hull: {str(error).splitlines()[0]}")
        return float("nan"), 0

    return float(hull.volume), len(hull.vertices)


def hull_measures(designs: pd.DataFrame, scale: pd.Series) -> pd.Series:
    """
    Measure how much room a cloud of designs leaves, per design variable and overall.

    A width is reported in the unit the design variable is measured in as well as on
    the scaled cloud, everything else on the scaled cloud alone: a raw volume is a
    product of megawatts of solar and megawatts of electrolysis and states the size of
    the technologies rather than the room between the designs.

    Reported besides the volume are the length of its edge were it a cube, which is a
    width again and stays comparable between spaces of different dimension, and the
    share of its bounding box it fills, which is how much less room the hull leaves
    than the widths alone suggest.

    Parameters
    ----------
    designs : pd.DataFrame
        One row per design, one column per design variable
    scale : pd.Series
        Value every design variable is divided by, per design variable

    Returns
    -------
    pd.Series
        Value per measure and design variable, the ones the space carries as a whole
        under `total`
    """
    scaled = designs / scale
    widths = designs.max() - designs.min()
    scaled_widths = scaled.max() - scaled.min()

    dimension = designs.shape[1]
    rank = affine_rank(scaled.to_numpy())
    if rank < dimension:
        logger.warning(
            f"The {len(designs)} designs span {rank} of the {dimension} dimensions of "
            "the design space, which leaves their hull without volume."
        )
        volume, vertices = 0.0, 0
    else:
        volume, vertices = hull_volume(scaled.to_numpy())

    box = float(scaled_widths.prod())
    overall = {
        "volume": volume,
        "volume_edge": volume ** (1 / dimension),
        "mean_width": float(scaled_widths.mean()),
        "box_fill": volume / box if box else float("nan"),
        "designs": float(len(designs)),
        "vertices": float(vertices),
        "dimension": float(dimension),
        "rank": float(rank),
    }

    return pd.concat(
        [
            pd.concat({"width": widths, "scaled_width": scaled_widths}),
            pd.Series(
                list(overall.values()),
                index=pd.MultiIndex.from_product([list(overall), [TOTAL]]),
            ),
        ]
    ).rename_axis(MEASURE_LEVELS)
