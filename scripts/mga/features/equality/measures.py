# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
How far apart the regions lie, read off the shares every way the study reports it.

One run is searched along one of `EQUALITY_MEASURES` and every run is reported on
all of them, so a pathway levelled by one measure can be read against the others.
"""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

from scripts.mga.features.equality.shares import (
    EQUALITY,
    EQUALITY_DENOMINATORS,
    POTENTIAL,
)

logger = logging.getLogger(__name__)


EQUALITY_INVESTMENT: str = "equality_investment"


def measures_equality(feature: str) -> bool:
    """
    Whether a feature counts how evenly a quantity is spread rather than how much of it
    there is.

    Parameters
    ----------
    feature : str
        Name of the feature or of the objective function measuring it

    Returns
    -------
    bool
        Whether the feature is about the spread over the regions
    """
    return EQUALITY in feature


def parse_denominator(feature: str) -> str:
    """
    Read what a feature takes its shares per off its name, see `EQUALITY_DENOMINATORS`.

    Parameters
    ----------
    feature : str
        Name of the feature, e.g. "equality_wind_capita"

    Returns
    -------
    str
        Name of the denominator, `POTENTIAL` where the feature names none
    """
    for denominator in EQUALITY_DENOMINATORS:
        if feature.endswith(f"_{denominator}"):
            return denominator

    return POTENTIAL


def base_feature(feature: str) -> str:
    """
    The feature a variant takes its carrier weights from.

    A feature named after a denominator is the same quantity spread over something else,
    so it is defined once and named twice: `equality_wind_capita` carries the weights of
    `equality_wind`. A name that is defined in its own right keeps them, so a feature may
    always override what it would otherwise borrow.

    Parameters
    ----------
    feature : str
        Name of the feature, e.g. "equality_wind_capita"

    Returns
    -------
    str
        Name the weights are defined under
    """
    return feature.removesuffix(f"_{parse_denominator(feature)}")


def equality_deviations(shares: pd.Series) -> pd.Series:
    """
    How far every region lies from the mean of them all.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region

    Returns
    -------
    pd.Series
        Deviation from the mean, per region
    """
    return shares - shares.mean()


def equality_dispersion(shares: pd.Series) -> float:
    """
    How unevenly a quantity is spread over the regions.

    The sum of the squared differences between every pair of regions, taken as the
    number of regions times their squared deviation from the mean,
    `sum_{i<j} (x_i - x_j)^2 = N * sum_i (x_i - mean)^2`. The second form is the one
    `build_equality_objective` hands the solver, one term per region rather than one
    per pair, so both sides of the optimization state the same quantity.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `equality_shares`

    Returns
    -------
    float
        Dispersion of the shares, zero where they are all the same
    """
    if len(shares) < 2:
        return 0.0

    return float(len(shares) * (equality_deviations(shares) ** 2).sum())


def equality_range(shares: pd.Series) -> float:
    """
    How far the most and the least developed region lie apart.

    What `constrain_equality_range` holds down, read back off the solved network. Only
    the two regions at the ends carry it, so it says what the widest gap is rather than
    how the rest are spread, which is what `equality_dispersion` says instead.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `equality_shares`

    Returns
    -------
    float
        Range the shares lie in, zero where they are all the same
    """
    if len(shares) < 2:
        return 0.0

    return float(shares.max() - shares.min())


def equality_gini(shares: pd.Series) -> float:
    """
    How unequally a quantity is spread over the regions, on the Gini scale.

    The mean absolute difference between every pair of regions over twice their mean:
    zero where every region carries the same, approaching one where one region carries
    everything. Dimensionless and bounded, unlike `equality_dispersion`, so the spread
    of one quantity compares with that of another and of another horizon.

    Measured after the fact rather than optimized for. A sum over pairs of absolute
    differences is neither linear nor a square linopy carries in an objective, which is
    what `build_dispersion_objective` spreads a quantity by instead.

    Every region weighs the same, as it does in the other measures. A quantity already
    stated per head, see `build_investment_shares`, is spread over regions accordingly
    rather than over the people living in them.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `equality_shares`

    Returns
    -------
    float
        Gini coefficient of the shares, zero where they are all the same and nan where
        a share comes out negative, which it is not defined over
    """
    values = np.sort(shares.to_numpy(dtype=float))
    if values.size < 2:
        return 0.0

    if (values < 0).any():
        logger.warning(
            f"The shares {list(np.round(values, 6))} hold a negative one, which no "
            "share of a potential is, and which the Gini coefficient is not defined "
            "over."
        )
        return float("nan")

    total = values.sum()
    if not total > 0:
        return 0.0

    rank = np.arange(1, values.size + 1)

    return float(
        2 * (rank * values).sum() / (values.size * total)
        - (values.size + 1) / values.size
    )


def equality_marginal(shares: pd.Series) -> pd.Series:
    """
    What one more unit in a region costs the objective it is spread evenly by.

    The gradient of `equality_dispersion`, `2 * N * (x_i - mean)`, the mean moving with
    the region contributing nothing to it. Negative where a region carries less than
    the others, which is where the objective calls for more.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `equality_shares`

    Returns
    -------
    pd.Series
        Rate the dispersion changes at, per region
    """
    return 2 * len(shares) * equality_deviations(shares)


EQUALITY_MEASURES: dict[str, Callable[[pd.Series], float]] = {
    "": equality_dispersion,
    "range": equality_range,
    "gini": equality_gini,
}
"""How an equality feature is measured, per name the measure is reported under.

Every one of them is read off the same shares, see `equality_shares`, so a run
searched along one is reported on all of them. The unnamed one is what
`build_dispersion_objective` optimizes for and keeps the bare name of the feature."""
