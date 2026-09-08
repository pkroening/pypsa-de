# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
How far apart the regions lie, read off the shares every way the study reports it.

One run is searched along one of `INEQUALITY_MEASURES` and every run is reported on
all of them, so a pathway levelled by one measure can be read against the others.
"""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

from scripts.mga.naming import DIFFERENCE, QUADRATIC

logger = logging.getLogger(__name__)


def inequality_deviations(shares: pd.Series) -> pd.Series:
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


def inequality_dispersion(shares: pd.Series) -> float:
    """
    How unevenly a quantity is spread over the regions.

    The sum of the squared differences between every pair of regions, taken as the
    number of regions times their squared deviation from the mean,
    `sum_{i<j} (x_i - x_j)^2 = N * sum_i (x_i - mean)^2`. The second form is the one
    `build_inequality_objective` hands the solver, one term per region rather than one
    per pair, so both sides of the optimization state the same quantity.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `inequality_shares`

    Returns
    -------
    float
        Dispersion of the shares, zero where they are all the same
    """
    if len(shares) < 2:
        return 0.0

    return float(len(shares) * (inequality_deviations(shares) ** 2).sum())


def inequality_range(shares: pd.Series) -> float:
    """
    How far the most and the least developed region lie apart.

    What `constrain_inequality_range` holds down, read back off the solved network. Only
    the two regions at the ends carry it, so it says what the widest gap is rather than
    how the rest are spread, which is what `inequality_dispersion` says instead.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `inequality_shares`

    Returns
    -------
    float
        Range the shares lie in, zero where they are all the same
    """
    if len(shares) < 2:
        return 0.0

    return float(shares.max() - shares.min())


def inequality_difference(shares: pd.Series) -> float:
    """
    How unevenly a quantity is spread over the regions, in absolute terms.

    The sum of the absolute differences between every pair of regions, the numerator
    of `inequality_gini`: `N * sum(shares) * gini`. What `build_difference_objective`
    hands the solver, so both sides of the optimization state the same quantity. Unlike
    the squares it is no multiple of the deviations from the mean, so it is summed over
    the pairs on either side.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `inequality_shares`

    Returns
    -------
    float
        Absolute difference of the shares, zero where they are all the same
    """
    values = shares.to_numpy(dtype=float)
    if values.size < 2:
        return 0.0

    return float(np.abs(values[:, None] - values[None, :]).sum() / 2)


def inequality_gini(shares: pd.Series) -> float:
    """
    How unequally a quantity is spread over the regions, on the Gini scale.

    The mean absolute difference between every pair of regions over twice their mean:
    zero where every region carries the same, approaching one where one region carries
    everything. Dimensionless and bounded, unlike `inequality_dispersion`, so the spread
    of one quantity compares with that of another and of another horizon.

    Measured after the fact rather than optimized for: its numerator is what
    `build_difference_objective` minimizes, see `inequality_difference`, but the total
    it is divided by moves with the decisions, so the coefficient itself is no
    expression linopy carries in an objective.

    Every region weighs the same, as it does in the other measures. A quantity already
    taken per what its name says, see `build_investment_shares`, is spread over
    regions accordingly
    rather than over the people living in them.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `inequality_shares`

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


def inequality_marginal(shares: pd.Series) -> pd.Series:
    """
    What one more unit in a region costs the objective it is spread evenly by.

    The gradient of `inequality_dispersion`, `2 * N * (x_i - mean)`, the mean moving
    with the region contributing nothing to it. Negative where a region carries less
    than the others, which is where the objective calls for more.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `inequality_shares`

    Returns
    -------
    pd.Series
        Rate the dispersion changes at, per region
    """
    return 2 * len(shares) * inequality_deviations(shares)


INEQUALITY_MEASURES: dict[str, Callable[[pd.Series], float]] = {
    QUADRATIC: inequality_dispersion,
    DIFFERENCE: inequality_difference,
    "range": inequality_range,
    "gini": inequality_gini,
}
"""How an inequality feature is measured, per name the measure is reported under.

Every one of them is read off the same shares, see `inequality_shares`, so a run
searched along one is reported on all of them. `QUADRATIC` is what
`build_dispersion_objective` optimizes for and `DIFFERENCE` what
`build_difference_objective` does; an objective names either the way it is reported,
see `parse_measure`."""
