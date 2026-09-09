# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
How far apart the regions lie, read off the shares every way the study reports it.

One run is searched along one of `INEQUALITY_MEASURES` and every run is reported on
all of them. The Gini coefficient over a denominator follows Vågerö et al. (2024),
https://doi.org/10.1088/2753-3751/ad8e6a; Hoffmann et al. (2026),
https://doi.org/10.1016/j.enpol.2026.115227, review the measures.
"""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

from scripts.mga.naming import DIFFERENCE, QUADRATIC

logger = logging.getLogger(__name__)


def inequality_deviations(shares: pd.Series) -> pd.Series:
    """Deviation of every region from the mean of them all."""
    return shares - shares.mean()


def inequality_dispersion(shares: pd.Series) -> float:
    """
    Sum of the squared differences between every pair of regions,
    `sum_{i<j} (x_i - x_j)^2 = N * sum_i (x_i - mean)^2`, the form
    `build_dispersion_objective` hands the solver.
    """
    if len(shares) < 2:
        return 0.0

    return float(len(shares) * (inequality_deviations(shares) ** 2).sum())


def inequality_range(shares: pd.Series) -> float:
    """
    Gap between the most and the least developed region, what
    `constrain_inequality_range` holds down.
    """
    if len(shares) < 2:
        return 0.0

    return float(shares.max() - shares.min())


def inequality_difference(shares: pd.Series) -> float:
    """
    Sum of the absolute differences between every pair of regions, what
    `build_difference_objective` hands the solver and the numerator of
    `inequality_gini`.
    """
    values = shares.to_numpy(dtype=float)
    if values.size < 2:
        return 0.0

    return float(np.abs(values[:, None] - values[None, :]).sum() / 2)


def inequality_gini(shares: pd.Series) -> float:
    """
    Gini coefficient of the shares, every region weighing the same: zero where all
    carry the same, approaching one where one carries everything. Measured only, its
    denominator moving with the decisions. Nan where a share is negative.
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


def inequality_marginal(shares: pd.Series, measure: str = QUADRATIC) -> pd.Series:
    """
    What one more unit in a region costs the objective spreading it: the gradient of
    `inequality_dispersion`, `2 * N * (x_i - mean)`, or the subgradient of
    `inequality_difference`, the regions below `i` less the ones above it. Negative
    where a region carries less than the others.
    """
    if measure == DIFFERENCE:
        values = shares.to_numpy(dtype=float)
        return pd.Series(
            np.sign(values[:, None] - values[None, :]).sum(axis=1), index=shares.index
        )

    return 2 * len(shares) * inequality_deviations(shares)


INEQUALITY_MEASURES: dict[str, Callable[[pd.Series], float]] = {
    QUADRATIC: inequality_dispersion,
    DIFFERENCE: inequality_difference,
    "range": inequality_range,
    "gini": inequality_gini,
}
"""How an inequality feature is measured, per name it is reported under. `QUADRATIC`
and `DIFFERENCE` are what the two objectives optimize for, see `parse_measure`."""
