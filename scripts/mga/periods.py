# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Reading a perfect foresight network as the one pathway it solves.

A multi period network carries an investment period axis on both sides of the
optimization: `n.statistics` returns a frame of country by period and
`n.optimize.expressions` an expression with a `period` dimension. The two are not on the
same scale. A statistic is discounted already, every period carrying the weight
`investment_period_weightings` gives it, while an expression carries the plain annuity
of the period and is discounted only where the objective sums it. Summing a statistic
under those weights a second time inflates it by a discount factor, which is how a bound
read off one side comes to be met by the other at several times the cost.

Summing that axis therefore weights an expression and leaves a statistic alone, and what
comes out of either is the quantity of the whole pathway in the shape a single period
network has, which is what the rest of the mga machinery is written for. A near optimal
run is then held to one budget over the whole pathway rather than to one per horizon,
which is the near optimality perfect foresight is about: a pathway may spend earlier or
later than the cost optimum as long as the pathway as a whole stays within the slack.

Which weighting an expression is summed under is what it is made of. An amount of money
is summed under `objective`, the discount factor the objective itself carries, so that a
row built from it is on the scale of the objective. A physical quantity is summed under
`years`, the years a period stands for, which accumulates it over the pathway the way it
is actually emitted or consumed; discounting it would price the far end of the pathway
below the near one for a reason no physics gives.

A network of a single period is returned untouched, so the same call serves either
foresight.
"""

import pandas as pd
import pypsa
import xarray as xr
from linopy import LinearExpression

PERIOD: str = "period"


DISCOUNTED: str = "objective"
"""Weighting of an amount of money, the discount factor of the period."""


CUMULATIVE: str = "years"
"""Weighting of a physical quantity, the years the period stands for."""


def period_weights(n: pypsa.Network, weighting: str) -> pd.Series:
    """The weight every investment period carries, `DISCOUNTED` or `CUMULATIVE`."""
    return n.investment_period_weightings[weighting]


def check_periods(statistic: pd.DataFrame) -> None:
    """Refuse a frame spread over anything but the investment periods."""
    if statistic.columns.name != PERIOD:
        raise ValueError(
            f"A statistic spread over {statistic.columns.name} rather than over the "
            "investment periods is no pathway to read."
        )


def sum_over_periods(
    statistic: pd.DataFrame | pd.Series, n: pypsa.Network
) -> pd.Series:
    """
    Sum a statistic of a perfect foresight network over its investment periods.

    Taken as it stands: the accessor discounts a period already, so weighting it here
    would carry the discount factor twice.

    Parameters
    ----------
    statistic : pd.DataFrame | pd.Series
        Values as the `n.statistics` accessor returns them, one column per investment
        period on a perfect foresight network and a series on a single period one
    n : pypsa.Network
        Network the statistic was measured on

    Returns
    -------
    pd.Series
        Value of the whole pathway, discounted
    """
    if statistic.ndim == 1:
        return statistic

    check_periods(statistic)

    return statistic.sum(axis="columns")


def unweigh_periods(
    statistic: pd.DataFrame | pd.Series, n: pypsa.Network
) -> pd.DataFrame | pd.Series:
    """
    Take the discount factor back off every period of a statistic.

    What puts a measured value on the scale of the expressions the model is built from,
    which carry the plain annuity of their period, so that the one may be subtracted
    from the other.

    Parameters
    ----------
    statistic : pd.DataFrame | pd.Series
        Values as the `n.statistics` accessor returns them
    n : pypsa.Network
        Network the statistic was measured on

    Returns
    -------
    pd.DataFrame | pd.Series
        Value of every period as the model carries it, undiscounted
    """
    if statistic.ndim == 1:
        return statistic

    check_periods(statistic)

    weights = period_weights(n, DISCOUNTED).reindex(statistic.columns)

    return statistic.div(weights, axis="columns")


def sum_expression_over_periods(
    expr: LinearExpression, n: pypsa.Network, weighting: str = DISCOUNTED
) -> LinearExpression:
    """
    Sum an expression of a perfect foresight network over its investment periods.

    The counterpart of `sum_over_periods` on the model side, so that a bound read off
    the one applies to the other. The constant term is weighted along with the
    coefficients, the capital cost of what is already built being one.

    Parameters
    ----------
    expr : LinearExpression
        Expression as the `n.optimize.expressions` accessor returns it, carrying a
        `period` dimension on a perfect foresight network
    n : pypsa.Network
        Network the expression was built on
    weighting : str
        What the quantity is made of, `DISCOUNTED` or `CUMULATIVE`

    Returns
    -------
    LinearExpression
        Expression of the whole pathway
    """
    if PERIOD not in expr.dims:
        return expr

    weights = xr.DataArray(
        period_weights(n, weighting).reindex(expr.indexes[PERIOD]), dims=[PERIOD]
    )

    return (expr * weights).sum(PERIOD)


def weigh_snapshots(n: pypsa.Network, weighting: str = CUMULATIVE) -> pd.Series:
    """
    The weight of every snapshot, the years its investment period stands for included.

    What an hourly flow is summed under: `n.snapshot_weightings` carries a snapshot up
    to the representative year the period is solved over, and the period stands for as
    many years as the pathway gives it. A term built off the variables of the model
    carries neither on its own, unlike one built through `n.optimize.expressions`.

    Parameters
    ----------
    n : pypsa.Network
        Network the snapshots belong to
    weighting : str
        What the quantity is made of, `DISCOUNTED` or `CUMULATIVE`

    Returns
    -------
    pd.Series
        Weight per snapshot, `n.snapshot_weightings.objective` on a single period
        network
    """
    weights = n.snapshot_weightings.objective
    if not n.has_investment_periods:
        return weights

    periods = weights.index.get_level_values(PERIOD)

    return weights * period_weights(n, weighting).reindex(periods).to_numpy()
