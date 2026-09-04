# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Reading a perfect foresight network as the one pathway it solves.

A multi period network carries an investment period axis on both sides of the
optimization: `n.statistics` returns a frame of country by period and
`n.optimize.expressions` an expression with a `period` dimension. Neither is weighted,
an asset live in two periods carrying its whole annuity in each, while the objective
sums them under `investment_period_weightings`, so the two are a discount factor apart.

Summing that axis under the weightings of the network puts a quantity on the scale of
the whole pathway and leaves the shape a single period network has, which is what the
rest of the mga machinery is written for. A near optimal run is then held to one budget
over the whole pathway rather than to one per horizon, which is the near optimality
perfect foresight is about: a pathway may spend earlier or later than the cost optimum
as long as the pathway as a whole stays within the slack.

Which weighting a quantity is summed under is what it is made of. An amount of money is
summed under `objective`, the discount factor the objective itself carries, so that a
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


def sum_over_periods(
    statistic: pd.DataFrame | pd.Series,
    n: pypsa.Network,
    weighting: str = DISCOUNTED,
) -> pd.Series:
    """
    Sum a statistic of a perfect foresight network over its investment periods.

    Parameters
    ----------
    statistic : pd.DataFrame | pd.Series
        Values as the `n.statistics` accessor returns them, one column per investment
        period on a perfect foresight network and a series on a single period one
    n : pypsa.Network
        Network the statistic was measured on
    weighting : str
        What the quantity is made of, `DISCOUNTED` or `CUMULATIVE`

    Returns
    -------
    pd.Series
        Value of the whole pathway
    """
    if statistic.ndim == 1:
        return statistic

    if statistic.columns.name != PERIOD:
        raise ValueError(
            f"A statistic spread over {statistic.columns.name} rather than over the "
            "investment periods is no pathway to sum up."
        )

    weights = period_weights(n, weighting).reindex(statistic.columns)

    return statistic.mul(weights, axis="columns").sum(axis="columns")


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
