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

Summing that axis under the same weightings puts a quantity on the scale of the
objective and leaves the shape a single period network has, which is what the rest of
the mga machinery is written for. A near optimal run is then held to one budget over
the whole pathway rather than to one per horizon, which is the near optimality perfect
foresight is about: a pathway may spend earlier or later than the cost optimum as long
as the pathway as a whole stays within the slack.

A network of a single period is returned untouched, so the same call serves either
foresight.
"""

import pandas as pd
import pypsa
import xarray as xr
from linopy import LinearExpression

PERIOD: str = "period"


def objective_weights(n: pypsa.Network) -> pd.Series:
    """The weight every investment period carries in the objective of the network."""
    return n.investment_period_weightings["objective"]


def sum_over_periods(
    statistic: pd.DataFrame | pd.Series, n: pypsa.Network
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

    Returns
    -------
    pd.Series
        Value of the whole pathway, on the scale of the objective
    """
    if statistic.ndim == 1:
        return statistic

    if statistic.columns.name != PERIOD:
        raise ValueError(
            f"A statistic spread over {statistic.columns.name} rather than over the "
            "investment periods is no pathway to sum up."
        )

    weights = objective_weights(n).reindex(statistic.columns)

    return statistic.mul(weights, axis="columns").sum(axis="columns")


def sum_expression_over_periods(
    expr: LinearExpression, n: pypsa.Network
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

    Returns
    -------
    LinearExpression
        Expression of the whole pathway, on the scale of the objective
    """
    if PERIOD not in expr.dims:
        return expr

    weights = xr.DataArray(
        objective_weights(n).reindex(expr.indexes[PERIOD]), dims=[PERIOD]
    )

    return (expr * weights).sum(PERIOD)
