# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Reading a perfect foresight network as the one pathway it solves.

A multi period network carries an investment period axis on both sides of the
optimization, and the two are not on one scale: a statistic of `n.statistics` is
discounted per period already, an expression of `n.optimize.expressions` carries the
plain annuity of its period and is discounted only where the objective sums it.
Summing the axis therefore weights an expression and leaves a statistic alone, and
either comes out in the shape a single period network has. A near optimal run is then
held to one budget over the whole pathway, free to spend earlier or later than the
cost optimum.

An amount of money is summed under `objective`, the discount factor; a physical
quantity under `years`, the years a period stands for, so that it accumulates the way
it is emitted or consumed. Price and Keppo (2017),
https://doi.org/10.1016/j.apenergy.2017.03.065, discount the cumulative quantities of
a pathway at the rate of the money instead; the choice here keeps the social discount
rate to the money, Victoria et al. (2020), https://doi.org/10.1038/s41467-020-20015-4,
and bounds the present value of the cost the way Sinha et al. (2024) do,
https://doi.org/10.1038/s41467-024-52433-z.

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


def horizons_of(n: pypsa.Network) -> list[int | None]:
    """The investment periods of a network, one unnamed horizon where it spans one."""
    return list(n.investment_periods) if n.has_investment_periods else [None]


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


def sum_over_periods(statistic: pd.DataFrame | pd.Series) -> pd.Series:
    """
    Sum a statistic over the investment periods as it stands: the accessor discounts a
    period already. A series, the statistic of a single period network, is returned
    as is.
    """
    if statistic.ndim == 1:
        return statistic

    check_periods(statistic)

    return statistic.sum(axis="columns")


def unweigh_periods(
    statistic: pd.DataFrame | pd.Series, n: pypsa.Network
) -> pd.DataFrame | pd.Series:
    """
    Take the discount factor back off every period of a statistic, which puts it on
    the scale of the expressions, so that the one may be subtracted from the other.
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
    Sum an expression over the investment periods under `DISCOUNTED` or `CUMULATIVE`
    weights, the counterpart of `sum_over_periods` on the model side; the constant
    term is weighted along. An expression without a `period` dimension is returned
    as is.
    """
    if PERIOD not in expr.dims:
        return expr

    weights = xr.DataArray(
        period_weights(n, weighting).reindex(expr.indexes[PERIOD]), dims=[PERIOD]
    )

    return (expr * weights).sum(PERIOD)


def weigh_snapshots(n: pypsa.Network, weighting: str = CUMULATIVE) -> pd.Series:
    """
    The weight of every snapshot with the weight of its investment period, what a
    term built off the variables of the model, unlike one of
    `n.optimize.expressions`, is summed under. `n.snapshot_weightings.objective` on a
    single period network.
    """
    weights = n.snapshot_weightings.objective
    if not n.has_investment_periods:
        return weights

    periods = weights.index.get_level_values(PERIOD)

    return weights * period_weights(n, weighting).reindex(periods).to_numpy()
