# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What the system costs, as an expression of the model and as a measurement of it.

The same two sides the near optimal rows are built from, see `scripts.mga.nearoptimal`.
"""

import pandas as pd
import pypsa
from linopy.expressions import LinearExpression

from scripts.mga.periods import sum_expression_over_periods
from scripts.regional.components import country_grouper

UNITS: dict[str, str] = {"capex": "EUR/a", "opex": "EUR/a", "cost": "EUR/a"}
"""The unit every feature of the family is measured in, see `cost_features`."""

OBJECTIVES: tuple[str, ...] = ("capex", "opex")
"""The objectives built from the cost expression of the network rather than from
carrier weights, see `build_cost_expression` and `set_mga_objective`."""


def build_cost_expression(
    n: pypsa.Network,
    cost_type: str,
) -> LinearExpression:
    """
    The capital or operational expenditures of the network as a linear expression,
    grouped by component and country the way `n.statistics.capex`/`opex` are, see
    `country_grouper`. What is already built rides along as the constant term. A
    perfect foresight network is summed over its periods the way the objective sums
    them, see `sum_expression_over_periods`.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    cost_type : str
        Either "capex" or "opex"
    """
    expr = getattr(n.optimize.expressions, cost_type)(groupby=country_grouper)

    return sum_expression_over_periods(expr, n)


def cost_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    What the network spends, per country, the counterpart of the cost rows
    `set_mga_constraints` keeps near the optimum. Unlike the `capex` objective these
    cover the non-extendable capacities as well.
    """
    capex = n.statistics.capex(
        groupby=country_grouper, aggregate_across_components=True
    )
    opex = n.statistics.opex(groupby=country_grouper, aggregate_across_components=True)

    return {"capex": capex, "opex": opex, "cost": capex.add(opex, fill_value=0.0)}
