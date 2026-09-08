# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The names an inequality feature is known by.

One quantity is spread several ways and measured several ways, and the name of a
feature says which: `inequality_wind_capita` is the weights of `inequality_wind` taken
per head. Read here so that the objective and the measurement split a name alike.
"""

from scripts.mga.features.inequality.shares import (
    HOSTED,
    INEQUALITY_DENOMINATORS,
    POTENTIAL,
)

INEQUALITY: str = "inequality"

# The one inequality feature carrying no weights of its own, spread by
# `build_investment_shares` rather than by the mga config
INEQUALITY_INVESTMENT: str = "inequality_investment"


def measures_inequality(feature: str) -> bool:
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
    return INEQUALITY in feature


def parse_denominator(feature: str) -> str:
    """
    Read what a feature takes its shares per off its name, see
    `INEQUALITY_DENOMINATORS`.

    Parameters
    ----------
    feature : str
        Name of the feature, e.g. "inequality_wind_capita"

    Returns
    -------
    str
        Name of the denominator, `POTENTIAL` where the feature names none
    """
    for denominator in INEQUALITY_DENOMINATORS:
        if feature.endswith(f"_{denominator}"):
            return denominator

    return POTENTIAL


def base_feature(feature: str) -> str:
    """
    The feature a variant takes its carrier weights from.

    A feature named after a denominator is the same quantity spread over something else,
    so it is defined once and named twice: `inequality_wind_capita` carries the weights
    of `inequality_wind`. A name that is defined in its own right keeps them, so a
    feature may always override what it would otherwise borrow.

    Parameters
    ----------
    feature : str
        Name of the feature, e.g. "inequality_wind_capita"

    Returns
    -------
    str
        Name the weights are defined under
    """
    return feature.removesuffix(f"_{parse_denominator(feature)}")


def inequality_denominators(feature: str) -> list[str]:
    """
    What the shares of a feature are taken per, every way it is spread.

    A quantity the mga config weights is spread over every denominator and named after
    each, see `INEQUALITY_DENOMINATORS`. The investment of a horizon hosts no potential
    to be measured against, nor the resource one yields, see `build_investment_shares`,
    and is spread over the others.

    Parameters
    ----------
    feature : str
        Name of the feature, e.g. "inequality_wind"

    Returns
    -------
    list[str]
        Denominators the feature is spread over
    """
    if feature == INEQUALITY_INVESTMENT:
        return [per for per in INEQUALITY_DENOMINATORS if per not in HOSTED]

    return list(INEQUALITY_DENOMINATORS)
