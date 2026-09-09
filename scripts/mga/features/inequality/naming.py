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
    """Whether a feature or objective counts how evenly a quantity is spread."""
    return INEQUALITY in feature


def parse_denominator(feature: str) -> str:
    """
    What a feature takes its shares per, read off the end of its name, see
    `INEQUALITY_DENOMINATORS`; `POTENTIAL` where it names none.
    """
    for denominator in INEQUALITY_DENOMINATORS:
        if feature.endswith(f"_{denominator}"):
            return denominator

    return POTENTIAL


def base_feature(feature: str) -> str:
    """
    The feature a variant takes its carrier weights from: `inequality_wind_capita`
    carries the weights of `inequality_wind`, unless it is defined in its own right.
    """
    return feature.removesuffix(f"_{parse_denominator(feature)}")


def inequality_denominators(feature: str) -> list[str]:
    """
    Every denominator a feature is spread over. The investment of a horizon hosts no
    potential and no yield, see `build_investment_shares`, and takes the others.
    """
    if feature == INEQUALITY_INVESTMENT:
        return [per for per in INEQUALITY_DENOMINATORS if per not in HOSTED]

    return list(INEQUALITY_DENOMINATORS)
