# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The names a run of the mga study is known by.

One run is one objective at one slack over one pathway, named twice: by the `{mga}`
wildcard the workflow carries it under and by the objective function it is searched
along. Both are built and read back here, so the workflow and everything reading the
results split them the same way. The tags at the end of a name are read by three
parsers, a family parsing what is its own: `RANGE`, `MEASURE` and `HORIZON` here,
`NETTING` in `features/imports.py` and the denominator by `parse_denominator` in
`features/inequality/naming.py`. A horizon is the last tag of a name.
"""

import re

# A range an objective holds its regions within, written in the decimal the slack
# is written in so that one value spells one run, see `parse_range`
RANGE = re.compile(r"_R(?P<range>[0-9]+(?:\.[0-9]+)?)$")

# The measure an inequality objective spreads a quantity by, named the way the measured
# side reports it, see `parse_measure`
QUADRATIC: str = "quadratic"
DIFFERENCE: str = "difference"
MEASURE = re.compile(rf"_(?P<measure>{QUADRATIC}|{DIFFERENCE})$")

# The horizon a capacity objective counts its expansion up to, a year of the pathway,
# see `parse_horizon`
HORIZON = re.compile(r"_(?P<horizon>[0-9]{4})$")


def mga_wildcards(scenario: dict) -> dict[tuple[str, str], str]:
    """
    The `{mga}` wildcard of the cost optimal run and of every near optimal one, keyed
    by objective and slack: the two scenario wildcards of the study crossed the way
    `expand` crosses the others. Without objectives the cost optimal pathway alone.
    """
    return {("", ""): ""} | {
        (alternative_objectives, slack): f"_{alternative_objectives}_{slack}"
        for alternative_objectives in scenario.get("alternative_objectives") or []
        for slack in scenario.get("slack") or []
    }


def parse_mga_wildcard(mga: str) -> tuple[str, str]:
    """
    Read the objective and slack of a run back off its wildcard, see `mga_wildcards`,
    e.g. "_min-imports_PE_net_carrier_0.05"; both empty for the cost optimal one.
    """
    if not mga:
        return "", ""

    alternative_objective, sep, slack = mga.removeprefix("_").rpartition("_")
    if not sep:
        raise ValueError(
            f"The wildcard {mga} names neither the cost optimal run, whose wildcard is "
            "empty, nor an objective and the slack it is searched at."
        )

    return alternative_objective, slack


def parse_optimization_sense(alternative_objective: str) -> int:
    """+1 for a "min-" objective, -1 for a "max-" one."""
    sense = alternative_objective.split(sep="-")[0]
    if sense.startswith("min"):
        return +1
    if sense.startswith("max"):
        return -1
    raise ValueError(f"Could not parse optimization sense {sense}")


def parse_feature(alternative_objective: str) -> str:
    """
    The feature an objective optimizes for.
    """
    feature = alternative_objective.split(sep="-", maxsplit=1)[-1]

    return MEASURE.sub("", RANGE.sub("", HORIZON.sub("", feature)))


def parse_range(alternative_objective: str) -> float | None:
    """
    The range an objective holds its regions within, `min-inequality_wind_R0.01`
    holding them within a hundredth of a share and minimizing what that costs, see
    `constrain_inequality_range`; None where the objective names none. Written as a
    decimal, like a slack, so that a value has one spelling and one run.
    """
    found = RANGE.search(alternative_objective)

    return None if found is None else float(found["range"])


def parse_measure(alternative_objective: str) -> str:
    """
    The measure an inequality objective spreads its quantity by, `quadratic` for the
    sum of the squared differences between the regions, see
    `build_dispersion_objective`, `difference` for the sum of the absolute ones, see
    `build_difference_objective`; empty where the objective names none, which no
    objective is built for. The measured side reports every run under every measure.
    """
    found = MEASURE.search(RANGE.sub("", alternative_objective))

    return "" if found is None else found["measure"]


def parse_horizon(alternative_objective: str) -> int | None:
    """
    The horizon a capacity objective counts its expansion up to, `max-capac_wind_2035`
    summing what every period up to 2035 builds rather than every vintage of the
    pathway, see `build_weighted_objective`; None where the objective names none.
    """
    found = HORIZON.search(alternative_objective)

    return None if found is None else int(found["horizon"])
