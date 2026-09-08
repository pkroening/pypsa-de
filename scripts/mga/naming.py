# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The names a run of the mga study is known by.

One run is one objective at one slack over one pathway, and it is named twice: by
the `{mga}` wildcard the workflow carries it under and by the objective function it
is searched along. Both are built and read back here, so that the workflow and
everything reading the results split them the same way.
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


def mga_wildcards(scenario: dict) -> dict[tuple[str, str], str]:
    """
    The `{mga}` wildcard of the cost optimal run and of every near optimal one.

    The study spans one run per objective, slack and planning horizon, so the two
    scenario wildcards of the mga study are crossed here the way `expand` crosses the
    others. Objectives are added by the scenario config, see `config/config.mga.yaml`,
    so a run without one yields the cost optimal pathway alone.

    Parameters
    ----------
    scenario : dict
        Configuration of the scenario wildcards

    Returns
    -------
    dict[tuple[str, str], str]
        Wildcard of every run, keyed by the objective and slack it stands for
    """
    return {("", ""): ""} | {
        (alternative_objectives, slack): f"_{alternative_objectives}_{slack}"
        for alternative_objectives in scenario.get("alternative_objectives") or []
        for slack in scenario.get("slack") or []
    }


def parse_mga_wildcard(mga: str) -> tuple[str, str]:
    """
    Read the objective and slack of a run back off its wildcard, see `mga_wildcards`.

    Parameters
    ----------
    mga : str
        Wildcard of the run, e.g. "_min-imports_PE_net_carrier_0.05", empty for the cost optimal one

    Returns
    -------
    tuple[str, str]
        Objective and slack of the run, both empty for the cost optimal one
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
    """
    Parse the optimization sense of an alternate objective function.

    Parameters
    ----------
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-capex"

    Returns
    -------
    int
        +1 for minimization, -1 for maximization
    """
    sense = alternative_objective.split(sep="-")[0]
    if sense.startswith("min"):
        return +1
    if sense.startswith("max"):
        return -1
    raise ValueError(f"Could not parse optimization sense {sense}")


def parse_feature(alternative_objective: str) -> str:
    """
    Parse the feature an alternate objective function optimizes for.

    Parameters
    ----------
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-imports_PE_net_carrier"

    Returns
    -------
    str
        Name of the feature, e.g. "imports_PE_net_carrier"
    """
    feature = alternative_objective.split(sep="-", maxsplit=1)[-1]

    return MEASURE.sub("", RANGE.sub("", feature))


def parse_range(alternative_objective: str) -> float | None:
    """
    Parse the range an alternate objective function holds its regions within.

    A feature may be optimized for at several levels of evenness, so the level is named
    in the objective rather than in a feature of its own: `min-inequality_wind_R0.01`
    holds the regions within a hundredth of a share and minimizes what that costs, see
    `constrain_inequality_range`. The feature keeps its name, see `parse_feature`, so
    that every level is measured as the same quantity and reads back as one.

    Written as a decimal, the way a slack is, so that a value has one spelling and one
    run: `R0.001` rather than `R1e-3`, which would also spell `R1E-3` and `R1.0e-3`, and
    would need the minus of an exponent in a name the sense is already separated by.

    Parameters
    ----------
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-inequality_wind_R0.01"

    Returns
    -------
    float | None
        Range named by the objective, none where it names none
    """
    found = RANGE.search(alternative_objective)

    return None if found is None else float(found["range"])


def parse_measure(alternative_objective: str) -> str:
    """
    Parse the measure an alternate objective function spreads its quantity by.

    An inequality objective names how far apart its regions are taken to lie:
    `min-inequality_wind_quadratic` spreads the quantity by the sum of the squared
    differences between them, see `build_dispersion_objective`,
    `min-inequality_wind_difference` by the sum of the absolute ones, see
    `build_difference_objective`. The feature keeps its name, see `parse_feature`, and
    the measured side reports every run under the measure as well, so a run reads back
    under the name it was searched along. One spelling names one run, so an objective
    naming no measure is built for none rather than for a default.

    Parameters
    ----------
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-inequality_wind_difference"

    Returns
    -------
    str
        Name of the measure, empty where the objective names none: one of another
        family, or an inequality held within a range, see `parse_range`
    """
    found = MEASURE.search(RANGE.sub("", alternative_objective))

    return "" if found is None else found["measure"]
