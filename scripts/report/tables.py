# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The tables of the report, one function each, returning a styler set up for `to_latex`.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler

from scripts.report.data import OPTIMUM, Results
from scripts.report.figures import CAPACITIES, COST_OPTIMAL
from scripts.report.style import in_report_unit, slack_percent

TABLES: dict[str, Callable] = {}


def table(func: Callable) -> Callable:
    TABLES[func.__name__] = func
    return func


@table
def capacity_extremes(results: Results) -> Styler:
    """
    The German capacities of the final horizon: the least and the most the runs
    searching along each found, per slack, under the cost optimum.
    """
    frame = results.features("DE")
    study = results.study
    units = results.units
    final = frame.xs(max(study.x), level="horizon")
    columns = {}

    for feature, label in CAPACITIES.items():
        factor, unit = in_report_unit(units.get(feature))
        column = {(COST_OPTIMAL, ""): final.loc[OPTIMUM, feature] / factor}
        for slack in study.slacks:
            for sense in ("min", "max"):
                key = (f"{sense}-{feature}", slack)
                value = final.loc[key, feature] if key in final.index else np.nan
                column[(slack_percent(slack), sense)] = value / factor
        columns[(label, unit)] = column

    table = pd.DataFrame(columns)
    table.index.names = [r"$\upvarepsilon_\text{DE}$", ""]

    return table.style.format(precision=0, na_rep="--")
