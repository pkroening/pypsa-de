# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The figures of the report, one function each, returning the figure and the frame drawn.
"""

from collections.abc import Callable

import pandas as pd

from scripts.mga.plot import slack_style
from scripts.report.data import Results, envelope, optimum
from scripts.report.style import TEXT_WIDTH, in_report_unit, slack_tex, subplots

FIGURES: dict[str, Callable] = {}

CAPACITIES: dict[str, str] = {
    "capac_pv": "Solar PV",
    "capac_wind": "Wind",
    "capac_H2_El": "Electrolysis",
    "capac_turbine": "Turbines",
    "capac_battery": "Batteries",
}
COST_OPTIMAL: str = "cost optimal"


def figure(func: Callable) -> Callable:
    FIGURES[func.__name__] = func
    return func


@figure
def capacity_bands(results: Results):
    """
    The German capacities over the pathway: the envelope every slack spans around the
    cost optimum, one panel per capacity.
    """
    frame = results.features("DE")
    study = results.study
    units = results.units
    fig, axes = subplots(height=0.85 * TEXT_WIDTH, nrows=3, ncols=2, sharex=True)
    drawn = []

    for ax, (feature, title) in zip(axes.flat, CAPACITIES.items()):
        factor, unit = in_report_unit(units.get(feature))
        for slack in study.slacks:
            band = envelope(frame, feature, slack) / factor
            ax.fill_between(
                band.index,
                band["min"],
                band["max"],
                alpha=0.4,
                label=slack_tex(slack),
                **slack_style(slack, study.slack_range),
            )
            drawn.append(band.assign(feature=feature, slack=slack))
        reference = optimum(frame)[feature] / factor
        ax.plot(
            reference.index, reference, color="black", marker="x", label=COST_OPTIMAL
        )
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xticks(study.x)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles, labels, loc="center")

    return fig, pd.concat(drawn).set_index(["feature", "slack"], append=True)
