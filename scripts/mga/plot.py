# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Drawing helpers shared by the plots of the near optimal pathways.

The study spans one pathway per objective and slack, and every plot of it lays the same
two comparisons out: one panel per slack holding a line per objective, and one panel per
objective holding a line per slack. Only what sits on the y axis differs, a technology
in `plot_pathways` and a feature in `plot_features`.
"""

from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.make_global_summary import LEVELS
from scripts.mga.naming import parse_feature, parse_optimization_sense

SCENARIO_LEVELS: list[str] = LEVELS[:-1]
DEFAULT_LEGEND: dict = {"loc": "outside right center"}
GRID_MAX_ROWS: int = 5
GRID_PANEL_SIZE: tuple[float, float] = (6, 2.2)
COST_OPTIMAL: str = "cost optimal"


def clean_columns(columns: pd.MultiIndex) -> pd.MultiIndex:
    """Empty header cells of the cost optimal solution are read as 'Unnamed: ...'."""
    return pd.MultiIndex.from_tuples(
        [
            tuple("" if "Unnamed" in level else level for level in col)
            for col in columns
        ],
        names=columns.names,
    )


def by_scenario(totals: pd.DataFrame, horizons: list[str]) -> dict[tuple, pd.DataFrame]:
    """Split the columns into one row x horizon frame per scenario."""
    return {
        key: sub.droplevel(SCENARIO_LEVELS).reindex(horizons).T
        for key, sub in totals.T.groupby(level=SCENARIO_LEVELS, sort=False)
    }


def objective_styles(objectives: list[str]) -> dict[str, dict]:
    """
    One colour per feature and one line style per optimization sense.

    Most features are searched in both directions, so a colour per objective would run
    through the palette twice as fast as it has to and pull the two ends of the same
    feature apart.

    Parameters
    ----------
    objectives : list[str]
        Names of the alternate objective functions

    Returns
    -------
    dict[str, dict]
        Line properties per objective
    """
    features = list(dict.fromkeys(parse_feature(o) for o in objectives))
    palette = dict(zip(features, plt.get_cmap("tab20")(np.arange(len(features)) % 20)))

    return {
        objective: {
            "color": palette[parse_feature(objective)],
            "linestyle": "-" if parse_optimization_sense(objective) > 0 else "--",
        }
        for objective in objectives
    }


def slack_label(slack: str) -> str:
    """Name a slack the way the study states it, without trailing zeros."""
    return f"s={float(slack) * 100:g}%"


def slack_style(slack: str, slack_range: float) -> dict:
    """Darker and further to the front the closer a slack lies to the cost optimum."""
    share = float(slack) / slack_range

    return {
        "color": plt.cm.Oranges(0.85 - 0.5 * share),
        "zorder": 2 + 0.009 * (1 - share),
    }


def panel_grid(n_panels: int, figsize: tuple | None = None):
    """Wrap the panels into columns so they stay legible for many objectives."""
    ncols = ceil(n_panels / GRID_MAX_ROWS)
    nrows = ceil(n_panels / ncols)
    width, height = GRID_PANEL_SIZE
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize or (max(10, width * ncols), max(5, height * nrows)),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    axes = np.atleast_1d(axes).flatten()
    for ax in axes[n_panels:]:
        ax.set_visible(False)
    return fig, axes[:n_panels]


def bottom_axes(axes) -> list:
    """A column may end early, leaving its last panel without the shared x labels."""
    columns = {}
    for ax in axes:
        spec = ax.get_subplotspec()
        columns.setdefault(spec.colspan.start, []).append((spec.rowspan.start, ax))
    return [max(column, key=lambda panel: panel[0])[1] for column in columns.values()]


def reset(figure: tuple):
    """Figures are reused across the rows to avoid thousands of allocations."""
    fig, axes = figure
    for ax in axes:
        ax.clear()
    for legend in list(fig.legends):
        legend.remove()
    return fig, axes


def finalize(fig, axes, title, ylabel, save_dir: Path, filename, legend=DEFAULT_LEGEND):
    fig.suptitle(title)
    fig.supylabel(ylabel)

    handles, labels = [], []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, **legend)

    for ax in bottom_axes(axes):
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Time")

    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / filename)


def plot_comparison(
    obj_figure,
    slack_figure,
    x,
    y_default,
    y_mga,
    objectives,
    slacks,
    slack_range,
    title,
    ylabel,
    save_dir: Path,
    filename,
):
    """One figure comparing objectives per slack, one comparing slacks per objective."""
    fig_obj, axes_obj = reset(obj_figure)
    fig_slack, axes_slack = reset(slack_figure)
    styles = objective_styles(objectives)

    for ax, slack in zip(axes_obj, slacks):
        ax.set_ylabel(slack_label(slack))
    for ax, objective in zip(axes_slack, objectives):
        ax.set_ylabel(objective, fontsize="small")

    for (objective, slack), y in y_mga.items():
        axes_obj[slacks.index(slack)].plot(
            x, y, marker="x", label=objective, **styles[objective]
        )

        style = slack_style(slack, slack_range)
        ax = axes_slack[objectives.index(objective)]
        ax.fill_between(x, 0, y, alpha=0.4, **style)
        ax.plot(x, y, marker="x", label=slack_label(slack), **style)

    if y_default is not None:
        for ax in (*axes_obj, *axes_slack):
            ax.plot(
                x,
                y_default,
                marker="x",
                color="black",
                label=COST_OPTIMAL,
                zorder=2.01,
            )

    finalize(fig_obj, axes_obj, title, ylabel, save_dir / "comp_obj", filename)
    finalize(fig_slack, axes_slack, title, ylabel, save_dir / "comp_slack", filename)
