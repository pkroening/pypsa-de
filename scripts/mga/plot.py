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
from typing import NamedTuple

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


class Study(NamedTuple):
    """
    The axes one summary of the near optimal pathways spans, see `LEVELS`.

    Every plot of the study lays the same comparisons out over them, so they are read
    off the columns once and passed around rather than derived per plot.
    """

    runs: pd.Index
    horizons: list[str]
    objectives: list[str]
    slacks: list[str]

    @classmethod
    def spanned_by(cls, columns: pd.MultiIndex) -> "Study":
        """
        Read the axes off the columns of a summary, see `make_global_summary`.

        Parameters
        ----------
        columns : pd.MultiIndex
            Columns of the summary, one per scenario and planning horizon

        Returns
        -------
        Study
            Runs, horizons, objectives and slacks the summary holds, the cost optimal
            run left out of the latter two
        """
        levels = ["planning_horizon", "alternative_objectives", "slack"]

        return cls(
            runs=columns.droplevel(levels).unique(),
            horizons=sorted(
                columns.get_level_values("planning_horizon").unique(), key=int
            ),
            objectives=[
                o
                for o in columns.get_level_values("alternative_objectives").unique()
                if o
            ],
            slacks=[s for s in columns.get_level_values("slack").unique() if s],
        )

    @property
    def spans_alternatives(self) -> bool:
        """Whether the summary holds anything to compare the cost optimum against."""
        return bool(self.objectives and self.slacks)

    @property
    def x(self) -> list[int]:
        """The planning horizons as the years they are plotted over."""
        return [int(horizon) for horizon in self.horizons]

    @property
    def slack_range(self) -> float:
        """The widest slack searched, what the others are shaded against."""
        return max(float(slack) for slack in self.slacks)

    def pathways(
        self, scenarios: dict[tuple, pd.DataFrame], run: tuple
    ) -> tuple[pd.DataFrame | None, dict[tuple[str, str], pd.DataFrame]]:
        """
        The cost optimal pathway of one run and the near optimal ones beside it.

        Parameters
        ----------
        scenarios : dict[tuple, pd.DataFrame]
            Row by horizon frame per scenario, see `by_scenario`
        run : tuple
            Cluster and options the scenarios belong to

        Returns
        -------
        tuple[pd.DataFrame | None, dict[tuple[str, str], pd.DataFrame]]
            Cost optimal pathway, absent where the run holds none, and the near optimal
            ones keyed by the objective and slack they were searched under
        """
        return scenarios.get((*run, "", "")), {
            (objective, slack): scenarios[(*run, objective, slack)]
            for objective in self.objectives
            for slack in self.slacks
            if (*run, objective, slack) in scenarios
        }


def read_features(file_path: str, region: str) -> pd.DataFrame:
    """
    Read the features measured for one region back off the summary.

    Parameters
    ----------
    file_path : str
        Summary of all pathways, see `make_pathway_summary`
    region : str
        Country the features are read for

    Returns
    -------
    pd.DataFrame
        Value per feature and scenario, the features the region does not carry dropped
    """
    features = pd.read_csv(file_path, index_col=[0, 1], header=list(range(len(LEVELS))))
    features.columns = clean_columns(features.columns)

    return features.xs(region, level="region").dropna(how="all")


def scenario_frame(
    scenarios: dict[tuple, pd.DataFrame],
    run: tuple,
    slack: str,
    objectives: list[str],
    aggregate,
) -> pd.DataFrame:
    """
    Reduce the pathway of every scenario searched at one slack to a row of features.

    The cost optimal pathway leads, so that the range a feature is placed in holds it
    as well and the plots can set it apart from the alternatives.

    Parameters
    ----------
    scenarios : dict[tuple, pd.DataFrame]
        Feature by horizon frame per scenario, see `by_scenario`
    run : tuple
        Cluster and options the scenarios belong to
    slack : str
        Slack the alternatives are searched at
    objectives : list[str]
        Names of the alternate objective functions
    aggregate : Callable[[pd.DataFrame], pd.Series]
        Reduction of a feature by horizon frame to one value per feature

    Returns
    -------
    pd.DataFrame
        Value per scenario and feature
    """
    pathways = {COST_OPTIMAL: scenarios.get((*run, "", ""))} | {
        objective: scenarios.get((*run, objective, slack)) for objective in objectives
    }

    return pd.DataFrame(
        {
            scenario: aggregate(pathway)
            for scenario, pathway in pathways.items()
            if pathway is not None
        }
    ).T


def by_scenario(totals: pd.DataFrame, horizons: list[str]) -> dict[tuple, pd.DataFrame]:
    """Split the columns into one row x horizon frame per scenario."""
    return {
        key: sub.droplevel(SCENARIO_LEVELS).reindex(horizons).T
        for key, sub in totals.T.groupby(level=SCENARIO_LEVELS, sort=False)
    }


def clouds_of(
    scenarios: dict[tuple, pd.DataFrame], study: Study, run: tuple
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    The pathways of one run as a point cloud per planning horizon and slack.

    A slack holds the pathways searched at it and every pathway searched at a tighter
    one. The near optimal rows of a horizon are written against the cost optimal network
    of that horizon, see `set_mga_constraints`, which no slack and no objective moves,
    and the slack of a horizon grows with the nominal one, see `calculate_slack_myopic`.
    A pathway of a tighter search therefore satisfies every row of a wider one, its own
    history along with it, so it belongs to the wider space and says something about its
    shape. It says a lot: the search runs along one feature at a time, which leaves the
    hull of a slack with flat facets a tighter run is found outside of.

    A pathway is named after the objective that found it and, where that was a tighter
    search than the one it is pooled into, after the slack it was found at.

    Parameters
    ----------
    scenarios : dict[tuple, pd.DataFrame]
        Feature by horizon frame per scenario, see `by_scenario`
    study : Study
        Axes the summary spans
    run : tuple
        Cluster and options the scenarios belong to

    Returns
    -------
    dict[str, dict[str, pd.DataFrame]]
        Value per scenario and feature, per horizon and slack
    """
    return {
        horizon: {
            slack: pooled_cloud(scenarios, study, run, horizon, slack)
            for slack in study.slacks
        }
        for horizon in study.horizons
    }


def pooled_cloud(
    scenarios: dict[tuple, pd.DataFrame],
    study: Study,
    run: tuple,
    horizon: str,
    slack: str,
) -> pd.DataFrame:
    """
    Every pathway of one horizon that a slack holds, see `clouds_of`.

    Parameters
    ----------
    scenarios : dict[tuple, pd.DataFrame]
        Feature by horizon frame per scenario, see `by_scenario`
    study : Study
        Axes the summary spans
    run : tuple
        Cluster and options the scenarios belong to
    horizon : str
        Planning horizon the pathways are read at
    slack : str
        Widest slack the pathways were searched at

    Returns
    -------
    pd.DataFrame
        Value per scenario and feature, the cost optimal pathway leading and carried
        once however many searches hold it
    """

    def reduce(pathway: pd.DataFrame) -> pd.Series:
        return pathway[horizon]

    clouds = [scenario_frame(scenarios, run, slack, study.objectives, reduce)]

    for tighter in study.slacks:
        if float(tighter) >= float(slack):
            continue

        cloud = scenario_frame(scenarios, run, tighter, study.objectives, reduce).drop(
            index=COST_OPTIMAL, errors="ignore"
        )
        cloud.index = [f"{name} {slack_label(tighter)}" for name in cloud.index]
        clouds.append(cloud)

    return pd.concat(clouds)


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
