# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The axes a summary of the near optimal pathways spans and the clouds it is read as.

Every summary of the study carries the same columns, see `LEVELS`, so the runs, the
horizons, the objectives and the slacks it holds are read off them once, see `Study`,
and passed around rather than derived per reader. What a reader then wants is either
one pathway at a time, see `Study.pathways`, or all of them at one horizon at once, see
`clouds_of`, which is the point cloud the shape of the explored space is taken of.

Reading a study is kept apart from drawing it, see `plot`, so that a summary can be
collected and measured without a figure in sight.
"""

import logging
from typing import NamedTuple

import pandas as pd

from scripts.make_global_summary import LEVELS

logger = logging.getLogger(__name__)

SCENARIO_LEVELS: list[str] = LEVELS[:-1]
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

    def optimum(
        self, scenarios: dict[tuple, pd.DataFrame], run: tuple
    ) -> pd.DataFrame | None:
        """The cost optimal network of one run, what no slack of the study moves."""
        return scenarios.get((*run, "", ""))

    def pathways(
        self, scenarios: dict[tuple, pd.DataFrame], run: tuple
    ) -> tuple[dict[str, pd.DataFrame], dict[tuple[str, str], pd.DataFrame]]:
        """
        The cost optimal pathway of one run and the near optimal ones beside it.

        The cost optimal pathway comes back once per slack. Most of what is measured of
        it is a property of the one network that was solved and reads the same at every
        slack; what is measured of the study around it does not, see
        `cost_optimal_pathway`.

        Parameters
        ----------
        scenarios : dict[tuple, pd.DataFrame]
            Row by horizon frame per scenario, see `by_scenario`
        run : tuple
            Cluster and options the scenarios belong to

        Returns
        -------
        tuple[dict[str, pd.DataFrame], dict[tuple[str, str], pd.DataFrame]]
            Cost optimal pathway per slack, empty where the run holds none, and the
            near optimal ones keyed by the objective and slack they were searched under
        """
        optimal = {
            slack: pathway
            for slack in self.slacks
            if (pathway := cost_optimal_pathway(scenarios, run, slack)) is not None
        }

        return optimal, {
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
    pathways = {COST_OPTIMAL: cost_optimal_pathway(scenarios, run, slack)} | {
        objective: scenarios.get((*run, objective, slack)) for objective in objectives
    }

    return pd.DataFrame(
        {
            scenario: aggregate(pathway)
            for scenario, pathway in pathways.items()
            if pathway is not None
        }
    ).T


def cost_optimal_pathway(
    scenarios: dict[tuple, pd.DataFrame], run: tuple, slack: str
) -> pd.DataFrame | None:
    """
    The cost optimal pathway of one run, read against the slack it is compared at.

    Most of what is measured of the cost optimum is a property of the one network that
    was solved, which no slack moves. What is measured of the study around it is not,
    see `with_flexibility`, and is written once per slack; a row the slack asked for
    carries is read from there and the rest off the one column the network wrote.

    Parameters
    ----------
    scenarios : dict[tuple, pd.DataFrame]
        Row by horizon frame per scenario, see `by_scenario`
    run : tuple
        Cluster and options the scenarios belong to
    slack : str
        Slack the alternatives are compared at

    Returns
    -------
    pd.DataFrame | None
        Row by horizon frame, absent where the run holds no cost optimal pathway
    """
    pathway = scenarios.get((*run, "", ""))
    per_slack = scenarios.get((*run, "", slack))
    if pathway is None or per_slack is None:
        return pathway

    pathway = pathway.copy()
    pathway.update(per_slack)

    return pathway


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


def slack_label(slack: str) -> str:
    """Name a slack the way the study states it, without trailing zeros."""
    return f"s={float(slack) * 100:g}%"
