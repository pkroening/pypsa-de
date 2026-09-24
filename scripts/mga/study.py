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
from scripts.mga.naming import parse_feature, parse_measure
from scripts.mga.registry import variant_name

logger = logging.getLogger(__name__)

SCENARIO_LEVELS: list[str] = LEVELS[:-1]
COST_OPTIMAL: str = "cost optimal"
OTHER_GROUP: str = "other"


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
        Read the axes off the columns of a summary, see `make_global_summary`, the cost
        optimal run left out of the objectives and slacks.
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
        The cost optimal pathway of one run, once per slack, and the near optimal ones
        keyed by the objective and slack they were searched under. Most of what is
        measured of the cost optimum reads the same at every slack; what is measured of
        the study around it does not, see `cost_optimal_pathway`.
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
    The features measured for one region, per feature and scenario, read off the summary
    of `make_pathway_summary`; the features the region does not carry dropped.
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
    Reduce the pathway of every scenario searched at one slack to a row of features by
    `aggregate`, the cost optimal pathway leading so that the range a feature is placed
    in holds it and the plots can set it apart.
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
    The cost optimal pathway of one run, read against the slack it is compared at. What
    is measured of the study around it is written once per slack, see
    `with_flexibility`, and overrides the one column the network wrote; None where the
    run holds no cost optimal pathway.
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

    A slack holds the pathways searched at it and every one searched at a tighter slack:
    the rows of a horizon are written against its cost optimal network, see
    `set_mga_constraints`, which no slack and no objective moves, and the slack of a
    horizon grows with the nominal one, see `calculate_slack_myopic`, so a pathway of a
    tighter search satisfies every row of a wider one, its history along with it. It
    says a lot about the shape: the search runs along one feature at a time, which
    leaves the hull of a slack with flat facets a tighter run is found outside of. A
    pathway is named after the objective that found it and, where pooled into a wider
    search, after the slack it was found at.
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
    Every pathway of `horizon` that `slack` holds, see `clouds_of`, the cost optimal
    pathway leading and carried once however many searches hold it.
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


def feature_groups(groups_config: dict, measured: pd.Index) -> dict[str, list[str]]:
    """
    The features of every group of `mga: feature_groups:`, the ones the study did not
    measure dropped; one unnamed group of everything measured where none is configured,
    so that the plots land where they did without groups. A group listing other groups
    by their YAML alias holds the features of those.
    """
    if not groups_config:
        return {"": list(measured)}

    groups = {}
    missing = set()
    for group, entries in groups_config.items():
        names = dict.fromkeys(
            name
            for entry in entries or []
            for name in (entry if isinstance(entry, list) else [entry])
        )
        held = [feature for feature in names if feature in measured]
        missing |= names.keys() - set(measured)
        if held:
            groups[group] = held

    if missing:
        logger.warning(f"The study measures no {sorted(missing)} to group.")

    return groups


def objective_groups(
    objectives: list[str], groups: dict[str, list[str]]
) -> dict[str, list[str]]:
    """
    The objectives sorted into every group holding the feature each one searches along,
    in the order of the groups; the ones searching along a feature no group holds
    under `OTHER_GROUP`, so that no run is lost to the grouping.
    """
    grouped: dict[str, list[str]] = {group: [] for group in groups}
    for objective in objectives:
        feature = variant_name(parse_feature(objective), parse_measure(objective))
        holding = [group for group, features in groups.items() if feature in features]
        for group in holding or [OTHER_GROUP]:
            grouped.setdefault(group, []).append(objective)

    return {group: held for group, held in grouped.items() if held}
