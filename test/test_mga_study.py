# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/study.py, the axes a study spans and the clouds it is read as.
"""

import pandas as pd

from scripts.make_global_summary import LEVELS
from scripts.mga.study import COST_OPTIMAL, Study, by_scenario, clouds_of

HORIZONS: list[str] = ["2030", "2040"]
SLACKS: list[str] = ["0.05", "0.1"]
OBJECTIVES: list[str] = ["min-a", "max-b"]


def summary() -> pd.DataFrame:
    """One cost optimal pathway and one per objective and slack, in two features."""
    scenarios = [("", "")] + [(o, s) for o in OBJECTIVES for s in SLACKS]
    columns = pd.MultiIndex.from_tuples(
        [
            ("6", "", objective, slack, horizon)
            for objective, slack in scenarios
            for horizon in HORIZONS
        ],
        names=LEVELS,
    )
    values = [
        [float(i) for i in range(len(columns))],
        [float(-i) for i in range(len(columns))],
    ]

    return pd.DataFrame(
        values, index=pd.Index(["a", "b"], name="feature"), columns=columns
    )


def clouds() -> dict[str, dict[str, pd.DataFrame]]:
    features = summary()
    study = Study.spanned_by(features.columns)

    return clouds_of(by_scenario(features, study.horizons), study, study.runs[0])


def test_clouds_of_holds_every_horizon_and_slack():
    assert list(clouds()) == HORIZONS
    assert list(clouds()["2030"]) == SLACKS


def test_the_tightest_slack_holds_its_own_pathways_alone():
    cloud = clouds()["2030"]["0.05"]

    assert list(cloud.index) == [COST_OPTIMAL, *OBJECTIVES]


def test_a_wider_slack_holds_what_a_tighter_one_found():
    cloud = clouds()["2030"]["0.1"]

    assert list(cloud.index) == [
        COST_OPTIMAL,
        "min-a",
        "max-b",
        "min-a s=5%",
        "max-b s=5%",
    ]


def test_the_cost_optimal_pathway_is_pooled_once():
    cloud = clouds()["2040"]["0.1"]

    assert list(cloud.index).count(COST_OPTIMAL) == 1
    assert not cloud.index.duplicated().any()


def test_a_pooled_pathway_keeps_the_values_it_was_found_with():
    tight = clouds()["2030"]["0.05"]
    wide = clouds()["2030"]["0.1"]

    pd.testing.assert_series_equal(
        wide.loc["min-a s=5%"], tight.loc["min-a"], check_names=False
    )
