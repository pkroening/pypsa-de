# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/flexibility.py, what a pathway leaves the rest of its space.
"""

import pandas as pd

from scripts.make_global_summary import LEVELS
from scripts.mga.flexibility import (
    PREFIX,
    cloud_flexibility,
    measured_pathways,
    with_flexibility,
)
from scripts.mga.study import COST_OPTIMAL

HORIZONS: list[str] = ["2030", "2040"]
SLACKS: list[str] = ["0.05", "0.1"]
OBJECTIVES: list[str] = ["min-a", "max-a", "min-b", "max-b"]
SPACES: dict[str, list[str]] = {"square": ["a", "b"]}


def cloud() -> pd.DataFrame:
    """A square, the cost optimum in the middle of it."""
    corners = {
        COST_OPTIMAL: (0.5, 0.5),
        "min-a": (0.0, 0.5),
        "max-a": (1.0, 0.5),
        "min-b": (0.5, 0.0),
        "max-b": (0.5, 1.0),
    }

    return pd.DataFrame(corners, index=["a", "b"]).T


def summary() -> pd.DataFrame:
    """The same square at every horizon and slack, grown a little by the slack."""
    points = cloud()
    columns, values = [], []
    for scenario in points.index:
        objective = "" if scenario == COST_OPTIMAL else scenario
        for slack in SLACKS if objective else [""]:
            for horizon in HORIZONS:
                columns.append(("6", "", objective, slack, horizon))
                values.append(points.loc[scenario] * (1 + float(slack or 0)))

    frame = pd.DataFrame(
        values, index=pd.MultiIndex.from_tuples(columns, names=LEVELS)
    ).T
    frame.index = pd.MultiIndex.from_product(
        [frame.index, ["DE"]], names=["feature", "region"]
    )

    return frame


def test_measured_pathways_leaves_out_what_a_tighter_search_found():
    pooled = cloud().copy()
    pooled.index = [*cloud().index[:-1], "min-b s=5%"]

    assert measured_pathways(pooled, OBJECTIVES) == [
        COST_OPTIMAL,
        "min-a",
        "max-a",
        "min-b",
    ]


def test_the_indicator_is_named_after_the_feature_it_holds():
    measured = cloud_flexibility(cloud(), SPACES, OBJECTIVES, levels=20)

    assert list(measured.columns) == [
        PREFIX + "square",
        PREFIX + "a",
        PREFIX + "b",
    ]


def test_a_space_is_the_mean_of_the_features_it_spans():
    measured = cloud_flexibility(cloud(), SPACES, OBJECTIVES, levels=20)

    pd.testing.assert_series_equal(
        measured[PREFIX + "square"],
        measured[[PREFIX + "a", PREFIX + "b"]].mean(axis="columns"),
        check_names=False,
    )


def test_the_middle_of_a_square_is_freer_than_its_corners():
    measured = cloud_flexibility(cloud(), SPACES, OBJECTIVES, levels=21)

    assert measured.loc[COST_OPTIMAL, PREFIX + "a"] == 1.0
    assert (
        measured.loc["min-a", PREFIX + "a"] < measured.loc[COST_OPTIMAL, PREFIX + "a"]
    )
    assert (
        measured.loc["max-a", PREFIX + "a"] < measured.loc[COST_OPTIMAL, PREFIX + "a"]
    )


def test_the_share_never_leaves_the_unit_interval():
    measured = cloud_flexibility(cloud(), SPACES, OBJECTIVES, levels=20)

    assert measured.to_numpy().min() >= 0.0
    assert measured.to_numpy().max() <= 1.0


def test_a_feature_of_two_spaces_is_measured_in_one():
    spaces = {"square": ["a", "b"], "again": ["a", "b"]}
    measured = cloud_flexibility(cloud(), spaces, OBJECTIVES, levels=10)

    assert list(measured.columns) == [
        PREFIX + "square",
        PREFIX + "a",
        PREFIX + "b",
    ]


def test_every_pathway_is_written_under_its_own_slack():
    grown = with_flexibility(summary(), {"square": ["a", "b"]}, "DE", levels=10)
    rows = grown.loc[
        [(PREFIX + "square", "DE"), (PREFIX + "a", "DE"), (PREFIX + "b", "DE")]
    ]
    searched = rows.loc[:, rows.columns.get_level_values("slack") != ""]

    assert not searched.isna().to_numpy().any()
    assert rows.loc[:, rows.columns.get_level_values("slack") == ""].isna().all().all()


def test_the_cost_optimum_is_measured_in_every_slack():
    grown = with_flexibility(summary(), {"square": ["a", "b"]}, "DE", levels=10)
    optimal = grown.xs("", level="alternative_objectives", axis="columns")

    assert sorted(optimal.columns.get_level_values("slack").unique()) == [
        "",
        *SLACKS,
    ]
    assert optimal[("6", "", "", "2030")].loc[(PREFIX + "a", "DE")] != 0


def test_the_measured_features_are_left_alone():
    features = summary()
    grown = with_flexibility(features, {"square": ["a", "b"]}, "DE", levels=10)

    pd.testing.assert_frame_equal(grown.loc[features.index, features.columns], features)


def test_a_study_without_alternatives_is_left_alone():
    features = summary()
    optimal = features.loc[:, features.columns.get_level_values("slack") == ""]
    grown = with_flexibility(optimal, {"square": ["a", "b"]}, "DE", levels=10)

    pd.testing.assert_frame_equal(grown, optimal)


def test_a_region_without_features_is_left_alone():
    features = summary()
    grown = with_flexibility(features, {"square": ["a", "b"]}, "FR", levels=10)

    pd.testing.assert_frame_equal(grown, features)


def test_a_space_the_study_does_not_span_is_left_alone():
    features = summary()
    grown = with_flexibility(features, {"square": ["a", "c"]}, "DE", levels=10)

    pd.testing.assert_frame_equal(grown, features)
