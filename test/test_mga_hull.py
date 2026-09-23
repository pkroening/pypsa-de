# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/hull.py, the outline of the explored near optimal space.
"""

import numpy as np
import pandas as pd
import pytest

from scripts.mga.hull import (
    dimension_pairs,
    flexibility,
    hull_polygon,
    mean_widths,
    projection,
    projection_spaces,
)


def cloud(points: dict[str, tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame(points, index=["x", "y"]).T


def test_projection_spaces_keeps_what_the_study_measured():
    config = {"capacity": ["capac_pv", "capac_wind_on", "capac_ccgt"]}
    measured = pd.Index(["capac_pv", "capac_wind_on", "cost"])

    assert projection_spaces(config, measured) == {
        "capacity": ["capac_pv", "capac_wind_on"]
    }


def test_projection_spaces_drops_a_space_without_a_plane():
    config = {"capacity": ["capac_pv", "capac_ccgt"], "output": []}

    assert projection_spaces(config, pd.Index(["capac_pv"])) == {}


def test_projection_spaces_of_nothing_is_nothing():
    assert projection_spaces({}, pd.Index(["capac_pv"])) == {}
    assert projection_spaces(None, pd.Index(["capac_pv"])) == {}


def test_dimension_pairs_names_every_plane_once():
    assert dimension_pairs(["a", "b", "c"]) == [("a", "b"), ("a", "c"), ("b", "c")]


def test_projection_drops_what_a_pathway_is_missing():
    frame = pd.DataFrame(
        {"a": [1.0, 2.0], "b": [3.0, np.nan], "c": [5.0, 6.0]}, index=["one", "two"]
    )
    projected = projection(frame, ("a", "b"))

    assert list(projected.columns) == ["a", "b"]
    assert list(projected.index) == ["one"]


def test_hull_polygon_keeps_the_corners_and_drops_the_interior():
    points = cloud(
        {
            "sw": (0.0, 0.0),
            "se": (1.0, 0.0),
            "ne": (1.0, 1.0),
            "nw": (0.0, 1.0),
            "middle": (0.5, 0.5),
        }
    )
    outline = hull_polygon(points)

    assert set(outline.index) == {"sw", "se", "ne", "nw"}
    pd.testing.assert_frame_equal(
        outline.sort_index(), points.drop("middle").sort_index()
    )


def test_hull_polygon_survives_incomparable_units():
    points = cloud(
        {
            "sw": (0.0, 0.0),
            "se": (1e12, 0.0),
            "ne": (1e12, 1e-6),
            "nw": (0.0, 1e-6),
            "middle": (5e11, 5e-7),
        }
    )
    assert set(hull_polygon(points).index) == {"sw", "se", "ne", "nw"}


def test_hull_polygon_outlines_a_flat_study_by_its_extremes():
    points = cloud({"low": (0.0, 0.0), "mid": (1.0, 2.0), "high": (2.0, 4.0)})
    outline = hull_polygon(points)

    assert list(outline.index) == ["low", "high"]
    pd.testing.assert_frame_equal(outline, points.drop("mid"))


def test_hull_polygon_outlines_a_feature_the_study_cannot_move():
    points = cloud({"a": (0.0, 1.0), "b": (1.0, 1.0), "c": (2.0, 1.0)})

    assert list(hull_polygon(points).index) == ["a", "c"]


def test_hull_polygon_of_one_pathway_is_that_pathway():
    points = cloud({"a": (1.0, 1.0), "b": (1.0, 1.0), "c": (1.0, 1.0)})

    assert list(hull_polygon(points).index) == ["a"]


def test_hull_polygon_of_fewer_than_three_pathways_is_all_of_them():
    points = cloud({"a": (0.0, 0.0), "b": (1.0, 1.0)})

    pd.testing.assert_frame_equal(hull_polygon(points), points)


def test_hull_polygon_needs_a_plane():
    with pytest.raises(ValueError, match="two features"):
        hull_polygon(pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]}))


def cube() -> pd.DataFrame:
    """The unit cube, whose slices are all the same square."""
    corners = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]

    return pd.DataFrame(corners, columns=["x", "y", "z"])


def pyramid() -> pd.DataFrame:
    """A unit square at x = 0 drawn to a point at x = 1, so its slices shrink."""
    base = [(0.0, y, z) for y in (0.0, 1.0) for z in (0.0, 1.0)]

    return pd.DataFrame([*base, (1.0, 0.5, 0.5)], columns=["x", "y", "z"])


# Five cuts inset by a hundredth of the span, see `SLICE_INSET`
CUTS: list[float] = [0.01, 0.255, 0.5, 0.745, 0.99]


def test_mean_widths_of_a_cube_are_the_same_everywhere():
    widths = mean_widths(cube(), "x", levels=5)

    assert list(widths.index) == pytest.approx(CUTS)
    assert widths.to_numpy() == pytest.approx(1.0)


def test_mean_widths_stay_off_the_extremes():
    widths = mean_widths(pyramid(), "x", levels=5)

    # A cut laid on the boundary reads a facet or nothing, depending on conditioning
    assert widths.index[0] > 0.0
    assert widths.index[-1] < 1.0


def test_mean_widths_follow_the_shape_of_the_space():
    widths = mean_widths(pyramid(), "x", levels=5)

    # The square of side 1 - x, in both remaining features
    assert widths.to_numpy() == pytest.approx([1 - cut for cut in CUTS], abs=1e-9)


def test_mean_widths_are_read_in_the_unit_of_the_space():
    widths = mean_widths(pyramid() * 1e9, "x", levels=5)

    assert widths.to_numpy() == pytest.approx(
        [(1 - cut) * 1e9 for cut in CUTS], rel=1e-6
    )


def test_flexibility_is_the_mean_width_against_the_widest():
    left = flexibility(pyramid(), "x", levels=5)

    assert left.to_numpy() == pytest.approx(
        [(1 - cut) / (1 - CUTS[0]) for cut in CUTS], abs=1e-9
    )


def test_flexibility_of_a_study_spanning_no_body_is_empty():
    flat = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0], "z": [0.0, 1.0, 2.0]}
    )

    assert flexibility(flat, "x").empty
