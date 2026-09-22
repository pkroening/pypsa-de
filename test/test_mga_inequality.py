# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for the inequality objectives, the spread of a quantity over the regions read off
either side of the optimization.
"""

import linopy
import pandas as pd
import pytest

from scripts.mga.features.inequality.measures import (
    inequality_difference,
    inequality_dispersion,
    inequality_gini,
)
from scripts.mga.features.inequality.naming import (
    INEQUALITY_INVESTMENT,
    base_feature,
    inequality_denominators,
    parse_denominator,
)
from scripts.mga.features.inequality.objective import (
    build_difference_objective,
    build_dispersion_objective,
    difference_scale,
    dispersion_scale,
)
from scripts.mga.features.inequality.shares import (
    INEQUALITY_DENOMINATORS,
    spread_against,
)
from scripts.mga.naming import parse_feature, parse_measure

SHARES = pd.Series({"A": 0.0, "B": 1.0, "C": 3.0})


def test_measures_sum_over_the_pairs():
    # Squares 1 + 9 + 4, absolute 1 + 3 + 2
    assert inequality_dispersion(SHARES) == pytest.approx(14.0)
    assert inequality_difference(SHARES) == pytest.approx(6.0)
    # The Gini is the absolute difference over the regions times what they carry
    assert inequality_gini(SHARES) == pytest.approx(6.0 / (3 * 4.0))
    assert inequality_difference(SHARES.iloc[:1]) == 0.0


@pytest.mark.parametrize(
    ("objective", "feature", "measure"),
    [
        ("min-inequality_wind_capita_quadratic", "inequality_wind_capita", "quadratic"),
        (
            "min-inequality_wind_capita_difference",
            "inequality_wind_capita",
            "difference",
        ),
        ("min-inequality_wind_capita_R0.01", "inequality_wind_capita", ""),
        ("min-inequality_wind_capita", "inequality_wind_capita", ""),
        (
            "min-inequality_investment_industry_difference",
            "inequality_investment_industry",
            "difference",
        ),
    ],
)
def test_the_measure_is_named_beside_the_feature(objective, feature, measure):
    assert parse_feature(objective) == feature
    assert parse_measure(objective) == measure


def test_the_investment_takes_every_denominator_but_what_a_region_hosts():
    assert list(INEQUALITY_DENOMINATORS)[:2] == ["potential", "yield"]
    assert inequality_denominators(INEQUALITY_INVESTMENT) == [
        "absolute",
        "capita",
        "industry",
    ]
    for per in ("potential", "yield"):
        with pytest.raises(ValueError, match=per):
            spread_against(None, per, None, pd.Index(["a", "b"]))
    assert base_feature("inequality_investment_capita") == INEQUALITY_INVESTMENT
    assert parse_denominator("inequality_investment_capita") == "capita"


@pytest.fixture
def shares() -> tuple[linopy.Model, dict[str, linopy.LinearExpression]]:
    """Three regions over two horizons, one of them built out and fixed."""
    m = linopy.Model()
    periods = pd.Index([2030, 2040], name="period")
    bounds = {"A": (3.0, 3.0), "B": (0.0, 1.0), "C": (0.0, 5.0)}
    return m, {
        region: 1.0 * m.add_variables(lower=lo, upper=up, coords=[periods], name=region)
        for region, (lo, up) in bounds.items()
    }


def solved_shares(shares, period) -> pd.Series:
    return pd.Series(
        {
            region: float(expr.solution.sel(period=period))
            for region, expr in shares.items()
        }
    )


def test_difference_objective_reads_back_as_the_measure(shares):
    m, shares = shares
    m.objective = build_difference_objective(m, shares, "min-inequality_difference")
    m.solve(solver_name="highs")

    # B up to its bound, C anywhere between B and A: 2 + 2 either way
    assert m.objective.value == pytest.approx(2 * 4.0)
    for period in (2030, 2040):
        assert inequality_difference(solved_shares(shares, period)) == pytest.approx(
            4.0
        )
    assert difference_scale(shares) == pytest.approx(2.0)


def test_dispersion_objective_reads_back_as_the_measure(shares):
    m, shares = shares
    m.objective = build_dispersion_objective(m, shares, "min-inequality", 1.0)
    m.solve(solver_name="highs")

    # B up to its bound, C halfway between: 4 + 1 + 1
    assert m.objective.value == pytest.approx(2 * 6.0, rel=1e-4)
    for period in (2030, 2040):
        assert inequality_dispersion(solved_shares(shares, period)) == pytest.approx(
            6.0, rel=1e-4
        )
    assert dispersion_scale(shares, 1.0) == pytest.approx(6.0)


def test_the_dispersion_keeps_a_coefficient_a_solver_carries(shares):
    """A share on a large magnitude must not scale its own square out of range."""
    m, shares = shares
    reference = 1e10
    objective = build_dispersion_objective(m, shares, "min-inequality", reference)
    scale = dispersion_scale(shares, reference)

    # What the solver is handed, see `set_mga_objective`
    coefficients = abs((objective / scale).coeffs)

    assert float(coefficients.max()) == pytest.approx(reference / 2.0, rel=1e-6)
    assert float(coefficients.min()) > 1e-6
