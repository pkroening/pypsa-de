# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/evaluate_cost_recovery.py, what the assets of a run are charged.
"""

import pypsa

from scripts.evaluate_cost_recovery import LEVELS, objective_premium


def test_a_range_run_charges_no_premium():
    premium = objective_premium(
        pypsa.Network(), {}, "DE", "min-inequality_wind_capita_R0.01", mu=1.0
    )
    assert premium.empty
    assert list(premium.index.names) == LEVELS


def test_the_cost_optimal_run_charges_no_premium():
    assert objective_premium(pypsa.Network(), {}, "DE", "", mu=1.0).empty
