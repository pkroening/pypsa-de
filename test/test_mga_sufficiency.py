# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/sufficiency.py on the toy of `mga_networks`, solved with Gurobi's
barrier without crossover the way the study is.
"""

import numpy as np
import pandas as pd
import pypsa
import pytest

from scripts.mga.labels import DYNAMIC
from scripts.mga.sufficiency import (
    SELF_SUFFICIENCY,
    add_self_sufficiency_limits,
    converted_fuels,
    production_weights,
    self_sufficiency_levels,
    self_sufficiency_limit_name,
    snapshots_of,
)
from test.mga_networks import two_countries, two_countries_pathway

BARRIER: dict = dict(
    solver_name="gurobi", method=2, crossover=0, BarConvTol=1e-4, OutputFlag=0
)

# Electricity crosses the border of the toy, and its gas is bought outside the model
FEATURE: dict = {"imports": {"AC": 1}, "bought_outside": {"gas primary": 1}}

LEVEL: float = 0.7

# Nuclear delivers a production of the country, as van Greevenbroek et al. count it
CONVERSION: dict = {"nuclear": 1}
NUCLEAR_EFFICIENCY: float = 0.326

GENERATORS: tuple = (DYNAMIC, "Generator", "p")
LINKS: tuple = (DYNAMIC, "Link", "p")


def configured(
    n: pypsa.Network,
    levels: dict,
    horizons: tuple = (2030,),
    feature: dict | None = None,
    converted: dict | None = None,
) -> pypsa.Network:
    """The toy with the config the limits are read off."""
    n.config = {
        SELF_SUFFICIENCY: {
            "feature": "imports_PE",
            "levels": levels,
            "converted": converted or {},
        },
        "mga": {"features": {"imports_PE": feature or FEATURE}},
        "scenario": {"planning_horizons": list(horizons)},
    }

    return n


def german_energy(n: pypsa.Network) -> tuple[float, float]:
    """What enters Germany and what it produces itself, off the solved toy."""
    hours = n.snapshot_weightings.objective
    bought = float(n.generators_t.p["DE gas primary"] @ hours)
    # The line runs from Germany, so its flow is an export
    exported = float(n.lines_t.p0["DE0 0-FR0 0"] @ hours)
    produced = float(n.generators_t.p["DE0 0 wind"] @ hours)

    return bought - exported, produced


def with_hydro(n: pypsa.Network) -> pypsa.Network:
    """A reservoir an inflow drives and a pumped store that gives back what it took."""
    n.add("Carrier", ["hydro", "PHS"])
    n.add(
        "StorageUnit",
        "DE0 0 hydro",
        bus="DE0 0",
        carrier="hydro",
        p_nom=10.0,
        max_hours=6,
        inflow=pd.Series(5.0, index=n.snapshots),
    )
    n.add(
        "StorageUnit", "DE0 0 PHS", bus="DE0 0", carrier="PHS", p_nom=10.0, max_hours=6
    )

    return n


def with_heat_pump(n: pypsa.Network) -> pypsa.Network:
    """A German heat pump whose coefficient of performance falls over the snapshots."""
    n.add("Bus", "DE0 0 heat", carrier="heat", country="DE", location="DE0 0")
    n.add("Carrier", ["heat", "air heat pump"])
    n.add(
        "Link",
        "DE0 0 heat pump",
        bus0="DE0 0",
        bus1="DE0 0 heat",
        carrier="air heat pump",
        efficiency=pd.Series(np.linspace(3.0, 2.0, len(n.snapshots)), n.snapshots),
        p_nom=10.0,
    )

    return n


def with_nuclear(n: pypsa.Network) -> pypsa.Network:
    """A uranium bus of Germany's own, its purchase and the plant splitting it."""
    n.add("Carrier", ["uranium", "nuclear"])
    n.add("Bus", "DE uranium", carrier="uranium", country="DE", location="DE")
    n.add(
        "Generator",
        "DE uranium",
        bus="DE uranium",
        carrier="uranium",
        p_nom=1e4,
        marginal_cost=3.0,
    )
    n.add(
        "Link",
        "DE0 0 nuclear",
        bus0="DE uranium",
        bus1="DE0 0",
        carrier="nuclear",
        efficiency=NUCLEAR_EFFICIENCY,
        p_nom=50.0,
    )

    return n


def test_a_commodity_generator_is_an_import_rather_than_a_production():
    own = production_weights(two_countries(), FEATURE, "DE")[GENERATORS].index

    assert "DE0 0 wind" in own
    assert "DE gas primary" not in own
    assert not own.intersection(["FR0 0 wind", "FR gas primary"]).size


def test_a_generator_bounded_at_zero_takes_energy_rather_than_giving_it():
    n = two_countries()
    n.add("Carrier", "heat vent")
    n.add(
        "Generator",
        "DE0 0 vent",
        bus="DE0 0",
        carrier="heat vent",
        p_nom=10.0,
        p_max_pu=0.0,
        p_min_pu=-1.0,
    )

    assert "DE0 0 vent" not in production_weights(n, FEATURE, "DE")[GENERATORS].index


def test_only_the_storage_unit_an_inflow_drives_counts_as_production():
    weights = production_weights(with_hydro(two_countries()), FEATURE, "DE")

    assert list(weights[(DYNAMIC, "StorageUnit", "p_dispatch")].index) == [
        "DE0 0 hydro"
    ]


def test_a_heat_pump_lifts_the_ambient_heat_of_its_country():
    n = with_heat_pump(two_countries())
    cop = n.links_t.efficiency["DE0 0 heat pump"]

    lifted = production_weights(n, FEATURE, "DE")[LINKS]["DE0 0 heat pump"]
    assert lifted.tolist() == pytest.approx((cop - 1).tolist())
    assert LINKS not in production_weights(n, FEATURE, "FR")


def test_a_conversion_delivers_the_production_and_its_fuel_counts_for_nothing():
    n = with_nuclear(two_countries())
    assert converted_fuels(n, CONVERSION) == {"uranium"}

    weights = production_weights(n, FEATURE, "DE", converted=CONVERSION)
    assert "DE uranium" not in weights[GENERATORS].index
    assert "DE0 0 wind" in weights[GENERATORS].index
    assert (weights[LINKS]["DE0 0 nuclear"] == NUCLEAR_EFFICIENCY).all()
    assert LINKS not in production_weights(n, FEATURE, "FR", converted=CONVERSION)


def test_a_fuel_both_bought_outside_and_converted_is_refused():
    feature = {"imports": {"AC": 1}, "bought_outside": {"gas primary": 1, "uranium": 1}}
    n = configured(
        with_nuclear(two_countries()),
        {2030: LEVEL},
        feature=feature,
        converted=CONVERSION,
    )
    n.optimize.create_model()

    with pytest.raises(ValueError, match="both sides of the row"):
        add_self_sufficiency_limits(n, 2030)


def test_the_optimum_of_the_toy_leans_on_what_enters_germany():
    n = two_countries()
    n.optimize(**BARRIER)
    entering, produced = german_energy(n)

    assert entering > (1 - LEVEL) / LEVEL * produced


def test_the_row_holds_the_country_to_the_share_it_names():
    n = configured(two_countries(), {2030: LEVEL})
    n.optimize.create_model()
    add_self_sufficiency_limits(n, 2030)
    assert (
        f"GlobalConstraint-{self_sufficiency_limit_name('DE')}" in n.model.constraints
    )

    status, condition = n.optimize.solve_model(**BARRIER)
    assert (status, condition) == ("ok", "optimal")

    entering, produced = german_energy(n)
    assert entering <= (1 - LEVEL) / LEVEL * produced + 1e-3
    assert produced / (produced + entering) >= LEVEL - 1e-3


def test_a_horizon_without_a_level_is_free():
    n = configured(two_countries_pathway(), {2040: LEVEL}, horizons=(2030, 2040))
    n.optimize.create_model(multi_investment_periods=True)
    add_self_sufficiency_limits(n)

    held = [row for row in n.global_constraints.index if SELF_SUFFICIENCY in row]
    assert sorted(held) == [
        self_sufficiency_limit_name("DE", 2040),
        self_sufficiency_limit_name("FR", 2040),
    ]


def test_a_varying_efficiency_is_weighted_per_snapshot_of_the_horizon():
    n = with_heat_pump(two_countries_pathway())
    configured(n, {2040: LEVEL}, horizons=(2030, 2040))
    n.optimize.create_model(multi_investment_periods=True)
    add_self_sufficiency_limits(n)

    window = snapshots_of(n, 2040)
    row = n.model.constraints[
        f"GlobalConstraint-{self_sufficiency_limit_name('DE', 2040)}"
    ]
    terms = row.lhs.flat.set_index("vars")["coeffs"]
    labels = n.model["Link-p"].loc[window, ["DE0 0 heat pump"]].labels.values.ravel()
    lifted = n.links_t.efficiency.loc[window, "DE0 0 heat pump"] - 1
    assert terms[labels].tolist() == pytest.approx(
        (-(1 - LEVEL) / LEVEL * lifted).tolist()
    )


def test_a_share_outside_the_unit_interval_is_refused():
    with pytest.raises(ValueError, match="in \\(0, 1]"):
        self_sufficiency_levels({"levels": {2030: 1.5}})


def test_a_level_holding_no_horizon_of_the_study_is_reported_and_left_unused(caplog):
    n = configured(two_countries(), {2050: LEVEL})
    n.optimize.create_model()
    add_self_sufficiency_limits(n, 2030)

    assert "hold no horizon" in caplog.text
    assert n.global_constraints.empty


def test_a_network_of_one_unnamed_horizon_has_to_say_which_year_it_is():
    n = configured(two_countries(), {2030: LEVEL})
    n.optimize.create_model()

    with pytest.raises(ValueError, match="does not say which year"):
        add_self_sufficiency_limits(n)


def test_a_config_without_a_level_leaves_the_network_alone():
    n = configured(two_countries(), {2030: None})
    n.optimize.create_model()
    add_self_sufficiency_limits(n, 2030)

    assert n.global_constraints.empty
