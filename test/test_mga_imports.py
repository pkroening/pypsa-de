# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/mga/features/imports.py, what enters the country and how it is named.
"""

import pypsa
import pytest

from scripts.mga.features.imports import (
    base_import_feature,
    bought_outside,
    build_import_objective,
    carries_imports,
    import_commodity,
    import_contributions,
    import_weights,
    import_weights_config,
    netted_feature,
    netting_groups,
    parse_netting,
)
from test.mga_networks import solved_two_countries

WEIGHTS = {
    "imports": {"AC": 1, "H2": 0.5},
    "bought_outside": {"gas primary": 1, "import oil": 0.35},
}


@pytest.mark.parametrize(
    ("objective", "base", "netting"),
    [
        ("min-imports_PE_net_carrier", "min-imports_PE", "net_carrier"),
        ("imports_PE_fossil_gross", "imports_PE_fossil", "gross"),
        ("imports_ELEQ_net_total", "imports_ELEQ", "net_total"),
    ],
)
def test_the_netting_ends_the_name(objective, base, netting):
    assert parse_netting(objective) == netting
    assert base_import_feature(objective) == base
    assert netted_feature(base, netting) == objective


def test_a_name_without_a_netting_is_refused():
    with pytest.raises(ValueError, match="net_carrier"):
        parse_netting("min-imports_PE")


def test_a_feature_is_defined_by_either_mapping():
    assert carries_imports({"imports": {"AC": 1}})
    assert carries_imports({"bought_outside": {"coal": 1}})
    assert not carries_imports({"weights": {}})
    assert not carries_imports(None)
    assert import_weights_config({"imports": {"AC": 1}}) == {
        "imports": {"AC": 1},
        "bought_outside": {},
    }


@pytest.fixture
def network() -> pypsa.Network:
    """Two countries, one connector of each kind and two purchases, one of them named."""
    n = pypsa.Network()
    n.add(
        "Bus",
        ["DE0", "FR0", "DE0 H2", "FR0 H2", "DE0 oil", "DE0 gas primary", "DE0 biomass"],
        carrier=["AC", "AC", "H2", "H2", "oil", "gas primary", "solid biomass"],
        country=["DE", "FR", "DE", "FR", "DE", "DE", "DE"],
        location=["DE0", "FR0", "DE0", "FR0", "DE0", "DE0", "DE0"],
    )
    n.add("Bus", "co2 atmosphere", carrier="co2", country="", location="")
    n.add("Line", "DE0-FR0", bus0="DE0", bus1="FR0", carrier="AC", s_nom=1.0, x=0.1)
    n.add(
        "Link",
        "FR0-DE0 DC",
        bus0="FR0",
        bus1="DE0",
        carrier="DC",
        efficiency=0.9,
        p_nom=1.0,
    )
    n.add(
        "Link",
        "DE0-FR0 H2 pipeline",
        bus0="DE0 H2",
        bus1="FR0 H2",
        carrier="H2 pipeline",
        efficiency=0.95,
        p_nom=1.0,
    )
    n.add(
        "Link",
        "DE0 import oil",
        bus0="co2 atmosphere",
        bus1="DE0 oil",
        carrier="import oil",
        efficiency=0.9,
        p_nom=1.0,
    )
    n.add("Generator", "DE0 gas primary", bus="DE0 gas primary", carrier="gas primary")
    n.add("Generator", "DE0 biomass", bus="DE0 biomass", carrier="solid biomass")
    return n


def test_purchases_are_the_named_carriers(network):
    outside = bought_outside(network, "Link", WEIGHTS)
    assert outside.to_dict() == {
        "FR0-DE0 DC": False,
        "DE0-FR0 H2 pipeline": False,
        "DE0 import oil": True,
    }
    commodity = import_commodity(network, "Link", WEIGHTS)
    # a connector is measured at its first bus, a purchase where it arrives
    assert commodity.to_dict() == {
        "FR0-DE0 DC": "AC",
        "DE0-FR0 H2 pipeline": "H2",
        "DE0 import oil": "oil",
    }


def test_weights_follow_the_commodity_and_the_direction(network):
    weights = import_weights(network, WEIGHTS, "DE")
    assert set(weights) == {
        ("dynamic", "Line", "s"),
        ("dynamic", "Link", "p"),
        ("dynamic", "Generator", "p"),
    }
    # the line leaves the country as seen from its first bus; the dc link enters it
    # and counts what arrives, the pipeline leaves it and counts what is sent
    assert weights[("dynamic", "Line", "s")].to_dict() == {"DE0-FR0": -1.0}
    assert weights[("dynamic", "Link", "p")].to_dict() == pytest.approx(
        {"FR0-DE0 DC": 0.9, "DE0-FR0 H2 pipeline": -0.5, "DE0 import oil": 0.35 * 0.9}
    )
    # the biomass is not bought outside and carries no weight
    assert weights[("dynamic", "Generator", "p")].to_dict() == {"DE0 gas primary": 1.0}


def test_netting_groups_the_flows_by_commodity(network):
    assert netting_groups(network, "Link", "gross", WEIGHTS) is None
    by_carrier = netting_groups(network, "Link", "net_carrier", WEIGHTS)
    assert by_carrier.to_dict() == {
        "FR0-DE0 DC": "AC",
        "DE0-FR0 H2 pipeline": "H2",
        "DE0 import oil": "oil",
    }
    assert netting_groups(network, "Link", "net_total", WEIGHTS).eq("all").all()


def test_a_weight_on_anything_else_is_refused(network):
    with pytest.raises(ValueError, match="bought_outside"):
        import_weights(network, {"static": {}}, "DE")
    with pytest.raises(ValueError, match="country"):
        import_weights(network, WEIGHTS, None)


@pytest.mark.parametrize("netting", ["gross", "net_carrier"])
def test_the_objective_reads_back_as_the_measure(netting):
    """Held to its optimal capacities, Germany still needs the line in the windless hour."""
    n = solved_two_countries()
    n.optimize.fix_optimal_capacities()
    n.optimize.create_model()
    weights = {"imports": {"AC": 1}}
    feature = f"imports_AC_{netting}"
    n.model.objective = build_import_objective(n, weights, f"min-{feature}", "DE", 1)
    status, condition = n.optimize.solve_model(solver_name="highs")
    assert (status, condition) == ("ok", "optimal")

    measured = import_contributions(n, weights, feature, "DE")
    assert measured.index.to_list() == [("Line", "DE0 0-FR0 0")]
    assert measured.sum() == pytest.approx(n.objective)
    assert n.objective > 0
