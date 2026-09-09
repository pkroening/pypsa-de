# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Tests for scripts/prepare_sector_network_regional.py, one commodity chain per country.
"""

import pandas as pd
import pypsa
import pytest

from scripts.prepare_sector_network_regional import regionalise_eu_buses
from scripts.regional.components import country_grouper


def pool(producer: bool = True) -> pypsa.Network:
    """
    An EU-wide oil pool, refined from a primary supply, with a boiler drawing on it in
    each of two countries and, if asked, German Fischer-Tropsch delivering into it.
    """
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2030-01-01", periods=2, freq="h"))
    n.add("Carrier", ["AC", "heat", "oil", "oil primary", "co2", "H2"])
    n.add(
        "Bus",
        ["DE0 0", "FR0 0"],
        carrier="AC",
        country=["DE", "FR"],
        location=["DE0 0", "FR0 0"],
    )
    n.add(
        "Bus",
        ["DE0 0 heat", "FR0 0 heat"],
        carrier="heat",
        country=["DE", "FR"],
        location=["DE0 0", "FR0 0"],
    )
    n.add("Bus", "DE0 0 H2", carrier="H2", country="DE", location="DE0 0")
    n.add(
        "Bus",
        ["EU oil", "EU oil primary"],
        carrier=["oil", "oil primary"],
        country="",
        location="EU",
    )
    n.add("Bus", "co2 atmosphere", carrier="co2", country="", location="EU")
    n.add(
        "Generator",
        "EU oil primary",
        bus="EU oil primary",
        carrier="oil primary",
        p_nom=1e6,
        marginal_cost=50.0,
    )
    n.add(
        "Link",
        "EU oil refining",
        bus0="EU oil primary",
        bus1="EU oil",
        bus2="co2 atmosphere",
        carrier="oil",
        efficiency2=0.01,
        p_nom=1e6,
    )
    n.add("Store", "EU oil Store", bus="EU oil", carrier="oil", e_nom_extendable=True)
    n.add(
        "Link",
        ["DE0 0 oil boiler", "FR0 0 oil boiler"],
        bus0="EU oil",
        bus1=["DE0 0 heat", "FR0 0 heat"],
        bus2="co2 atmosphere",
        carrier="oil boiler",
        efficiency=0.9,
        efficiency2=0.26,
        p_nom_extendable=True,
        capital_cost=10.0,
    )
    if producer:
        n.add(
            "Link",
            "DE0 0 Fischer-Tropsch",
            bus0="DE0 0 H2",
            bus1="EU oil",
            bus2="co2 atmosphere",
            carrier="Fischer-Tropsch",
            efficiency=0.7,
            efficiency2=-0.26,
            p_nom_extendable=True,
            capital_cost=100.0,
        )

    return n


def assert_every_country_holds_its_chain(n: pypsa.Network) -> None:
    for country in ("DE", "FR"):
        assert n.buses.loc[f"{country} oil", ["country", "location"]].to_list() == [
            country,
            country,
        ]
        assert n.buses.at[f"{country} oil primary", "country"] == country
        assert n.generators.at[f"{country} oil primary", "bus"] == (
            f"{country} oil primary"
        )
        assert n.links.loc[f"{country} oil refining", ["bus0", "bus1"]].to_list() == [
            f"{country} oil primary",
            f"{country} oil",
        ]
        assert n.stores.at[f"{country} oil Store", "bus"] == f"{country} oil"
        assert n.links.at[f"{country}0 0 oil boiler", "bus0"] == f"{country} oil"

    assert "EU oil primary" not in n.buses.index
    assert "EU oil primary" not in n.generators.index
    assert "EU oil refining" not in n.links.index
    assert "EU oil Store" not in n.stores.index

    costly = n.links.index[n.links["capital_cost"] > 0]
    assert (country_grouper(n, "Link")[costly] != "").all()


def test_a_traded_commodity_keeps_the_pool_behind_a_layer_of_production():
    n = pool()
    regionalise_eu_buses(n)

    assert_every_country_holds_its_chain(n)
    assert n.buses.at["EU oil", "country"] == ""
    assert n.buses.at["EU renewable oil", "carrier"] == "renewable oil"
    # What a country makes lands on its own layer and is sold from there
    assert n.links.at["DE0 0 Fischer-Tropsch", "bus1"] == "DE renewable oil"
    for country in ("DE", "FR"):
        assert n.links.loc[
            f"{country} renewable oil -> EU oil", ["bus0", "bus1"]
        ].to_list() == [f"{country} renewable oil", "EU oil"]
        assert n.links.loc[
            f"EU renewable oil -> {country} oil", ["bus0", "bus1"]
        ].to_list() == ["EU renewable oil", f"{country} oil"]
        assert n.links.at[f"{country} renewable oil -> {country} oil", "bus1"] == (
            f"{country} oil"
        )
    assert n.links.loc["EU oil -> EU renewable oil", ["bus0", "bus1"]].to_list() == [
        "EU oil",
        "EU renewable oil",
    ]


def test_an_unsplit_commodity_is_traded_off_the_national_bus():
    n = pool()
    regionalise_eu_buses(n, unsplit=["oil"])

    assert_every_country_holds_its_chain(n)
    assert "EU renewable oil" not in n.buses.index
    assert n.links.at["DE0 0 Fischer-Tropsch", "bus1"] == "DE oil"
    for country in ("DE", "FR"):
        assert n.links.at[f"EU oil -> {country} oil", "bus1"] == f"{country} oil"
        assert n.links.at[f"{country} oil -> EU oil", "bus0"] == f"{country} oil"


def test_a_pool_nobody_delivers_into_is_dropped():
    n = pool(producer=False)
    regionalise_eu_buses(n)

    assert_every_country_holds_its_chain(n)
    assert "EU oil" not in n.buses.index
    assert not n.links.index.str.contains("->").any()


def test_a_link_stranded_on_a_dropped_pool_is_refused():
    n = pool(producer=False)
    n.add("Link", "EU oil venting", bus0="EU oil", bus1="co2 atmosphere", p_nom=1.0)

    with pytest.raises(ValueError, match="EU oil venting"):
        regionalise_eu_buses(n)


def test_a_cost_bearing_asset_without_a_country_is_refused():
    n = pool()
    n.add(
        "Generator",
        "EU air",
        bus="co2 atmosphere",
        carrier="co2",
        p_nom=1.0,
        marginal_cost=1.0,
    )

    with pytest.raises(ValueError, match="EU air"):
        regionalise_eu_buses(n)
