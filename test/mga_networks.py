# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Toy networks the tests of the mga study share.
"""

import pandas as pd
import pypsa


def two_countries() -> pypsa.Network:
    """
    Germany and France over three hours, each with a load, a gas turbine emitting into
    the atmosphere and extendable wind, joined by a line. German wind drops out in the
    second hour, so the turbine or the neighbour has to cover it.
    """
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2030-01-01", periods=3, freq="h"))
    n.add("Carrier", ["AC", "gas", "co2", "wind", "OCGT", "gas primary"])
    n.add(
        "Bus",
        ["DE0 0", "FR0 0"],
        carrier="AC",
        country=["DE", "FR"],
        location=["DE0 0", "FR0 0"],
    )
    n.add(
        "Bus",
        ["DE gas", "FR gas"],
        carrier="gas",
        country=["DE", "FR"],
        location=["DE", "FR"],
    )
    n.add("Bus", "co2 atmosphere", carrier="co2", country="", location="EU")
    n.add(
        "Store",
        "co2 atmosphere",
        bus="co2 atmosphere",
        carrier="co2",
        e_nom_extendable=True,
        e_min_pu=-1,
    )
    n.add(
        "Load",
        ["DE0 0 load", "FR0 0 load"],
        bus=["DE0 0", "FR0 0"],
        p_set=pd.DataFrame(
            {"DE0 0 load": [100.0, 100.0, 100.0], "FR0 0 load": [50.0, 50.0, 50.0]},
            index=n.snapshots,
        ),
    )
    n.add(
        "Generator",
        ["DE gas primary", "FR gas primary"],
        bus=["DE gas", "FR gas"],
        carrier="gas primary",
        p_nom=1e4,
        marginal_cost=30.0,
    )
    n.add(
        "Link",
        ["DE0 0 OCGT", "FR0 0 OCGT"],
        bus0=["DE gas", "FR gas"],
        bus1=["DE0 0", "FR0 0"],
        bus2="co2 atmosphere",
        carrier="OCGT",
        efficiency=0.4,
        efficiency2=0.2,
        p_nom_extendable=True,
        capital_cost=50.0,
    )
    n.add(
        "Generator",
        ["DE0 0 wind", "FR0 0 wind"],
        bus=["DE0 0", "FR0 0"],
        carrier="wind",
        p_nom_extendable=True,
        capital_cost=20.0,
        p_max_pu=pd.DataFrame(
            {"DE0 0 wind": [0.5, 0.0, 1.0], "FR0 0 wind": [0.2, 0.2, 0.2]},
            index=n.snapshots,
        ),
    )
    n.add(
        "Line",
        "DE0 0-FR0 0",
        bus0="DE0 0",
        bus1="FR0 0",
        carrier="AC",
        s_nom=40.0,
        x=0.1,
        r=0.01,
    )

    return n


def solved_two_countries() -> pypsa.Network:
    """The cost optimum of `two_countries`."""
    n = two_countries()
    n.optimize(solver_name="highs")

    return n


def two_countries_pathway() -> pypsa.Network:
    """
    `two_countries` over 2030 and 2040 at once, the second period discounted by half and
    standing for twice the years. French gas is dearer than German, and French wind
    drops out in the second hour of 2040, so France burns gas in that hour alone.
    """
    n = two_countries()
    hours = n.snapshots
    n.set_snapshots(
        pd.MultiIndex.from_product([[2030, 2040], hours], names=["period", "timestep"])
    )
    n.set_investment_periods([2030, 2040])
    n.investment_period_weightings["objective"] = [1.0, 0.5]
    n.investment_period_weightings["years"] = [5, 10]
    n.generators.at["FR gas primary", "marginal_cost"] = 32.0
    n.generators_t.p_max_pu.at[(2040, hours[1]), "FR0 0 wind"] = 0.0

    return n
