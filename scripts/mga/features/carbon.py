# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What the country emits, as an expression of the model and as a measurement of it.

Scope 1 is what the assets of the country put into the atmosphere. The electricity
figures are consumption based instead: the CO2 carried along with traded
electricity is followed through the trade between the national pools, so that a
country importing its power carries the emissions of whoever generated it.
"""

import numpy as np
import pandas as pd
import pypsa

from scripts.regional.buses import electricity_buses, electricity_carriers
from scripts.regional.components import country_grouper

# More decimals than a float carries, which leaves the statistics unrounded
SNAPSHOT_DECIMALS: int = 15

UNITS: dict[str, str] = {
    "co2_emissions": "t/a",
    "co2_electricity_generated": "t/a",
    "co2_electricity_imported": "t/a",
    "co2_electricity_exported": "t/a",
    "co2_electricity_consumed": "t/a",
}
"""The unit every feature of the family is measured in, see `co2_features` and
`co2_electricity_features`."""

OBJECTIVES: tuple[str, ...] = ("co2_emissions", "co2_emissions_total")
"""The objectives built from the emission expression of the network rather than
from carrier weights, see `build_co2_expression` and `set_mga_objective`. The
total one measures the whole network, the other the country alone."""


def port_injections(n: pypsa.Network) -> pd.DataFrame:
    """
    The power injected into the electricity buses per component port and snapshot,
    signed by `n.statistics.energy_balance`, withdrawals negative; a connector between
    two electricity buses appears once per port, see `trade_matrix`. Read unrounded,
    `SNAPSHOT_DECIMALS`, the rounding per snapshot accumulating over the hours summed
    here.
    """
    balance = n.statistics.energy_balance(
        bus_carrier=electricity_carriers(n),
        groupby=["name", "bus"],
        groupby_time=False,
        round=SNAPSHOT_DECIMALS,
        drop_zero=False,
        nice_names=False,
    ).fillna(0.0)

    ports = balance.index
    balance.index = pd.MultiIndex.from_arrays(
        [
            ports.get_level_values("component"),
            ports.get_level_values("name"),
            ports.get_level_values("bus").map(n.buses["country"]),
        ],
        names=["component", "name", "country"],
    )

    return balance.T


def electricity_emissions(n: pypsa.Network) -> pd.DataFrame:
    """
    The CO2 emitted while generating electricity, per country and snapshot: an emitting
    link is charged to electricity in proportion to the energy it delivers to an
    electricity bus, the usual allocation for cogeneration, ports on a CO2 bus staying
    out of the split; direct air capture delivers no energy and is left out.
    """
    atmosphere = n.buses.index[n.buses["carrier"] == "co2"]
    carbon = n.buses.index[n.buses["carrier"].str.startswith("co2")]
    electricity = electricity_buses(n)

    ports = sorted(n.components["Link"].ports)
    emitting = n.links.index[
        n.links[[f"bus{port}" for port in ports]].isin(atmosphere).any(axis="columns")
    ]

    zeros = pd.DataFrame(0.0, index=n.snapshots, columns=emitting)
    emitted, to_electricity, to_energy = zeros.copy(), zeros.copy(), zeros.copy()
    for port in ports:
        bus = n.links.loc[emitting, f"bus{port}"]
        injection = -n.links_t[f"p{port}"][emitting]
        output = injection.clip(lower=0)

        emitted += injection.mul(bus.isin(atmosphere), axis="columns")
        to_electricity += output.mul(bus.isin(electricity), axis="columns")
        to_energy += output.mul(~bus.isin(carbon), axis="columns")

    share = (to_electricity / to_energy).fillna(0.0)

    return (emitted * share).T.groupby(country_grouper(n, "Link")).sum().T


def trade_matrix(
    n: pypsa.Network, injections: pd.DataFrame
) -> tuple[list[str], pd.DataFrame, np.ndarray]:
    """
    Split the injections into what a country generates and what it imports, per
    snapshot: a connector is cross-border when its electricity ports sit in more than
    one country, and imports are read off the receiving port so that the losses stay
    with the exporter. Returns the countries, the generation per country and the imports
    per importing by exporting country.
    """
    countries = sorted(injections.columns.get_level_values("country").unique())
    position = {country: i for i, country in enumerate(countries)}

    # The ports of one asset in one country net out first, so that the losses of the
    # distribution grid are a withdrawal rather than a second, negative injection
    net = injections.T.groupby(level=["component", "name", "country"], sort=False).sum()
    sides = net.index.droplevel("country")
    crossing = sides[sides.duplicated()].unique()

    generation = (
        net[~sides.isin(crossing)]
        .clip(lower=0)
        .groupby(level="country")
        .sum()
        .T.reindex(columns=countries, fill_value=0.0)
    )

    imports = np.zeros((len(n.snapshots), len(countries), len(countries)))
    for key, connector in net[sides.isin(crossing)].groupby(
        level=["component", "name"]
    ):
        exporters = connector.index.get_level_values("country")
        if len(exporters) != 2:
            raise NotImplementedError(
                f"{key} connects the electricity of {sorted(exporters)} rather than "
                "of two countries."
            )
        for side, other in ((0, 1), (1, 0)):
            imports[:, position[exporters[side]], position[exporters[other]]] += (
                connector.iloc[side].clip(lower=0).to_numpy()
            )

    return countries, generation, imports


def consumption_intensity(
    generation: pd.DataFrame, imports: np.ndarray, emissions: pd.DataFrame
) -> pd.DataFrame:
    """
    The CO2 intensity of the electricity each country consumes, in t per MWh: average
    participation, a country handing on one mix of its own generation and its imports,
    so the intensities solve a linear system per snapshot and power reaching a country
    over a neighbour keeps the intensity of wherever it was generated. A country without
    inflow in an hour has none.
    """
    inflow = generation.to_numpy() + imports.sum(axis=2)

    # A country without any inflow in an hour consumes nothing and has no intensity,
    # its row would otherwise be empty and the system singular
    idle = inflow == 0
    lhs = -imports.copy()
    diagonal = np.arange(generation.shape[1])
    lhs[:, diagonal, diagonal] = np.where(idle, 1.0, inflow)

    rhs = emissions.reindex(columns=generation.columns, fill_value=0.0).to_numpy()

    # numpy reads a two dimensional right hand side as a matrix, not as one vector
    # per snapshot, so the stack of vectors is spelled out
    solution = np.linalg.solve(lhs, np.where(idle, 0.0, rhs)[..., np.newaxis])

    return pd.DataFrame(
        solution[..., 0], index=generation.index, columns=generation.columns
    )


def traded_emissions(n: pypsa.Network) -> pd.DataFrame:
    """
    The CO2 of electricity generation before and after trade per country, in t: what it
    burns for electricity itself, what was emitted elsewhere for what it buys, what it
    sold on, and the consumption based figure netting the three, which adds up over the
    network to what was generated.
    """
    injections = port_injections(n)
    emissions = electricity_emissions(n)
    countries, generation, imports = trade_matrix(n, injections)
    intensity = consumption_intensity(generation, imports, emissions)

    weighting = n.snapshot_weightings["objective"].to_numpy()
    # Every flow leaves its exporter carrying that exporter's intensity
    traded = imports * intensity.to_numpy()[:, np.newaxis, :] * weighting[:, None, None]

    traded_emissions = pd.DataFrame(
        {
            "generated": emissions.reindex(columns=countries, fill_value=0.0)
            .mul(weighting, axis="index")
            .sum(),
            "imported": pd.Series(traded.sum(axis=(0, 2)), index=countries),
            "exported": pd.Series(traded.sum(axis=(0, 1)), index=countries),
        }
    ).rename_axis("country")
    traded_emissions["consumed"] = (
        traded_emissions["generated"]
        + traded_emissions["imported"]
        - traded_emissions["exported"]
    )

    return traded_emissions


def co2_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    The CO2 a country puts into the atmosphere itself, its scope 1, the counterpart of
    the `co2_emissions` objective; nothing on a network without an atmosphere bus.
    """
    if "co2" not in n.buses.carrier.values:
        return {}

    emissions = n.statistics.energy_balance(
        components=["Link"],
        bus_carrier="co2",
        groupby=country_grouper,
        aggregate_across_components=True,
    )

    return {"co2_emissions": emissions}


def co2_electricity_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    The CO2 of the power sector before and after trade per country, see
    `traded_emissions`; nothing on a network without an atmosphere bus.
    """
    if "co2" not in n.buses.carrier.values:
        return {}

    traded = traded_emissions(n)

    return {
        f"co2_electricity_{quantity}": traded[quantity] for quantity in traded.columns
    }
