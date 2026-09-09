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
    The power injected into the electricity buses, per component port and snapshot.

    `n.statistics.energy_balance` signs the ports for us: a one-port component injects
    its dispatch and a branch injects whatever it does not withdraw, so the two ports
    of a lossy connector differ by its losses. A connector between two electricity
    buses appears once per port, which is what tells a cross-border one apart, see
    `trade_matrix`. Negative values are withdrawals.

    The statistics accessor rounds to `params.statistics.round`, five decimals by
    default, which is applied per snapshot and would accumulate over the hours summed
    here: a small flow came out a tenth beside itself. `SNAPSHOT_DECIMALS` leaves the
    values as the solver wrote them. The other two options are pinned for the same
    reason, so that what a caller set globally cannot change what is measured.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    pd.DataFrame
        Snapshots by a ("component", "name", "country") column index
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
    Calculate the CO2 emitted while generating electricity, per country and snapshot.

    A link that emits is charged to electricity in proportion to the energy it delivers
    to an electricity bus, the usual energy allocation for cogeneration: a gas CHP is
    split over power and heat, a gas boiler drops out and a plain turbine counts whole.
    Ports on a CO2 bus stay out of the split, so what a plant captures neither dilutes
    nor is charged to its output. Direct air capture delivers no energy at all and is
    therefore left out of the power sector, with the country's own emissions.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    pd.DataFrame
        Snapshots by country, in tCO2 per hour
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
    Split the injections into what a country generates and what it imports.

    A connector is cross-border when its electricity ports sit in more than one
    country; everything else supplies the country it stands in. Imports are read off
    the receiving port, so the losses on the way stay with the exporter.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    injections : pd.DataFrame
        Injections into the electricity buses, see `port_injections`

    Returns
    -------
    tuple[list[str], pd.DataFrame, np.ndarray]
        Countries, generation as snapshots by country, and imports as an array of
        snapshots by importing by exporting country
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
    Solve for the CO2 intensity of the electricity each country consumes.

    Average participation: a country hands on a single mix, so what a neighbour buys
    carries the intensity of everything that flowed in, the country's own generation
    and its own imports alike. The intensities are therefore the solution of a linear
    system per snapshot rather than a quantity to be read off, and that is what settles
    transit: power reaching a country over a neighbour keeps the intensity of wherever
    it was generated.

    Parameters
    ----------
    generation : pd.DataFrame
        Domestic generation, snapshots by country
    imports : np.ndarray
        Imports, snapshots by importing by exporting country
    emissions : pd.DataFrame
        Emissions of the domestic generation, snapshots by country

    Returns
    -------
    pd.DataFrame
        Snapshots by country, in tCO2 per MWh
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
    Calculate the CO2 of electricity generation, before and after trade, per country.

    Scope 1 of a country's power sector is what it burns for electricity itself, scope
    2 of its electricity is what was emitted elsewhere for the electricity it buys.
    Netting off what it sold on leaves the consumption based figure, which adds up to
    the same total over the whole network as generation does.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    pd.DataFrame
        Countries by "generated", "imported", "exported" and "consumed", in tCO2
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
    Measure the CO2 a country puts into the atmosphere itself, its scope 1.

    The counterpart of the `co2_emissions` objective. Networks without an atmosphere
    bus, electricity only ones, yield nothing: their emissions are an attribute of the
    generator carriers rather than a flow.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Emissions per country, per feature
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
    Measure the CO2 of the power sector, before and after trade, per country.

    Splits the power sector off the emissions of a country and follows it across the
    border, see `traded_emissions`: what a country buys is scope 2 of its
    electricity, and netting it against what it sold on leaves the consumption based
    figure. Yields nothing on a network without an atmosphere bus, as `co2_features`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Emissions per country, per feature
    """
    if "co2" not in n.buses.carrier.values:
        return {}

    traded = traded_emissions(n)

    return {
        f"co2_electricity_{quantity}": traded[quantity] for quantity in traded.columns
    }
