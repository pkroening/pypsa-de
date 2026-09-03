# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Concats pypsa networks of single investment periods to one network.
"""

import logging

import pandas as pd
import pypsa
from pypsa.common import expand_series

from scripts._helpers import (
    configure_logging,
    sanitize_custom_columns,
    set_scenario_config,
    update_config_from_wildcards,
)
from scripts.add_electricity import sanitize_carriers
from scripts.add_existing_baseyear import add_build_year_to_new_assets

logger = logging.getLogger(__name__)

logger.warning(
    "Running perfect foresight is not properly tested and may not work as expected. "
    "Use at your own risk!"
)


def get_social_discount(t: int, r: float = 0.01) -> float:
    """
    Calculate social discount for given time and rate.

    Parameters
    ----------
    t : int
        Time period in years
    r : float, default 0.01
        Social discount rate per unit

    Returns
    -------
    float
        Social discount factor
    """
    return 1 / (1 + r) ** t


def get_investment_weighting(time_weighting: pd.Series, r: float = 0.01) -> pd.Series:
    """
    Define cost weighting for investment periods.

    Parameters
    ----------
    time_weighting : pd.Series
        Time weightings for each period
    r : float, default 0.01
        Social discount rate per unit

    Returns
    -------
    pd.Series
        Cost weightings for each investment period
    """
    end = time_weighting.cumsum()
    start = end.shift().fillna(0)
    return pd.Series(
        [
            sum(get_social_discount(t, r) for t in range(int(first), int(last)))
            for first, last in zip(start, end)
        ],
        index=time_weighting.index,
    )


def adjust_electricity_grid(n: pypsa.Network, year: int, years: list[int]) -> None:
    """
    Adjust electricity grid for multi-decade optimization.
    A grid that is not expanded keeps its AC physics

    Parameters
    ----------
    n : pypsa.Network
        Network to adjust
    year : int
        Year in which optimized assets are built
    years : list[int]
        List of investment periods

    Returns
    -------
    None
        Modifies network in place
    """
    n.lines["carrier"] = "AC"
    if n.lines.s_nom_extendable.any():
        logger.info(
            "Convert AC lines to DC links to perform multi-decade optimisation."
        )

        n.add(
            "Link",
            n.lines.index,
            bus0=n.lines.bus0,
            bus1=n.lines.bus1,
            p_nom_extendable=True,
            p_nom=n.lines.s_nom,
            p_nom_min=n.lines.s_nom,
            p_min_pu=-1,
            # Assumption: DC Link losses are assumed to be 3% per 1000km
            efficiency=1 - 0.03 * n.lines.length / 1000,
            marginal_cost=0,
            carrier="DC",
            length=n.lines.length,
            capital_cost=n.lines.capital_cost,
        )
        n.remove("Line", n.lines.index)

        dc_i = n.links.index[n.links.carrier == "DC"]
        n.links.loc[dc_i, "lifetime"] = 100
        if year > min(years):
            n.links.loc[dc_i, ["p_nom", "p_nom_min"]] = 0


# --------------------------------------------------------------------
def concat_networks(
    years: list[int], network_paths: list[str], social_discountrate: float
) -> pypsa.Network:
    """
    Concat given pypsa networks and add build years.

    Parameters
    ----------
    years : list[int]
        List of years representing investment periods
    network_paths : list[str]
        List of paths to network files for each investment period
    social_discountrate : float
        Social discount rate per unit

    Returns
    -------
    pypsa.Network
        Network for the whole planning horizon
    """
    n = pypsa.Network()

    previous_year = None
    for year, network_path in zip(years, network_paths):
        network = pypsa.Network(network_path)
        adjust_electricity_grid(network, year, years)
        add_build_year_to_new_assets(network, year)

        # static ----------------------------------
        for component in network.components[
            [
                "Bus",
                "Carrier",
                "Generator",
                "Link",
                "Store",
                "Load",
                "Line",
                "StorageUnit",
            ]
        ]:
            missing = component.static.index.difference(
                n.components[component.name].static.index
            )
            if missing.empty:
                continue

            n.add(component.name, missing, **component.static.loc[missing])

        # time variant --------------------------------------------------
        network_sns = pd.MultiIndex.from_product([[year], network.snapshots])
        snapshots = n.snapshots.drop("now", errors="ignore").union(network_sns)
        n.set_snapshots(snapshots)

        for component in network.components:
            dynamic = n.components[component.name].dynamic
            for k, df in component.dynamic.items():
                # the profile of a year is the one its assets keep in every period
                df_year = df.reindex(snapshots, level=1)
                loads_p_set = component.name == "Load" and k == "p_set"
                if df_year.empty and not loads_p_set:
                    continue

                if loads_p_set:
                    # loads carrying their demand statically become time varying ones
                    p_set = network.loads.p_set[network.loads.p_set != 0]
                    df_year = pd.concat(
                        [
                            df_year.reindex(network_sns),
                            expand_series(p_set, network_sns).T,
                        ],
                        axis=1,
                    )
                    columns = dynamic[k].columns.union(df_year.columns).unique()
                    dynamic[k] = dynamic[k].reindex(columns=columns)
                    dynamic[k].loc[df_year.index, df_year.columns] = df_year
                else:
                    # assets of an earlier period carry their profile over
                    if previous_year is not None:
                        dynamic[k].loc[(year,)] = (
                            dynamic[k].loc[(previous_year,)].values
                        )

                    new_assets = df_year.columns.difference(dynamic[k].columns)
                    dynamic[k] = pd.concat([dynamic[k], df_year[new_assets]], axis=1)

        n.snapshot_weightings.loc[year, :] = network.snapshot_weightings.values

        # global constraints ------------------------------------------
        constraints = network.global_constraints.rename(
            index=lambda name: f"{name}-{year}"
        )
        if not constraints.empty:
            constraints["investment_period"] = year
            n.add("GlobalConstraint", constraints.index, **constraints)

        previous_year = year

    # the last period is weighted as the one before it
    n.investment_periods = years
    n.investment_period_weightings["years"] = (
        n.investment_periods.to_series().diff().shift(-1).ffill()
    )
    n.investment_period_weightings["objective"] = get_investment_weighting(
        n.investment_period_weightings["years"], social_discountrate
    )

    # every load is time varying now
    n.loads["p_set"] = 0
    n.loads_t.p_set = n.loads_t.p_set.fillna(0)

    return n


def adjust_stores(n: pypsa.Network) -> None:
    """
    Adjust store behavior for multi-year optimization.

    Ensures stores behave cyclically over one year and not whole modeling horizon.
    Sets appropriate flags for different types of stores.

    Parameters
    ----------
    n : pypsa.Network
        Network to adjust

    Returns
    -------
    pypsa.Network
        Network with adjusted store settings
    """
    # cyclic constraint
    cyclic_i = n.stores[n.stores.e_cyclic].index
    n.stores.loc[cyclic_i, "e_cyclic_per_period"] = True
    n.stores.loc[cyclic_i, "e_cyclic"] = False
    # non cyclic store assumptions
    non_cyclic_store = [
        "co2",
        "co2 stored",
        "co2 sequestered",
        "solid biomass",
        "biogas",
        "EV battery",
    ]
    non_cyclic_i = n.stores[n.stores.carrier.isin(non_cyclic_store)].index
    n.stores.loc[non_cyclic_i, "e_cyclic_per_period"] = False
    n.stores.loc[non_cyclic_i, "e_cyclic"] = False
    # e_initial at beginning of each investment period, the potentials they are
    # limited against are the ones of a year, see `add_co2_sequestration_limit`
    e_initial_store = ["solid biomass", "biogas", "co2 stored", "co2 sequestered"]
    e_initial_i = n.stores[n.stores.carrier.isin(e_initial_store)].index
    n.stores.loc[e_initial_i, "e_initial_per_period"] = True


def update_heat_pump_efficiency(n: pypsa.Network, years: list[int]) -> None:
    """
    Update the efficiency of heat pumps from previous years to current year
    (e.g. 2030 heat pumps receive 2040 heat pump COPs in 2030).

    Note: this also updates the efficiency of heat pumps in preceding years for previous years, which should have no effect (e.g. 2040 heat pumps receive 2030 COPs in 2030).

    Parameters
    ----------
    n : pypsa.Network
        The concatenated network.
    years : list[int]
        List of planning horizon years.

    Returns
    -------
    None
        This function updates the efficiency in place and does not return a value.
    """

    # get names of all heat pumps
    heat_pump_idx = n.links.index[n.links.index.str.contains("heat pump")]
    for year in years:
        # for each heat pump type, correct efficiency is the efficiency of that technology built in <year>
        correct_efficiency = n.links_t["efficiency"].loc[
            (year, slice(None)), heat_pump_idx.str[:-4] + str(year)
        ]
        # in <year>, set the efficiency of all heat pumps to the correct efficiency
        n.links_t["efficiency"].loc[(year, slice(None)), heat_pump_idx] = (
            correct_efficiency.values
        )


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "prepare_perfect_foresight",
            configfiles="config/test/config.perfect.yaml",
            clusters="5",
            opts="",
            sector_opts="",
        )
    configure_logging(snakemake)  # pylint: disable=E0606
    set_scenario_config(snakemake)

    update_config_from_wildcards(snakemake.config, snakemake.wildcards)
    # parameters -----------------------------------------------------------
    years = snakemake.config["scenario"]["planning_horizons"]
    social_discountrate = snakemake.params.costs["social_discountrate"]

    logger.info(
        f"Concat networks of investment period {years} with social discount rate of {social_discountrate * 100}%"
    )

    # concat prepared networks of planning horizon to single network ------------
    network_paths = [snakemake.input.brownfield_network] + [
        snakemake.input[f"network_{year}"] for year in years[1:]
    ]
    n = concat_networks(years, network_paths, social_discountrate)

    # adjust stores to multi period investment
    adjust_stores(n)

    # update meta
    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))

    # update heat pump efficiency
    update_heat_pump_efficiency(n=n, years=years)

    # export network
    sanitize_custom_columns(n)
    sanitize_carriers(n, snakemake.config)
    n.export_to_netcdf(snakemake.output[0])
