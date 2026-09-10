# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Concats pypsa networks of single investment periods to one network.
"""

import logging

import numpy as np
import pandas as pd
import pypsa
from pypsa.common import expand_series

from scripts._helpers import (
    configure_logging,
    sanitize_custom_columns,
    set_scenario_config,
    update_config_from_wildcards,
)
from scripts.add_brownfield import adjust_renewable_profiles
from scripts.add_electricity import sanitize_carriers
from scripts.add_existing_baseyear import add_build_year_to_new_assets

logger = logging.getLogger(__name__)

# properties which belong to the period they were read for rather than to the asset carrying them
PERIODIC = ["marginal_cost", "efficiency2"]

# carriers whose stores accumulate over the whole horizon rather than within a period
ACCUMULATING = ["co2", "co2 sequestered"]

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

    Vintages of a line run in parallel on the same reactance, so the cycle
    constraints of a period give each of them the same flow and the smallest one
    caps them all. An expanded grid therefore trades its AC physics for DC links it
    can vintage, while a grid that is not expanded needs none and keeps its lines.

    A DC link built by the year is the corridor's vintage of the year, a
    transmission project among them, which `add_build_year_to_new_assets` would
    otherwise leave out for the build year it carries. A project not built yet
    arrives at its capacity, and the periods after it expand it.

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
            p_nom_max=n.lines.s_nom_max,
            # the N-1 security margin of a line becomes the rating of the link
            p_max_pu=n.lines.s_max_pu,
            p_min_pu=-n.lines.s_max_pu,
            # Assumption: DC Link losses are assumed to be 3% per 1000km
            efficiency=1 - 0.03 * n.lines.length / 1000,
            marginal_cost=0,
            carrier="DC",
            length=n.lines.length,
            capital_cost=n.lines.capital_cost,
        )
        n.remove("Line", n.lines.index)

        dc = n.links[n.links.carrier == "DC"]
        vintage = dc.index[dc.build_year <= year]
        n.links.loc[vintage, "lifetime"] = 100
        n.links.loc[vintage, "build_year"] = 0
        n.links.loc[dc.index.difference(vintage), "p_nom_extendable"] = False
        if year > min(years):
            # a later vintage starts empty and may add what the corridor may grow by;
            # `add_transmission_extension_limit` holds the vintages together to it
            n.links.loc[vintage, "p_nom_max"] -= n.links.loc[vintage, "p_nom"]
            n.links.loc[vintage, ["p_nom", "p_nom_min"]] = 0


def concat_networks(
    years: list[int],
    network_paths: list[str],
    social_discountrate: float,
    profiles: object,
    profile_params: dict,
    end_year: int | None = None,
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
    profiles : object
        Input files holding one renewable profile per technology and turbine year
    profile_params : dict
        `snapshots`, `drop_leap_day` and `carriers`, as `adjust_renewable_profiles`
        reads them
    end_year : int | None
        Year the pathway ends in, which the last period stands for the years up to;
        without one it stands for as many years as the period before it

    Returns
    -------
    pypsa.Network
        Network for the whole planning horizon
    """
    logger.info(
        f"Concat networks of investment period {years} with social discount rate of {social_discountrate:.2%}"
    )
    n = pypsa.Network()

    # the years a period stands for, the last one up to `end_year`
    period_years = pd.Series(years, index=years).diff().shift(-1)
    if end_year is not None:
        if end_year <= years[-1]:
            raise ValueError(f"The pathway ends in {end_year}, before {years[-1]}.")
        period_years.iloc[-1] = end_year - years[-1]
    period_years = period_years.ffill()

    periodic: dict[tuple[str, str], dict[int, pd.Series]] = {}
    previous_year = None
    for year, network_path in zip(years, network_paths):
        network = pypsa.Network(network_path)
        if year != years[0]:
            # the vintage a period builds runs on the turbine of its own year, which
            # only `add_brownfield` reads and a perfect run does not pass through. The
            # base year keeps the earliest one, which `add_electricity` gave it
            adjust_renewable_profiles(network, profiles, profile_params, year)

        # a grid that is expanded trades its lines for links below, so the rating a
        # period gives them is read off while they are still lines
        periodic.setdefault(("Line", "s_max_pu"), {})[year] = network.lines.s_max_pu
        adjust_electricity_grid(network, year, years)

        # a potential is the one of a year while `e_sum_max` and `e_sum_min` limit
        # the whole horizon, so every period carries a generator of its own
        generators = network.generators
        limited = (generators.e_sum_max < np.inf) | (generators.e_sum_min > -np.inf)
        generators.loc[limited, "lifetime"] = period_years[year]

        # a stock is the one of a year, an EV fleet and a waste heap among them, so
        # every period carries a store of its own unless it accumulates over them
        stores = network.stores
        stocked = ~stores.e_nom_extendable & ~stores.carrier.isin(ACCUMULATING)
        stores.loc[stocked, "lifetime"] = period_years[year]

        add_build_year_to_new_assets(network, year)

        # static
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
            for attr in component.static.columns.intersection(PERIODIC):
                periodic.setdefault((component.name, attr), {})[year] = (
                    component.static[attr]
                )

            missing = component.static.index.difference(
                n.components[component.name].static.index
            )
            if missing.empty:
                continue

            n.add(component.name, missing, **component.static.loc[missing])

        # dynamic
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

        # global constraints
        constraints = network.global_constraints.rename(
            index=lambda name: f"{name}-{year}"
        )
        if not constraints.empty:
            constraints["investment_period"] = year
            # an operational limit counts the dispatch of a period once per year it
            # stands for, so the potential of a year it is limited against does too
            operational = constraints.type == "operational_limit"
            constraints.loc[operational, "constant"] *= period_years[year]
            n.add("GlobalConstraint", constraints.index, **constraints)

        previous_year = year

    # only the base year contributes an asset every period shares, so one it switched
    # off because it is not built yet would never enter the pathway. Whether it runs in
    # a period is `get_active_assets`' to say, which holds it out until its build year
    for component in n.components:
        static = component.static
        if not {"active", "build_year"}.issubset(static.columns):
            continue
        planned = ~static.active & (static.build_year > years[0])
        if planned.any():
            logger.info(
                f"{planned.sum()} {component.name}s are built over the horizon rather "
                f"than in {years[0]} and enter the pathway with their build year"
            )
            static.loc[planned, "active"] = True

    # an asset every period shares keeps the static of the first one, so what changes
    # between the horizons is written as the profile the periods make of it
    period_of = n.snapshots.get_level_values("period")
    for (name, attr), by_year in periodic.items():
        values = pd.DataFrame(by_year).T.sort_index().ffill().bfill()
        changing = values.columns[values.nunique() > 1]
        if changing.empty:
            continue

        logger.info(f"{name}.{attr} varies over the horizon for {len(changing)} assets")
        profile = values.loc[period_of, changing].set_axis(n.snapshots)
        dynamic = n.components[name].dynamic
        dynamic[attr] = pd.concat(
            [dynamic[attr].drop(columns=changing, errors="ignore"), profile], axis=1
        )

    n.investment_periods = years
    n.investment_period_weightings["years"] = period_years
    n.investment_period_weightings["objective"] = get_investment_weighting(
        n.investment_period_weightings["years"], social_discountrate
    )

    # every load is time varying now
    n.loads["p_set"] = 0
    n.loads_t.p_set = n.loads_t.p_set.fillna(0)

    return n


def adjust_stores(n: pypsa.Network) -> None:
    """
    Sort the stores into the ones cycling, accumulating and restarting per period.

    A store cycles over a period rather than over the whole horizon, unless its
    carrier accumulates across the periods or it holds a budget of a year, which it
    is given again at the start of every period.

    Parameters
    ----------
    n : pypsa.Network
        Network to adjust

    Returns
    -------
    None
        Modifies network in place
    """
    # a stock a vintage gives its own period is spent there, while one whose vintages
    # outlive their period fills against the potential of a year and starts over
    per_period = ["co2 sequestered"]

    n.stores["e_cyclic_per_period"] = n.stores.e_cyclic & ~n.stores.carrier.isin(
        ACCUMULATING
    )
    n.stores["e_cyclic"] = False
    n.stores["e_initial_per_period"] = n.stores.carrier.isin(per_period)


def apply_phase_outs(
    n: pypsa.Network, phase_outs: list[dict], horizons: list[int]
) -> None:
    """
    Cap conventional asset lifetimes to enforce national policy phase-outs.

    For each phase-out rule, assets of the listed carriers located in the listed
    countries that would otherwise operate beyond the phase-out year have their
    lifetime shortened so they retire by that year. Assets retired before the
    first planning horizon are removed. Applies to both generators
    (electricity-only) and links (sector-coupled).
    """

    def cap_lifetimes(static: pd.DataFrame, bus: str) -> None:
        for rule in phase_outs:
            country = static[bus].str[:2]
            in_scope = static.carrier.isin(rule["carriers"]) & country.isin(
                rule["countries"]
            )
            retires_late = static.build_year + static.lifetime > rule["year"]
            assets = static.index[in_scope & retires_late]
            static.loc[assets, "lifetime"] = (
                rule["year"] - static.loc[assets, "build_year"]
            ).astype(float)

    cap_lifetimes(n.generators, "bus")
    cap_lifetimes(n.links, "bus1")

    for component, static in [("Generator", n.generators), ("Link", n.links)]:
        retired = static.index[static.build_year + static.lifetime < horizons[0]]
        if not retired.empty:
            logger.info(f"Removing {len(retired)} {component}s retired by a phase-out")
            n.remove(component, retired)


def update_heat_pump_efficiency(n: pypsa.Network, years: list[int]) -> None:
    """
    Give every heat pump the COP of the period it runs in.

    The COP improvements come from a forward temperature reduction.

    Parameters
    ----------
    n : pypsa.Network
        The concatenated network.
    years : list[int]
        List of planning horizon years.

    Returns
    -------
    None
        Modifies network in place
    """

    efficiency = n.links_t.efficiency
    heat_pumps = n.links.index[n.links.index.str.contains("heat pump")]

    for year in years:
        # a heat pump of any vintage runs on the COP of the one built in the period
        of_the_period = heat_pumps.str.replace(r"-\d{4}$", f"-{year}", regex=True)
        built = of_the_period.isin(efficiency.columns)

        efficiency.loc[year, heat_pumps[built]] = efficiency.loc[
            year, of_the_period[built]
        ].values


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

    years = snakemake.config["scenario"]["planning_horizons"]
    social_discountrate = snakemake.params.costs["social_discountrate"]

    # concat prepared networks of planning horizon to single network
    network_paths = [snakemake.input.brownfield_network] + [
        snakemake.input[f"network_{year}"] for year in years[1:]
    ]
    n = concat_networks(
        years,
        network_paths,
        social_discountrate,
        snakemake.input,
        {
            "snapshots": snakemake.params.snapshots,
            "drop_leap_day": snakemake.params.drop_leap_day,
            "carriers": snakemake.params.carriers,
        },
        end_year=snakemake.params.end_year,
    )

    # adjust stores to multi period investment
    adjust_stores(n)

    apply_phase_outs(n, snakemake.params.phase_outs, years)

    # update heat pump efficiency
    update_heat_pump_efficiency(n=n, years=years)

    # update meta
    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))

    # export network
    sanitize_custom_columns(n)
    sanitize_carriers(n, snakemake.config)
    n.export_to_netcdf(snakemake.output[0])
