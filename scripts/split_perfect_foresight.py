# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Splits the solved network of a perfect foresight run into its planning horizons.

The postprocessing of the workflow reads one solved network per planning horizon, see
`make_summary`. A perfect foresight run solves all horizons at once, so its result is
sliced back into the networks a myopic pathway would have written: the assets active in
the horizon at the capacities the pathway builds them, over the snapshots of that
horizon alone.
"""

import logging
import re

import numpy as np
import pypsa

from scripts._helpers import (
    configure_logging,
    set_scenario_config,
    update_config_from_wildcards,
)

logger = logging.getLogger(__name__)

MULTIPLIER: str = "mu_"

PERIOD_SUFFIX: re.Pattern = re.compile(r"-\d{4}$")


def flatten_snapshots(n: pypsa.Network) -> None:
    """
    Drop the investment period off the snapshots of a single period network.

    The snapshots keep their order, so the index is relabelled rather than reindexed.

    Parameters
    ----------
    n : pypsa.Network
        Network of one investment period, its snapshots a multi index
    """
    timesteps = n.snapshots.get_level_values("timestep").rename("snapshot")

    n.snapshot_weightings.index = timesteps
    for c in n.components:
        for df in c.dynamic.values():
            df.index = timesteps

    n.investment_period_weightings = n.investment_period_weightings.iloc[:0]


def unweigh_duals(m: pypsa.Network, weighting: float) -> None:
    """
    Take the discount factor of the period off the multipliers of its constraints.

    A perfect foresight run prices a period in the money of the pathway: relaxing a
    limit of one period is worth what it saves over every year that period stands for,
    discounted, which is the weight the objective gives it. Pypsa takes that weight back
    off a nodal price, see `assign_duals`, but leaves the multiplier of a global
    constraint as the solver reports it, so the two are a discount factor apart and a
    horizon reads a shadow price several times the one a myopic run reads.

    Dividing it out leaves what a limit costs in the money of its own period, which is
    what the myopic pathway reports and what the postprocessing reads either under.
    The rows of the pathway itself, the near optimal cost bounds, belong to no period
    and keep their multiplier, see `near_optimal_mu`.

    Parameters
    ----------
    m : pypsa.Network
        Network of one investment period, its foreign periods already dropped
    weighting : float
        Weight the objective gives the period, `investment_period_weightings`
    """
    if "mu" not in m.global_constraints or not weighting:
        return

    of_period = m.global_constraints.investment_period.notna()
    m.global_constraints.loc[of_period, "mu"] /= weighting


def select_period_duals(m: pypsa.Network, period: int) -> None:
    """
    Keep the multipliers a global constraint of this period carries per snapshot.

    Asked for every dual it can assign, see `solving: assign_all_duals`, pypsa writes
    the multiplier of a global constraint that spans the snapshots onto the component
    class as a frame of its own, named after the constraint and spread over every
    constraint there is. Under perfect foresight that name carries the period the
    constraint was written for, see `prepare_perfect_foresight`, so a horizon inherits
    the frames of the periods beside it as well as its own.

    The ones of another period go the way that period's constraints went, and the ones
    that are left are renamed along with the constraints they belong to, so that what a
    horizon carries is named as a myopic one names it.

    Parameters
    ----------
    m : pypsa.Network
        Network of one investment period, its constraints already renamed
    period : int
        Investment period the network holds
    """
    dynamic = m.components["GlobalConstraint"].dynamic
    suffix = f"-{period}"

    for attr in list(dynamic):
        name = attr.removeprefix(MULTIPLIER)
        if PERIOD_SUFFIX.search(name) and not name.endswith(suffix):
            del dynamic[attr]
            continue

        frame = dynamic.pop(attr)
        frame.columns = frame.columns.str.removesuffix(suffix)
        dynamic[MULTIPLIER + name.removesuffix(suffix)] = frame.reindex(
            columns=m.global_constraints.index, fill_value=0.0
        )


def extract_horizon(n: pypsa.Network, period: int) -> pypsa.Network:
    """
    Slice the network of one investment period out of a multi period network.

    A global constraint is named after the period it was written for, see
    `prepare_perfect_foresight`, and that period is the whole of this network now, so
    the suffix comes back off. What is left is the name a myopic horizon carries, which
    is what the postprocessing looks the constraint up under, see `make_summary`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network of the whole planning horizon
    period : int
        Investment period to extract

    Returns
    -------
    pypsa.Network
        Network of the assets active in `period` over the snapshots of `period`
    """
    snapshots = n.snapshots[n.snapshots.get_level_values("period") == period]
    m = n.copy(snapshots=snapshots, investment_periods=[period])

    for c in m.components:
        if "build_year" not in c.static:
            continue
        m.remove(c.name, c.static.index[~c.get_active_assets(period)])

    constraints = m.global_constraints
    if "investment_period" in constraints:
        other = (
            constraints.investment_period.notna()
            & constraints.investment_period.ne(period)
        )
        m.remove("GlobalConstraint", constraints.index[other])
        unweigh_duals(m, n.investment_period_weightings.objective.get(period, 1.0))
        # the period a constraint was written for is the whole of this network now,
        # and a period no single period network knows how to match
        m.global_constraints["investment_period"] = np.nan

    m.global_constraints.index = m.global_constraints.index.str.removesuffix(
        f"-{period}"
    ).rename(m.global_constraints.index.name)
    select_period_duals(m, period)

    flatten_snapshots(m)

    return m


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "split_perfect_foresight",
            configfiles="config/test/config.perfect.yaml",
            clusters="5",
            opts="",
            sector_opts="",
        )
    configure_logging(snakemake)
    set_scenario_config(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)

    years = snakemake.params.planning_horizons

    n = pypsa.Network(snakemake.input.network)

    for year, path in zip(years, snakemake.output.networks):
        logger.info(f"Extracting planning horizon {year}")
        m = extract_horizon(n, year)
        m.meta = dict(
            snakemake.config,
            **dict(wildcards=dict(snakemake.wildcards, planning_horizons=str(year))),
        )
        m.export_to_netcdf(path)
