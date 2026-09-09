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
    Drop the investment period off the snapshots of a single period network, relabelling
    rather than reindexing so that the order stays.
    """
    timesteps = n.snapshots.get_level_values("timestep").rename("snapshot")

    n.snapshot_weightings.index = timesteps
    for c in n.components:
        for df in c.dynamic.values():
            df.index = timesteps

    n.investment_period_weightings = n.investment_period_weightings.iloc[:0]


def unweigh_duals(m: pypsa.Network, weighting: float) -> None:
    """
    Take the discount factor of the period off the multipliers of its global
    constraints: a perfect foresight run prices a period in the money of the pathway,
    and pypsa takes that weight back off a nodal price, see `assign_duals`, but not off
    a global constraint, so a horizon would read a shadow price a discount factor above
    the one a myopic run reads. The rows of the pathway itself, the cost bounds, belong
    to no period and keep theirs, see `near_optimal_mu`.
    """
    if "mu" not in m.global_constraints or not weighting:
        return

    of_period = m.global_constraints.investment_period.notna()
    m.global_constraints.loc[of_period, "mu"] /= weighting


def select_period_duals(m: pypsa.Network, period: int) -> None:
    """
    Keep the multipliers a global constraint of `period` carries per snapshot: asked for
    every dual, pypsa writes them onto the class as one frame per constraint, named with
    the period under perfect foresight, see `prepare_perfect_foresight`, so a horizon
    inherits the frames of the other periods too. Those go, and the rest are renamed the
    way a myopic horizon names them.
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
    Slice the network of one investment period out of a multi period one: the assets
    active in it over its snapshots, its own global constraints alone, renamed without
    the period `prepare_perfect_foresight` appended, which is the name the
    postprocessing looks a constraint up under, see `make_summary`.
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
