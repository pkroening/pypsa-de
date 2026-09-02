# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
"""
Turn a network into the near cost optimal problem one run of the study solves.

Handed to `solve_network` as its custom extra functionality, so the name of this
module is the name of the function it calls. The cost bound comes from
`scripts.mga.nearoptimal` and the objective from `scripts.mga.objective`, which
hands it to the family the run is searched along.
"""

import logging

import pandas as pd
import pypsa

from scripts.mga.naming import parse_range
from scripts.mga.nearoptimal import (
    annotate_cost_row,
    calculate_slack_myopic,
    set_mga_constraints,
)
from scripts.mga.objective import reduced_cost_tolerance, set_mga_objective
from scripts.mga.population import read_population

logger = logging.getLogger(__name__)
pypsa.network.power_flow.logger.setLevel(logging.WARNING)


def prepare_mga(
    n: pypsa.Network,
    snapshots: pd.DatetimeIndex,
    snakemake,
) -> None:
    """
    Prepare the network for modelling to generate alternatives by restricting costs and introducing a new objective method.

    Parameters
    ----------
    n: pypsa.Network
        Network to be optimized
    snapshots : pd.DatetimeIndex
        Unused. Kept for needed form of custom_extra_functionality
        The snapshots of the network
    snakemake
    """
    country = snakemake.params.country
    tolerance = reduced_cost_tolerance(snakemake.params.solving)

    slack = float(snakemake.wildcards.slack)
    if snakemake.params.foresight == "myopic":
        slack = calculate_slack_myopic(
            slack,
            snakemake.params.slack_initial_fraction,
            int(snakemake.wildcards.planning_horizons),
            snakemake.params.planning_horizons,
        )

    set_mga_constraints(
        n,
        snakemake.input.network_opt,
        country,
        slack,
        snakemake.params.slack_foreign,
        snakemake.params.constraint_factor,
        snakemake.params.cost_base,
    )
    annotations = set_mga_objective(
        n,
        snakemake.params.objective_weights,
        snakemake.wildcards.alternative_objectives,
        country,
        read_population(snakemake.input.clustered_pop_layout, country),
        snakemake.params.objective_regularisation,
        tolerance,
        parse_range(snakemake.wildcards.alternative_objectives),
    )
    annotate_cost_row(n, tolerance, snakemake.params.constraint_factor, annotations)
