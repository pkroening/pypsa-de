import logging
import os
import sys

import pypsa

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import modify_prenetwork
from modify_prenetwork import (
    coal_generation_ban,
    enforce_transmission_project_build_years,
    force_connection_nep_offshore,
    force_retrofit,
    must_run,
    nuclear_generation_ban,
    remove_old_boiler_profiles,
    restrict_nuclear_capacity_factor,
    scale_capacity,
)

from scripts._helpers import (
    configure_logging,
    mock_snakemake,
    sanitize_custom_columns,
    set_scenario_config,
    update_config_from_wildcards,
)
from scripts.add_electricity import load_costs

logger = logging.getLogger(__name__)


if __name__ == "__main__":
    if "snakemake" not in globals():
        snakemake = mock_snakemake(
            "modify_brownfield",
            clusters=49,
            opts="",
            sector_opts="none",
            planning_horizons="2030",
            mga="",
            run="KN2045_Bal_v5",
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)
    logger.info("Adjusting the brownfield fleet to PyPSA-DE specifications")

    # the modifications read the workflow from the module they are defined in
    modify_prenetwork.snakemake = snakemake

    n = pypsa.Network(snakemake.input.network)

    costs = load_costs(snakemake.input.costs)

    current_year = int(snakemake.wildcards.planning_horizons)

    remove_old_boiler_profiles(n)

    coal_generation_ban(n)

    nuclear_generation_ban(n)

    restrict_nuclear_capacity_factor(n)

    if snakemake.params.must_run is not None:
        must_run(n, snakemake.params.must_run)

    if snakemake.params.H2_plants["enable"]:
        if snakemake.params.H2_plants["force"] <= current_year:
            force_retrofit(n, snakemake.params.H2_plants)

    enforce_transmission_project_build_years(n, current_year)

    force_connection_nep_offshore(n, current_year, costs)

    scale_capacity(n, snakemake.params.scale_capacity)

    sanitize_custom_columns(n)

    n.export_to_netcdf(snakemake.output.network)
