# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT


rule solve_sector_network:
    input:
        network=lambda w: resources(
            "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}"
            + (
                "_regional"
                if config_provider("sector", "regionalise_eu_buses")(w)
                else ""
            )
            + ".nc"
        ),
    output:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}.nc",
        config=RESULTS
        + "configs/config.base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}.yaml",
        model=(
            RESULTS
            + "models/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}.nc"
            if config["solving"]["options"]["store_model"]
            else []
        ),
    log:
        solver=logs(
            "solve_sector_network/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_solver.log"
        ),
        memory=logs(
            "solve_sector_network/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_memory.log"
        ),
        python=logs(
            "solve_sector_network/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_python.log"
        ),
    benchmark:
        benchmarks(
            "solve_sector_network/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}"
        )
    shadow:
        shadow_config
    threads: solver_threads
    resources:
        mem_mb=get_memory(config_provider("solving", "mem_mb"), "c23mm"),
        runtime=config_provider("solving", "runtime", default="6h"),
    params:
        solving=config_provider("solving"),
        foresight=config_provider("foresight"),
        co2_sequestration_potential=config_provider(
            "sector", "co2_sequestration_potential", default=200
        ),
        custom_extra_functionality=input_custom_extra_functionality,
    message:
        "Solving sector-coupled network with overnight investment optimization for {wildcards.clusters} clusters, {wildcards.planning_horizons} planning horizons, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("solve_network.py")
