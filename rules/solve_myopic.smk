# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT


rule add_existing_baseyear:
    input:
        network=lambda w: (resources(
            "networks/base"
            + ("-extended" if config_provider("sector", "district_heating", "subnodes", "enable")(w) else "")
            + "_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}"
            + ("_regional" if config_provider("sector", "regionalise_eu_buses")(w) else "")
            + ".nc"
            )
        ),
        powerplants=resources("powerplants_s_{clusters}.csv"),
        costs=lambda w: resources(
            f"costs_{config_provider('scenario', 'planning_horizons',0)(w)}_processed.csv"
        ),
        cop_profiles=resources("cop_profiles_base_s_{clusters}_{planning_horizons}.nc"),
        existing_heating_distribution=lambda w: (
            resources(
                "existing_heating_distribution_base-extended_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}.csv"
            )
            if config_provider("sector", "district_heating", "subnodes", "enable")(w)
            else resources(
                "existing_heating_distribution_base_s_{clusters}_{planning_horizons}.csv"
            )
        ),
        heating_efficiencies=resources("heating_efficiencies.csv"),
        german_chps=resources("german_chp_base_s_{clusters}.csv"),
    output:
        resources(
            "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}_brownfield.nc"
        ),
    log:
        logs(
            "add_existing_baseyear/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.log"
        ),
    benchmark:
        benchmarks(
            "add_existing_baseyear/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        )
    wildcard_constraints:
        # TODO: The first planning_horizon needs to be aligned across scenarios
        # snakemake does not support passing functions to wildcard_constraints
        # reference: https://github.com/snakemake/snakemake/issues/2703
        planning_horizons=config["scenario"]["planning_horizons"][0],  #only applies to baseyear
    threads: 1
    resources:
        mem_mb=get_memory(3000),
    params:
        baseyear=config_provider("scenario", "planning_horizons", 0),
        sector=config_provider("sector"),
        existing_capacities=config_provider("existing_capacities"),
        carriers=config_provider("electricity", "renewable_carriers"),
        costs=config_provider("costs"),
        heat_pump_sources=config_provider("sector", "heat_pump_sources"),
        energy_totals_year=config_provider("energy", "energy_totals_year"),
        add_district_heating_subnodes=config_provider(
            "sector", "district_heating", "subnodes", "enable"
        ),
    message:
        "Adding existing infrastructure for base year to the network{wildcards.mga} for {wildcards.clusters} clusters, {wildcards.planning_horizons} planning horizons, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("add_existing_baseyear.py")


def input_profile_tech_brownfield(w):
    return {
        f"profile_{tech}": resources("profile_{clusters}_" + tech + ".nc")
        for tech in config_provider("electricity", "renewable_carriers")(w)
        if tech != "hydro"
    }


rule add_brownfield:
    input:
        unpack(input_profile_tech_brownfield),
        network=lambda w: (resources(
            "networks/base"
            + ("-extended" if config_provider("sector", "district_heating", "subnodes", "enable")(w) else "")
            + "_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}"
            + ("_regional" if config_provider("sector", "regionalise_eu_buses")(w) else "")
            + ".nc"
            )
        ),
        network_p=solved_previous_horizon,  #solved network at previous time step
    output:
        resources(
            "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}_brownfield.nc"
        ),
    log:
        logs(
            "add_brownfield/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.log"
        ),
    benchmark:
        benchmarks(
            "add_brownfield/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        )
    threads: 4
    resources:
        mem_mb=get_memory(10000),
    params:
        H2_retrofit=config_provider("sector", "H2_retrofit"),
        H2_retrofit_capacity_per_CH4=config_provider(
            "sector", "H2_retrofit_capacity_per_CH4"
        ),
        threshold_capacity=config_provider("existing_capacities", "threshold_capacity"),
        snapshots=config_provider("snapshots"),
        drop_leap_day=config_provider("enable", "drop_leap_day"),
        carriers=config_provider("electricity", "renewable_carriers"),
        heat_pump_sources=config_provider("sector", "heat_pump_sources"),
        tes=config_provider("sector", "tes"),
        dynamic_ptes_capacity=config_provider(
            "sector", "district_heating", "ptes", "dynamic_capacity"
        ),
    message:
        "Adding brownfield constraints for existing infrastructure to the network{wildcards.mga} for {wildcards.clusters} clusters, {wildcards.planning_horizons} planning horizons, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("add_brownfield.py")


ruleorder: add_existing_baseyear > add_brownfield


rule solve_sector_network_myopic:
    input:
        network=resources(
            "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_final.nc"
        ),
        co2_totals_name=resources("co2_totals.csv"),
        energy_totals=resources("energy_totals.csv"),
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
            "solve_sector_network_myopic/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_solver.log"
        ),
        memory=logs(
            "solve_sector_network_myopic/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_memory.log"
        ),
        python=logs(
            "solve_sector_network_myopic/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_python.log"
        ),
    benchmark:
        benchmarks(
            "solve_sector_network_myopic/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}"
        )
    priority: 100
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
        energy_year=config_provider("energy", "energy_totals_year"),
    message:
        "Solving sector-coupled network with myopic foresight for {wildcards.clusters} clusters, {wildcards.planning_horizons} planning horizons, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("solve_network.py")


rule solve_sector_network_myopic_mga:
    input:
        network=resources(
            "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_{alternative_objectives}_{slack}_brownfield.nc"
        ),
        network_opt=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}.nc",
        clustered_pop_layout=resources("pop_layout_base_s_{clusters}.csv"),
    output:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_{alternative_objectives}_{slack}.nc",
        config=RESULTS
        + "configs/config.base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_{alternative_objectives}_{slack}.yaml",
        model=(
            RESULTS
            + "models/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_{alternative_objectives}_{slack}.nc"
            if config["solving"]["options"]["store_model"]
            else []
        ),
    log:
        solver=logs(
            "solve_sector_network_myopic_mga/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_{alternative_objectives}_{slack}_solver.log"
        ),
        memory=logs(
            "solve_sector_network_myopic_mga/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_{alternative_objectives}_{slack}_memory.log"
        ),
        python=logs(
            "solve_sector_network_myopic_mga/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_{alternative_objectives}_{slack}_python.log"
        ),
    benchmark:
        benchmarks(
            "solve_sector_network_myopic_mga/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_{alternative_objectives}_{slack}"
        )
    priority: 50
    shadow:
        shadow_config
    threads: solver_threads
    resources:
        mem_mb=get_memory(config_provider("solving", "mem_mb"), "c23mm"),
        runtime=config_provider("solving", "runtime", default="1d"),
    params:
        solving=config_provider("solving"),
        foresight=config_provider("foresight"),
        country=config_provider("focus_country"),
        constraint_factor=config_provider("mga", "constraint_factor"),
        slack_initial_fraction=config_provider(
            "mga", "slack_initial_fraction", default=1.0
        ),
        slack_foreign=config_provider("mga", "slack_foreign"),
        cost_base=config_provider("mga", "cost_base", default=None),
        objective_weights=mga_objective_weights,
        objective_regularisation=config_provider(
            "mga", "objective_regularisation", default=None
        ),
        planning_horizons=config_provider("scenario", "planning_horizons"),
        co2_sequestration_potential=config_provider(
            "sector", "co2_sequestration_potential", default=200
        ),
        custom_extra_functionality=scripts("prepare_mga.py"),
    message:
        "Solving near cost-optimal mga with alternative objective function {wildcards.alternative_objectives} at slack {wildcards.slack}"
    script:
        scripts("solve_network.py")
