# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT


rule add_existing_baseyear:
    input:
        network=prepared_network,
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
            "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_brownfield.nc"
        ),
    log:
        logs(
            "add_existing_baseyear/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}.log"
        ),
    benchmark:
        benchmarks(
            "add_existing_baseyear/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}"
        )
    wildcard_constraints:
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
        "Adding existing infrastructure for base year for {wildcards.clusters} clusters, {wildcards.planning_horizons} planning horizons, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("add_existing_baseyear.py")


def input_profile_tech_perfect(w):
    return {
        f"profile_{tech}": resources("profile_{clusters}_" + tech + ".nc")
        for tech in config_provider("electricity", "renewable_carriers")(w)
        if tech != "hydro"
    }


def input_network_year(w):
    return {
        f"network_{year}": prepared_network(w).replace(
            "{planning_horizons}", str(year)
        )
        for year in config_provider("scenario", "planning_horizons")(w)[1:]
    }


rule prepare_perfect_foresight:
    input:
        unpack(input_network_year),
        unpack(input_profile_tech_perfect),
        brownfield_network=lambda w: (
            resources("networks/base_s_{clusters}_{opts}_{sector_opts}_")
            + "{}_brownfield.nc".format(
                str(config_provider("scenario", "planning_horizons", 0)(w))
            )
        ),
    output:
        resources(
            "networks/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years.nc"
        ),
    log:
        logs("prepare_perfect_foresight/base_s_{clusters}_{opts}_{sector_opts}.log"),
    benchmark:
        benchmarks("prepare_perfect_foresight/base_s_{clusters}_{opts}_{sector_opts}")
    threads: 2
    resources:
        mem_mb=get_memory(10000),
    params:
        costs=config_provider("costs"),
        snapshots=config_provider("snapshots"),
        drop_leap_day=config_provider("enable", "drop_leap_day"),
        carriers=config_provider("electricity", "renewable_carriers"),
        end_year=config_provider("end_year", default=None),
        phase_outs=config_provider("existing_capacities", "phase_outs"),
    message:
        "Preparing data for perfect foresight optimization for {wildcards.clusters} clusters, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("prepare_perfect_foresight.py")


rule solve_sector_network_perfect:
    input:
        network=resources(
            "networks/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_final.nc"
        ),
        co2_totals_name=resources("co2_totals.csv"),
        energy_totals=resources("energy_totals.csv"),
    output:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years.nc",
        config=RESULTS
        + "configs/config.base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years.yaml",
        model=(
            RESULTS
            + "models/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years.nc"
            if config["solving"]["options"]["store_model"]
            else []
        ),
    log:
        solver=logs(
            "solve_sector_network_perfect/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_solver.log"
        ),
        memory=logs(
            "solve_sector_network_perfect/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_memory.log"
        ),
        python=logs(
            "solve_sector_network_perfect/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_python.log"
        ),
    benchmark:
        benchmarks(
            "solve_sector_network_perfect/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years"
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
        sector=config_provider("sector"),
        co2_sequestration_potential=config_provider(
            "sector", "co2_sequestration_potential", default=200
        ),
        energy_year=config_provider("energy", "energy_totals_year"),
        custom_extra_functionality=input_custom_extra_functionality,
    message:
        "Solving sector-coupled network with perfect foresight for {wildcards.clusters} clusters, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("solve_network.py")


rule solve_sector_network_perfect_mga:
    input:
        network=resources(
            "networks/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_final.nc"
        ),
        co2_totals_name=resources("co2_totals.csv"),
        energy_totals=resources("energy_totals.csv"),
        # mga:
        network_opt=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years.nc",
        clustered_pop_layout=resources("pop_layout_base_s_{clusters}.csv"),
    output:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_{alternative_objectives}_{slack}.nc",
        config=RESULTS
        + "configs/config.base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_{alternative_objectives}_{slack}.yaml",
        model=(
            RESULTS
            + "models/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_{alternative_objectives}_{slack}.nc"
            if config["solving"]["options"]["store_model"]
            else []
        ),
    log:
        solver=logs(
            "solve_sector_network_perfect_mga/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_{alternative_objectives}_{slack}_solver.log"
        ),
        memory=logs(
            "solve_sector_network_perfect_mga/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_{alternative_objectives}_{slack}_memory.log"
        ),
        python=logs(
            "solve_sector_network_perfect_mga/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_{alternative_objectives}_{slack}_python.log"
        ),
    benchmark:
        benchmarks(
            "solve_sector_network_perfect_mga/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years_{alternative_objectives}_{slack}"
        )
    priority: 50
    shadow:
        shadow_config
    threads: solver_threads
    resources:
        mem_mb=get_memory(config_provider("solving", "mem_mb_mga"), "c23mm"),
        runtime=config_provider("solving", "runtime", default="6h"),
    params:
        solving=config_provider("solving"),
        foresight=config_provider("foresight"),
        sector=config_provider("sector"),
        co2_sequestration_potential=config_provider(
            "sector", "co2_sequestration_potential", default=200
        ),
        energy_year=config_provider("energy", "energy_totals_year"),
        custom_extra_functionality=input_custom_extra_functionality,
        # mga:
        mga_functionality=scripts("prepare_mga.py"),
        country=config_provider("focus_country"),
        # mga-constraint:
        constraint_factor=config_provider("mga", "constraint_factor"),
        slack_foreign=config_provider("mga", "slack_foreign"),
        # mga-objective:
        objective_weights=mga_objective_weights,
        objective_regularisation=config_provider(
            "mga", "objective_regularisation", default=None
        ),
    message:
        "Solving near cost-optimal mga with perfect foresight along the alternative objective function {wildcards.alternative_objectives} at slack {wildcards.slack}"
    script:
        scripts("solve_network.py")


rule split_perfect_foresight:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years{mga}.nc",
    output:
        networks=expand(
            RESULTS
            + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
            planning_horizons=config["scenario"]["planning_horizons"],
            allow_missing=True,
        ),
    log:
        logs(
            "split_perfect_foresight/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years{mga}.log"
        ),
    benchmark:
        benchmarks(
            "split_perfect_foresight/base_s_{clusters}_{opts}_{sector_opts}_brownfield_all_years{mga}"
        )
    threads: 1
    resources:
        mem_mb=get_memory(10000),
    params:
        planning_horizons=config_provider("scenario", "planning_horizons"),
    message:
        "Splitting the solved network{wildcards.mga} of the perfect foresight run into its planning horizons"
    script:
        scripts("split_perfect_foresight.py")
