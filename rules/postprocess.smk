# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT


rule plot_base_network:
    input:
        network=resources("networks/base.nc"),
        regions_onshore=resources("regions_onshore.geojson"),
    output:
        map=resources("maps/power-network.pdf"),
    benchmark:
        benchmarks("plot_base_network")
    threads: 1
    resources:
        mem_mb=get_memory(4000),
    params:
        plotting=config_provider("plotting"),
    message:
        "Plotting base power network"
    script:
        scripts("plot_base_network.py")


rule plot_power_network_clustered:
    input:
        network=resources("networks/base_s_{clusters}.nc"),
        regions_onshore=resources("regions_onshore_base_s_{clusters}.geojson"),
    output:
        map=resources("maps/power-network-s-{clusters}.pdf"),
    benchmark:
        benchmarks("plot_power_network_clustered/s_{clusters}")
    threads: 1
    resources:
        mem_mb=get_memory(4000),
    params:
        plotting=config_provider("plotting"),
    message:
        "Plotting clustered power network for {wildcards.clusters} clusters"
    script:
        scripts("plot_power_network_clustered.py")


rule plot_power_network:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
        regions=resources("regions_onshore_base_s_{clusters}.geojson"),
    output:
        map=RESULTS
        + "figures/networks/power/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.pdf",
    log:
        logs(
            "plot_power_network/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.log"
        ),
    benchmark:
        benchmarks(
            "plot_power_network/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        )
    threads: 2
    resources:
        mem_mb=get_memory(10000),
    params:
        plotting=config_provider("plotting"),
        transmission_limit=config_provider("electricity", "transmission_limit"),
    message:
        "Plotting power network{wildcards.mga} for {wildcards.clusters} clusters, {wildcards.opts} electric options, {wildcards.sector_opts} sector options and {wildcards.planning_horizons} planning horizons"
    script:
        scripts("plot_power_network.py")


rule plot_hydrogen_network:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
        regions=resources("regions_onshore_base_s_{clusters}.geojson"),
    output:
        map=RESULTS
        + "figures/networks/hydrogen/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.pdf",
    log:
        logs(
            "plot_hydrogen_network/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.log"
        ),
    benchmark:
        benchmarks(
            "plot_hydrogen_network/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        )
    threads: 2
    resources:
        mem_mb=get_memory(10000),
    params:
        plotting=config_provider("plotting"),
        foresight=config_provider("foresight"),
    message:
        "Plotting hydrogen network{wildcards.mga} for {wildcards.clusters} clusters, {wildcards.opts} electric options, {wildcards.sector_opts} sector options and {wildcards.planning_horizons} planning horizons"
    script:
        scripts("plot_hydrogen_network.py")


rule plot_gas_network:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
        regions=resources("regions_onshore_base_s_{clusters}.geojson"),
    output:
        map=RESULTS
        + "figures/networks/gas/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.pdf",
    log:
        logs(
            "plot_gas_network/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.log"
        ),
    benchmark:
        benchmarks(
            "plot_gas_network/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        )
    threads: 2
    resources:
        mem_mb=get_memory(10000),
    params:
        plotting=config_provider("plotting"),
    message:
        "Plotting methane network{wildcards.mga} for {wildcards.clusters} clusters, {wildcards.opts} electric options, {wildcards.sector_opts} sector options and {wildcards.planning_horizons} planning horizon"
    script:
        scripts("plot_gas_network.py")


rule plot_balance_map:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
        regions=resources("regions_onshore_base_s_{clusters}.geojson"),
    output:
        RESULTS
        + "figures/balances/maps/static/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}_{carrier}.pdf",
    log:
        logs(
            "plot_balance_map/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}_{carrier}.log"
        ),
    benchmark:
        benchmarks(
            "plot_balance_map/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}_{carrier}"
        )
    threads: 1
    resources:
        mem_mb=get_memory(8000),
    params:
        plotting=config_provider("plotting"),
        settings=lambda w: config_provider("plotting", "balance_map", w.carrier),
    message:
        "Plotting balance map{wildcards.mga} for {wildcards.clusters} clusters, {wildcards.opts} electric options, {wildcards.sector_opts} sector options, {wildcards.planning_horizons} planning horizons and {wildcards.carrier} carrier"
    script:
        scripts("plot_balance_map.py")


rule plot_balance_map_interactive:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
        regions=resources("regions_onshore_base_s_{clusters}.geojson"),
    output:
        RESULTS
        + "figures/balances/maps/interactive/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}_{carrier}.html",
    log:
        logs(
            "plot_balance_map_interactive/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}_{carrier}.log"
        ),
    benchmark:
        benchmarks(
            "plot_balance_map_interactive/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}_{carrier}"
        )
    threads: 1
    resources:
        mem_mb=get_memory(8000),
    params:
        settings=lambda w: config_provider(
            "plotting", "balance_map_interactive", w.carrier
        ),
    script:
        scripts("plot_balance_map_interactive.py")


rule plot_heat_source_map:
    input:
        regions=resources("regions_onshore_base_s_{clusters}.geojson"),
        heat_source_temperature=lambda w: (
            resources("temp_" + w.carrier + "_base_s_{clusters}_temporal_aggregate.nc")
            if w.carrier in ["river_water", "sea_water", "ambient_air"]
            else []
        ),
        heat_source_energy=lambda w: (
            resources(
                "heat_source_energy_"
                + w.carrier
                + "_base_s_{clusters}_temporal_aggregate.nc"
            )
            if w.carrier in ["river_water"]
            else []
        ),
    output:
        temp_map=RESULTS
        + "figures/heat_sources/maps/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_{carrier}-temperature.html",
        energy_map=RESULTS
        + "figures/heat_sources/maps/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_{carrier}-energy.html",
    log:
        logs(
            "plot_heat_source_map/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_{carrier}.log"
        ),
    benchmark:
        benchmarks(
            "plot_heat_source_map/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_{carrier}"
        )
    threads: 1
    resources:
        mem_mb=get_memory(150000),
    params:
        plotting=config_provider("plotting"),
        heat_sources=config_provider("sector", "heat_pump_sources"),
    script:
        scripts("plot_heat_source_map.py")


rule make_summary:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
    output:
        nodal_costs=RESULTS
        + "csvs/individual/nodal_costs/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        nodal_capacities=RESULTS
        + "csvs/individual/nodal_capacities/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        nodal_capacity_factors=RESULTS
        + "csvs/individual/nodal_capacity_factors/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        capacity_factors=RESULTS
        + "csvs/individual/capacity_factors/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        costs=RESULTS
        + "csvs/individual/costs/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        capacities=RESULTS
        + "csvs/individual/capacities/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        curtailment=RESULTS
        + "csvs/individual/curtailment/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        energy=RESULTS
        + "csvs/individual/energy/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        energy_balance=RESULTS
        + "csvs/individual/energy_balance/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        nodal_energy_balance=RESULTS
        + "csvs/individual/nodal_energy_balance/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        prices=RESULTS
        + "csvs/individual/prices/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        weighted_prices=RESULTS
        + "csvs/individual/weighted_prices/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        market_values=RESULTS
        + "csvs/individual/market_values/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
        metrics=RESULTS
        + "csvs/individual/metrics/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
    log:
        logs(
            "make_summary/s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.log"
        ),
    benchmark:
        benchmarks(
            "make_summary/s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        )
    priority: 10
    threads: 1
    resources:
        mem_mb=get_memory(8000),
    params:
        country=config_provider("focus_country"),
    message:
        "Creating optimization results summary statistics for {wildcards.planning_horizons}{wildcards.mga}"
    script:
        scripts("make_summary.py")


rule make_global_summary:
    input:
        nodal_costs=expand(
            RESULTS
            + "csvs/individual/nodal_costs/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        nodal_capacities=expand(
            RESULTS
            + "csvs/individual/nodal_capacities/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        nodal_capacity_factors=expand(
            RESULTS
            + "csvs/individual/nodal_capacity_factors/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        capacity_factors=expand(
            RESULTS
            + "csvs/individual/capacity_factors/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        costs=expand(
            RESULTS
            + "csvs/individual/costs/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        capacities=expand(
            RESULTS
            + "csvs/individual/capacities/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        curtailment=expand(
            RESULTS
            + "csvs/individual/curtailment/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        energy=expand(
            RESULTS
            + "csvs/individual/energy/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        energy_balance=expand(
            RESULTS
            + "csvs/individual/energy_balance/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        nodal_energy_balance=expand(
            RESULTS
            + "csvs/individual/nodal_energy_balance/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        prices=expand(
            RESULTS
            + "csvs/individual/prices/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        weighted_prices=expand(
            RESULTS
            + "csvs/individual/weighted_prices/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        market_values=expand(
            RESULTS
            + "csvs/individual/market_values/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
        metrics=expand(
            RESULTS
            + "csvs/individual/metrics/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.csv",
            **scenario_wildcards(),
            allow_missing=True,
        ),
    output:
        costs=RESULTS + "csvs/costs.csv",
        capacities=RESULTS + "csvs/capacities.csv",
        energy=RESULTS + "csvs/energy.csv",
        energy_balance=RESULTS + "csvs/energy_balance.csv",
        capacity_factors=RESULTS + "csvs/capacity_factors.csv",
        metrics=RESULTS + "csvs/metrics.csv",
        curtailment=RESULTS + "csvs/curtailment.csv",
        prices=RESULTS + "csvs/prices.csv",
        weighted_prices=RESULTS + "csvs/weighted_prices.csv",
        market_values=RESULTS + "csvs/market_values.csv",
        nodal_costs=RESULTS + "csvs/nodal_costs.csv",
        nodal_capacities=RESULTS + "csvs/nodal_capacities.csv",
        nodal_energy_balance=RESULTS + "csvs/nodal_energy_balance.csv",
        nodal_capacity_factors=RESULTS + "csvs/nodal_capacity_factors.csv",
    log:
        logs("make_global_summary.log"),
    benchmark:
        benchmarks("make_global_summary")
    priority: 10
    threads: 1
    resources:
        mem_mb=get_memory(8000),
    params:
        scenario=config_provider("scenario"),
        mga_wildcards=mga_run_wildcards,
        RDIR=RDIR,
    message:
        "Creating global summary of optimization results for all scenarios"
    script:
        scripts("make_global_summary.py")


rule evaluate_features:
    input:
        networks=expand(
            RESULTS
            + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
            planning_horizons=config["scenario"]["planning_horizons"],
            allow_missing=True,
        ),
        clustered_pop_layout=resources("pop_layout_base_s_{clusters}.csv"),
    output:
        features=RESULTS
        + "csvs/individual/features/wildcards-{clusters}_{opts}_{sector_opts}{mga}.csv",
    log:
        logs("evaluate_features/s_{clusters}_{opts}_{sector_opts}{mga}.log"),
    benchmark:
        benchmarks("evaluate_features/s_{clusters}_{opts}_{sector_opts}{mga}")
    threads: 1
    resources:
        mem_mb=get_memory(10000),
    params:
        features=config_provider("mga", "features", default={}),
        country=config_provider("focus_country"),
        planning_horizons=config_provider("scenario", "planning_horizons"),
    message:
        "Measuring the features of the pathway{wildcards.mga} of {wildcards.clusters} clusters, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("evaluate_features.py")


rule evaluate_constraints:
    input:
        networks=expand(
            RESULTS
            + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
            planning_horizons=config["scenario"]["planning_horizons"],
            allow_missing=True,
        ),
    output:
        constraints=RESULTS
        + "csvs/individual/constraints/wildcards-{clusters}_{opts}_{sector_opts}{mga}.csv",
    log:
        logs("evaluate_constraints/s_{clusters}_{opts}_{sector_opts}{mga}.log"),
    benchmark:
        benchmarks("evaluate_constraints/s_{clusters}_{opts}_{sector_opts}{mga}")
    threads: 1
    resources:
        mem_mb=get_memory(10000),
    params:
        planning_horizons=config_provider("scenario", "planning_horizons"),
    message:
        "Ranking the active constraints of the pathway{wildcards.mga} of {wildcards.clusters} clusters, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("evaluate_constraints.py")


rule evaluate_cost_recovery:
    input:
        networks=expand(
            RESULTS
            + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
            planning_horizons=config["scenario"]["planning_horizons"],
            allow_missing=True,
        ),
        clustered_pop_layout=resources("pop_layout_base_s_{clusters}.csv"),
    output:
        cost_recovery=RESULTS
        + "csvs/individual/cost_recovery/wildcards-{clusters}_{opts}_{sector_opts}{mga}.csv",
    log:
        logs("evaluate_cost_recovery/s_{clusters}_{opts}_{sector_opts}{mga}.log"),
    benchmark:
        benchmarks("evaluate_cost_recovery/s_{clusters}_{opts}_{sector_opts}{mga}")
    threads: 1
    resources:
        mem_mb=get_memory(10000),
    params:
        objective_weights=mga_objective_weights,
        country=config_provider("focus_country"),
        planning_horizons=config_provider("scenario", "planning_horizons"),
    message:
        "Checking the cost recovery of the pathway{wildcards.mga} of {wildcards.clusters} clusters, {wildcards.opts} electric options and {wildcards.sector_opts} sector options"
    script:
        scripts("evaluate_cost_recovery.py")


rule make_pathway_summary:
    input:
        pathways=expand(
            RESULTS
            + "csvs/individual/{kind}/wildcards-{clusters}_{opts}_{sector_opts}{mga}.csv",
            **scenario_wildcards("planning_horizons"),
            allow_missing=True,
        ),
    output:
        summary=RESULTS + "csvs/{kind}.csv",
    log:
        logs("make_pathway_summary/{kind}.log"),
    benchmark:
        benchmarks("make_pathway_summary/{kind}")
    wildcard_constraints:
        kind="features|constraints|cost_recovery",
    localrule: True
    threads: 1
    resources:
        mem_mb=get_memory(4000),
    params:
        scenario=config_provider("scenario"),
        mga_wildcards=mga_run_wildcards,
        country=config_provider("focus_country"),
        projections=config_provider("mga", "projections", default={}),
        RDIR=RDIR,
    message:
        "Collecting the measured {wildcards.kind} of all near optimal pathways"
    script:
        scripts("make_pathway_summary.py")


rule make_cumulative_costs:
    input:
        costs=RESULTS + "csvs/costs.csv",
    output:
        cumulative_costs=RESULTS + "csvs/costs_cumulative.csv",
    log:
        logs("make_cumulative_costs.log"),
    benchmark:
        benchmarks("make_cumulative_costs")
    priority: 10
    threads: 1
    resources:
        mem_mb=get_memory(4000),
    params:
        scenario=config_provider("scenario"),
    message:
        "Calculating cumulative costs over time horizon"
    script:
        scripts("make_cumulative_costs.py")


rule plot_summary:
    input:
        costs=RESULTS + "csvs/costs.csv",
        balances=RESULTS + "csvs/energy_balance.csv",
        eurostat=resources("eurostat_energy_balances.csv"),
        co2=rules.retrieve_ghg_emissions.output["csv"],
    output:
        costs=RESULTS + "figures/costs/summary.pdf",
        balances=RESULTS + "figures/balances/summary.pdf",
    log:
        logs("plot_summary.log"),
    priority: 11
    threads: 2
    resources:
        mem_mb=get_memory(10000),
    params:
        countries=config_provider("countries"),
        planning_horizons=config_provider("scenario", "planning_horizons"),
        emissions_scope=config_provider("energy", "emissions"),
        plotting=config_provider("plotting"),
        foresight=config_provider("foresight"),
        co2_budget=config_provider("co2_budget"),
        sector=config_provider("sector"),
        RDIR=RDIR,
    message:
        "Plotting summary statistics and results"
    script:
        scripts("plot_summary.py")


rule plot_pathways:
    input:
        nodal_costs=RESULTS + "csvs/nodal_costs.csv",
        nodal_capacities=RESULTS + "csvs/nodal_capacities.csv",
    output:
        capacities=directory(RESULTS + "figures/capacities/pathways"),
        costs=directory(RESULTS + "figures/costs/pathways"),
    log:
        logs("plot_pathways.log"),
    benchmark:
        benchmarks("plot_pathways")
    localrule: True
    threads: 1
    resources:
        mem_mb=get_memory(4000),
    params:
        country=config_provider("focus_country"),
        plotting=config_provider("plotting"),
    message:
        "Plotting near optimal capacity and cost pathways"
    script:
        scripts("plot_pathways.py")


rule plot_features:
    input:
        features=RESULTS + "csvs/features.csv",
    output:
        features=directory(RESULTS + "figures/features"),
    log:
        logs("plot_features.log"),
    benchmark:
        benchmarks("plot_features")
    localrule: True
    threads: 1
    resources:
        mem_mb=get_memory(4000),
    params:
        country=config_provider("focus_country"),
        features=config_provider("mga", "features", default={}),
        groups=config_provider("mga", "feature_groups", default={}),
    message:
        "Plotting the measured features of all near optimal pathways"
    script:
        scripts("plot_features.py")


rule plot_projections:
    input:
        features=RESULTS + "csvs/features.csv",
    output:
        projections=directory(RESULTS + "figures/projections"),
    log:
        logs("plot_projections.log"),
    benchmark:
        benchmarks("plot_projections")
    localrule: True
    threads: 1
    resources:
        mem_mb=get_memory(4000),
    params:
        country=config_provider("focus_country"),
        features=config_provider("mga", "features", default={}),
        projections=config_provider("mga", "projections", default={}),
    message:
        "Projecting the near optimal space the study explored"
    script:
        scripts("plot_projections.py")


rule plot_flexibility:
    input:
        features=RESULTS + "csvs/features.csv",
    output:
        flexibility=directory(RESULTS + "figures/flexibility"),
    log:
        logs("plot_flexibility.log"),
    benchmark:
        benchmarks("plot_flexibility")
    localrule: True
    threads: 1
    resources:
        mem_mb=get_memory(4000),
    params:
        country=config_provider("focus_country"),
        features=config_provider("mga", "features", default={}),
        projections=config_provider("mga", "projections", default={}),
    message:
        "Measuring what committing to one feature leaves the near optimal space"
    script:
        scripts("plot_flexibility.py")


rule plot_balance_timeseries:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
        rc="matplotlibrc",
    output:
        directory(
            RESULTS
            + f"figures/balances/timeseries/wildcards-{{clusters}}_{{opts}}_{{sector_opts}}_{{planning_horizons}}{{mga}}"
        ),
    log:
        logs(
            "plot_balance_timeseries/s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.log"
        ),
    benchmark:
        benchmarks(
            "plot_balance_timeseries/s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        )
    threads: 16
    resources:
        mem_mb=get_memory(10000),
    params:
        plotting=config_provider("plotting"),
        snapshots=config_provider("snapshots"),
        drop_leap_day=config_provider("enable", "drop_leap_day"),
        country=config_provider("focus_country"),
    message:
        "Plotting energy balance time series{wildcards.mga} for {wildcards.clusters} clusters, {wildcards.opts} electric options, {wildcards.sector_opts} sector options and {wildcards.planning_horizons} planning horizons"
    script:
        scripts("plot_balance_timeseries.py")


rule plot_heatmap_timeseries:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
        rc="matplotlibrc",
    output:
        directory(
            RESULTS
            + "figures/heatmaps/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        ),
    log:
        logs(
            "plot_heatmap_timeseries/s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.log"
        ),
    benchmark:
        benchmarks(
            "plot_heatmap_timeseries/s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        )
    threads: 16
    resources:
        mem_mb=get_memory(10000),
    params:
        plotting=config_provider("plotting"),
        snapshots=config_provider("snapshots"),
        drop_leap_day=config_provider("enable", "drop_leap_day"),
        country=config_provider("focus_country"),
    message:
        "Plotting heatmap time series visualization{wildcards.mga} for {wildcards.clusters} clusters, {wildcards.opts} electric options, {wildcards.sector_opts} sector options and {wildcards.planning_horizons} planning horizons"
    script:
        scripts("plot_heatmap_timeseries.py")


STATISTICS_BARPLOTS = [
    "capacity_factor",
    "installed_capacity",
    "optimal_capacity",
    "capital_expenditure",
    "operational_expenditure",
    "curtailment",
    "supply",
    "withdrawal",
    "market_value",
]

STATISTICS = {
    "capacity_factor": ("-", "p.u."),
    "installed_capacity": (1e3, "GW"),
    "optimal_capacity": (1e3, "GW"),
    "capex": (1e9, "bn €"),
    "opex": (1e9, "bn €"),
    "total_cost": ("1e9", "bn €"),
    "curtailment": (1e3, "GWh"),
    "supply": (1e6, "TWh"),
    "withdrawal": (1e6, "TWh"),
    "energy_balance": (1e6, "TWh"),
    "market_value": ("-", "€/MWh"),
}


rule write_statistics:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}.nc",
    output:
        **{
            f"{csv}": RESULTS
            + "statistics/csv/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}/country_{country}/{carrier}_"
            + f"{csv}.csv"
            for carrier in config["plotting"].get("carriers", "all")
            for csv in STATISTICS
        },
        csv_touch=RESULTS
        + "statistics/csv/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}/country_{country}/.statistics_{carrier}_csv",
    log:
        RESULTS
        + "logs/write_statistics/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_country-{country}_carrier-{carrier}.log",
    params:
        statistics=STATISTICS,
    script:
        "../scripts/write_statistics.py"


rule plot_statistics_single:
    input:
        **{
            f"{csv}": RESULTS
            + "statistics/csv/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}/country_{country}/{carrier}_"
            + f"{csv}.csv"
            for carrier in config["plotting"].get("carriers", "all")
            for csv in STATISTICS
        },
    output:
        **{
            f"{plot}": RESULTS
            + "statistics/figures/single/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}/country_{country}/{carrier}_"
            + f"{plot}.pdf"
            for carrier in config["plotting"].get("carriers", "all")
            for plot in STATISTICS
        },
        barplots_touch=RESULTS
        + "statistics/figures/single/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}/country_{country}/.statistics_{carrier}_plots",
    log:
        RESULTS
        + "logs/plot_statistics_single/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_country-{country}_carrier-{carrier}.log",
    params:
        plotting=config["plotting"],
        statistics=STATISTICS,
    script:
        "../scripts/plot_statistics_single.py"


rule plot_statistics_comparison:
    input:
        expand(
            RESULTS
            + "statistics/csv/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}/country_{country}/{carrier}_{csv}.csv",
            **config["scenario"],
            csv=STATISTICS,
            allow_missing=True,
        ),
    output:
        **{
            f"{plot}": RESULTS
            + "statistics/figures/comparison/country_{country}/{carrier}_"
            + f"{plot}.pdf"
            for carrier in config["plotting"].get("carriers", "all")
            for plot in STATISTICS
        },
        barplots_touch=RESULTS
        + "statistics/figures/comparison/country_{country}/.statistics_{carrier}_plots",
    log:
        RESULTS
        + "logs/plot_statistics_comparison/country-{country}_carrier-{carrier}.log",
    params:
        plotting=config["plotting"],
        statistics=STATISTICS,
    script:
        "../scripts/plot_statistics_comparison.py"


rule plot_base_statistics:
    input:
        network=RESULTS + "networks/base_s_{clusters}_elec_{opts}.nc",
    output:
        **{
            f"{plot}_bar": RESULTS
            + f"figures/statistics/{plot}_bar/wildcards-{{clusters}}_elec_{{opts}}.pdf"
            for plot in STATISTICS_BARPLOTS
        },
        barplots_touch=RESULTS
        + "figures/statistics/.plots_wildcards-{clusters}_elec_{opts}",
    params:
        plotting=config_provider("plotting"),
        barplots=STATISTICS_BARPLOTS,
    message:
        "Plotting base scenario statistics for {wildcards.clusters} clusters and {wildcards.opts} electric options"
    script:
        scripts("plot_statistics.py")


rule build_ambient_air_temperature_yearly_average:
    input:
        cutout=lambda w: input_cutout(w),
        regions_onshore=resources("regions_onshore_base_s_{clusters}.geojson"),
    output:
        average_ambient_air_temperature=resources(
            "temp_ambient_air_base_s_{clusters}_temporal_aggregate.nc"
        ),
    log:
        logs("build_ambient_air_temperature_yearly_average/base_s_{clusters}.log"),
    benchmark:
        benchmarks("build_ambient_air_temperature_yearly_average/base_s_{clusters}")
    threads: 1
    resources:
        mem_mb=get_memory(5000),
    script:
        scripts("build_ambient_air_temperature_yearly_average.py")


rule plot_cop_profiles:
    input:
        cop_profiles=resources("cop_profiles_base_s_{clusters}_{planning_horizons}.nc"),
    output:
        html=RESULTS
        + "figures/heat_sources/cop_profiles/wildcards-{clusters}_{planning_horizons}.html",
    log:
        logs("plot_cop_profiles/s_{clusters}_{planning_horizons}.log"),
    benchmark:
        benchmarks("plot_cop_profiles/s_{clusters}_{planning_horizons}")
    resources:
        mem_mb=get_memory(10000),
    script:
        scripts("plot_cop_profiles.py")


rule plot_interactive_bus_balance:
    input:
        network=RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
        rc="matplotlibrc",
    output:
        directory=directory(
            RESULTS
            + "figures/balances/buses/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        ),
    log:
        logs(
            "plot_interactive_bus_balance/s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.log"
        ),
    benchmark:
        benchmarks(
            "plot_interactive_bus_balance/s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}"
        )
    resources:
        mem_mb=get_memory(20000),
    params:
        plotting=config_provider("plotting"),
        snapshots=config_provider("snapshots"),
        drop_leap_day=config_provider("enable", "drop_leap_day"),
        bus_name_pattern=config_provider(
            "plotting", "interactive_bus_balance", "bus_name_pattern"
        ),
        country=config_provider("focus_country"),
    script:
        scripts("plot_interactive_bus_balance.py")
