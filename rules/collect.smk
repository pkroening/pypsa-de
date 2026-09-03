# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT


localrules:
    all,
    cluster_networks,
    prepare_elec_networks,
    prepare_sector_networks,
    solve_elec_networks,
    solve_sector_networks,


rule process_costs:
    input:
        lambda w: (
            expand(
                resources(
                    f"costs_{config_provider('costs', 'year')(w)}_processed.csv"
                ),
                run=config["run"]["name"],
            )
            if config_provider("foresight")(w) == "overnight"
            else expand(
                resources("costs_{planning_horizons}_processed.csv"),
                **config["scenario"],
                run=config["run"]["name"],
            )
        ),


rule cluster_networks:
    input:
        expand(
            resources("networks/base_s_{clusters}.nc"),
            **config["scenario"],
            run=config["run"]["name"],
        ),
    message:
        "Collecting clustered network files"


rule prepare_elec_networks:
    input:
        expand(
            resources("networks/base_s_{clusters}_elec_{opts}.nc"),
            **config["scenario"],
            run=config["run"]["name"],
        ),
    message:
        "Collecting prepared electricity network files"


rule prepare_sector_networks:
    input:
        lambda w: expand(
            resources(
                "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}"
                + (
                    "_regional"
                    if config_provider("sector", "regionalise_eu_buses")(w)
                    else ""
                )
                + ".nc"
            ),
            **config["scenario"],
            run=config["run"]["name"],
        ),
    message:
        "Collecting prepared sector-coupled network files"


rule solve_elec_networks:
    input:
        expand(
            RESULTS + "networks/base_s_{clusters}_elec_{opts}.nc",
            **config["scenario"],
            run=config["run"]["name"],
        ),
    message:
        "Collecting solved electricity network files"


rule solve_sector_networks:
    input:
        expand(
            RESULTS
            + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc",
            **scenario_wildcards(),
            run=config["run"]["name"],
        ),
    message:
        "Collecting solved sector-coupled network files"


rule solve_sector_networks_perfect:
    input:
        expand(
            RESULTS
            + "figures/networks/power/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.pdf",
            **scenario_wildcards(),
            run=config["run"]["name"],
        ),
    message:
        "Collecting solved sector-coupled network files with perfect foresight"


def balance_map_paths(kind, w):
    """
    kind = "static" or "interactive"
    """
    cfg_key = "balance_map" if kind == "static" else "balance_map_interactive"

    return expand(
        RESULTS
        + f"figures/balances/maps/{kind}/wildcards-{{clusters}}_{{opts}}_{{sector_opts}}_{{planning_horizons}}{{mga}}_{{carrier}}"
        f".{'pdf' if kind == 'static' else 'html'}",
        **scenario_wildcards(),
        run=config["run"]["name"],
        carrier=config_provider("plotting", cfg_key, "bus_carriers")(w),
    )


rule plot_balance_maps:
    input:
        static=lambda w: balance_map_paths("static", w),
        interactive=lambda w: balance_map_paths("interactive", w),
    message:
        "Plotting energy balance maps"


rule plot_balance_maps_static:
    input:
        lambda w: balance_map_paths("static", w),


rule plot_balance_maps_interactive:
    input:
        lambda w: balance_map_paths("interactive", w),


rule plot_power_networks_clustered:
    input:
        expand(
            resources("maps/power-network-s-{clusters}.pdf"),
            **config["scenario"],
            run=config["run"]["name"],
        ),
    message:
        "Plotting clustered power network topology"
