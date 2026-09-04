# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import copy
from pathlib import Path
import yaml
from shutil import copyfile, move, rmtree, unpack_archive
from dotenv import load_dotenv
from snakemake.utils import min_version, update_config

load_dotenv()

min_version("8.11")

from scripts._helpers import (
    get_rdir,
    get_scenarios,
    get_shadow,
    path_provider,
    script_path_provider,
)
from scripts.lib.validation.config import validate_config


configfile: "config/config.default.yaml"
configfile: "config/plotting.default.yaml"
configfile: "config/config.de.yaml"
configfile: "config/config.mga.yaml"


if Path("config/config.yaml").exists():

    configfile: "config/config.yaml"


validate_config(config)

run = config["run"]
scenarios = get_scenarios(run)

for scenario_name, scenario_overrides in scenarios.items():
    merged = copy.deepcopy(config)
    update_config(merged, scenario_overrides)
    try:
        validate_config(merged)
    except Exception as e:
        raise ValueError(
            f"Scenario '{scenario_name}' failed config validation: {e}"
        ) from e

RDIR = get_rdir(run)
PROJ_DIR = Path(workflow.snakefile).parent

shadow_config = get_shadow(run)

policy = run["shared_resources"]["policy"]
exclude = run["shared_resources"]["exclude"]

shared_resources = run["shared_resources"]["policy"]
exclude_from_shared = run["shared_resources"]["exclude"]
logs = path_provider("logs/", RDIR, shared_resources, exclude_from_shared)
benchmarks = path_provider("benchmarks/", RDIR, shared_resources, exclude_from_shared)
resources = path_provider("resources/", RDIR, shared_resources, exclude_from_shared)
scripts = script_path_provider(PROJ_DIR)

RESULTS = "results/" + RDIR
workflow.default_target = config["run"]["default_target_rule"]


localrules:
    purge,


wildcard_constraints:
    clusters="[0-9]+(m|c)?|all|adm",
    opts=r"[-+a-zA-Z0-9\.]*",
    sector_opts=r"[-+a-zA-Z0-9\.\s]*",
    planning_horizons=r"[0-9]{4}",
    alternative_objectives=r"(min|max)-[\w\.]+",
    slack=r"[0-9\.]+",
    mga=r"(_(min|max)-[\w\.]+_[0-9\.]+)?",


include: "rules/common.smk"


# Data constants
OSM_DATASET = dataset_version("osm")


include: "rules/collect.smk"
include: "rules/retrieve.smk"
include: "rules/build_electricity.smk"
include: "rules/build_sector.smk"
include: "rules/solve_electricity.smk"
include: "rules/postprocess.smk"
include: "rules/development.smk"


if config["foresight"] == "overnight":

    include: "rules/solve_overnight.smk"


if config["foresight"] == "myopic":

    include: "rules/solve_myopic.smk"


if config["foresight"] == "perfect":

    include: "rules/solve_perfect.smk"


include: "rules/pypsa-de/retrieve.smk"
include: "rules/pypsa-de/modifications.smk"
include: "rules/pypsa-de/reporting.smk"


rule all:
    input:
        # Workflow:
        expand(RESULTS + "workflow/config.yaml", run=config["run"]["name"]),
        expand(RESULTS + "workflow/dag_rulegraph.svg", run=config["run"]["name"]),
        expand(RESULTS + "workflow/dag_filegraph.svg", run=config["run"]["name"]),
        # Summary:
        expand(RESULTS + "figures/costs/summary.pdf", run=config["run"]["name"]),
        lambda w: expand(
            (
                RESULTS + "csvs/costs_cumulative.csv"
                if config_provider("foresight")(w) == "myopic"
                else []
            ),
            run=config["run"]["name"],
        ),
        # Networks:
        expand(
            resources("maps/power-network.pdf"),
            run=config["run"]["name"],
        ),
        expand(
            resources("maps/power-network-s-{clusters}.pdf"),
            run=config["run"]["name"],
            **config["scenario"],
        ),
        expand(
            RESULTS
            + "figures/networks/power/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.pdf",
            run=config["run"]["name"],
            **scenario_wildcards(),
        ),
        lambda w: expand(
            (
                RESULTS
                + "figures/networks/hydrogen/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.pdf"
                if config_provider("sector", "H2_network")(w)
                else []
            ),
            run=config["run"]["name"],
            **scenario_wildcards(),
        ),
        lambda w: expand(
            (
                RESULTS
                + "figures/networks/gas/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.pdf"
                if config_provider("sector", "gas_network")(w)
                else []
            ),
            run=config["run"]["name"],
            **scenario_wildcards(),
        ),
        # Heat sources:
        # Explicitly list heat source types for temperature maps
        lambda w: expand(
            (
                RESULTS
                + "figures/heat_sources/maps/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_river_water-temperature.html"
                if config_provider("plotting", "enable_heat_source_maps")(w)
                and "river_water"
                in config_provider("sector", "heat_pump_sources", "urban central")(w)
                else []
            ),
            **config["scenario"],
            run=config["run"]["name"],
        ),
        lambda w: expand(
            (
                RESULTS
                + "figures/heat_sources/maps/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_sea_water-temperature.html"
                if config_provider("plotting", "enable_heat_source_maps")(w)
                and "sea_water"
                in config_provider("sector", "heat_pump_sources", "urban central")(w)
                else []
            ),
            **config["scenario"],
            run=config["run"]["name"],
        ),
        lambda w: expand(
            (
                RESULTS
                + "figures/heat_sources/maps/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_ambient_air-temperature.html"
                if config_provider("plotting", "enable_heat_source_maps")(w)
                and "air"
                in config_provider("sector", "heat_pump_sources", "urban central")(w)
                else []
            ),
            **config["scenario"],
            run=config["run"]["name"],
        ),
        # Only river_water has energy maps
        lambda w: expand(
            (
                RESULTS
                + "figures/heat_sources/maps/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}_river_water-energy.html"
                if config_provider("plotting", "enable_heat_source_maps")(w)
                and "river_water"
                in config_provider("sector", "heat_pump_sources", "urban central")(w)
                else []
            ),
            **config["scenario"],
            run=config["run"]["name"],
        ),
        # expand(
        #     RESULTS
        #     + "figures/heat_sources/cop_profiles/wildcards-{clusters}_{planning_horizons}.html",
        #     run=config["run"]["name"],
        #     **config["scenario"],
        # ),
        # Balances:
        expand(
            RESULTS
            + "figures/balances/timeseries/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}",
            run=config["run"]["name"],
            **scenario_wildcards(),
        ),
        # Every interactive HTML inlines its own multi-MB JS bundle:
        # expand(
        #     RESULTS
        #     + "figures/balances/buses/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}",
        #     run=config["run"]["name"],
        #     **scenario_wildcards(),
        # ),
        # lambda w: balance_map_paths("static", w),
        # lambda w: balance_map_paths("interactive", w),
        # Heat maps:
        expand(
            RESULTS
            + "figures/heatmaps/wildcards-{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}",
            run=config["run"]["name"],
            **scenario_wildcards(),
        ),
        # Thesis additions
        expand(RESULTS + "csvs/constraints.csv", run=config["run"]["name"]),
        expand(RESULTS + "csvs/cost_recovery.csv", run=config["run"]["name"]),
        expand(RESULTS + "figures/costs/pathways", run=config["run"]["name"]),
        expand(RESULTS + "figures/capacities/pathways", run=config["run"]["name"]),
        lambda w: expand(
            (
                [
                    RESULTS + "figures/features",
                    RESULTS + "figures/projections",
                    RESULTS + "figures/flexibility",
                ]
                if config_provider("mga", "features", default={})(w)
                else []
            ),
            run=config["run"]["name"],
        ),


rule create_scenarios:
    output:
        config["run"]["scenarios"]["file"],
    script:
        "config/create_scenarios.py"


# fmt: off[next]
rule purge:
    run:
        import builtins

        do_purge = builtins.input(
            "Do you really want to delete all generated files?\n"
            "\t* resources\n"
            "\t* results\n"
            "\t* docs\n"
            "Downloaded files are kept.\n"
            "Delete all files in the folders above? [y/N] "
        )
        if do_purge == "y":

            # Remove the directories and recreate them with .gitkeep
            for dir_path in ["resources/", "results/"]:
                rmtree(dir_path, ignore_errors=True)
                Path(dir_path).mkdir(parents=True, exist_ok=True)
                (Path(dir_path) / ".gitkeep").touch()

            rmtree("doc/_build", ignore_errors=True)
            print(
                "Purging all generated resources, results and docs. Downloads are kept."
            )
        else:
            raise Exception(f"Input {do_purge}. Aborting purge.")


rule dump_config:
    """Dump the current Snakemake configuration to a YAML file for graph generation."""
    output:
        config_file=RESULTS + "workflow/config.yaml",
    priority: 101
    run:
        import yaml

        with open(output.config_file, "w") as f:
            yaml.dump(config, f)


rule rulegraph:
    """Generates Rule DAG in DOT, PDF, PNG, and SVG formats using the final configuration."""
    input:
        config_file=rules.dump_config.output.config_file,
    output:
        dot=RESULTS + "workflow/dag_rulegraph.dot",
        pdf=RESULTS + "workflow/dag_rulegraph.pdf",
        png=RESULTS + "workflow/dag_rulegraph.png",
        svg=RESULTS + "workflow/dag_rulegraph.svg",
    priority: 101
    params:
        default_target=workflow.default_target,  # track default target to ensure rule is re-triggered
    message:
        "Creating RULEGRAPH dag in multiple formats using the final configuration."
    shell:
        r"""
        # Generate DOT file using nested snakemake with the dumped final config
        echo "[Rule rulegraph] Using final config file: {input.config_file}"
        snakemake --rulegraph --configfile {input.config_file} --quiet | sed -n "/digraph/,\$p" >{output.dot}

        # Generate visualizations from the DOT file
        if [ -s {output.dot} ]; then

            echo "[Rule rulegraph] Generating PDF from DOT"
            dot -Tpdf -o {output.pdf} {output.dot} || {{ echo "Error: Failed to generate PDF. Is graphviz installed?" >&2; exit 1; }}

            echo "[Rule rulegraph] Generating PNG from DOT"
            dot -Tpng -o {output.png} {output.dot} || {{ echo "Error: Failed to generate PNG. Is graphviz installed?" >&2; exit 1; }}

            echo "[Rule rulegraph] Generating SVG from DOT"
            dot -Tsvg -o {output.svg} {output.dot} || {{ echo "Error: Failed to generate SVG. Is graphviz installed?" >&2; exit 1; }}

            echo "[Rule rulegraph] Successfully generated all formats."
        else
            echo "[Rule rulegraph] Error: Failed to generate valid DOT content." >&2
            exit 1
        fi
        """


rule filegraph:
    """Generates File DAG in DOT, PDF, PNG, and SVG formats using the final configuration."""
    input:
        config_file=rules.dump_config.output.config_file,
    output:
        dot=RESULTS + "workflow/dag_filegraph.dot",
        pdf=RESULTS + "workflow/dag_filegraph.pdf",
        png=RESULTS + "workflow/dag_filegraph.png",
        svg=RESULTS + "workflow/dag_filegraph.svg",
    priority: 101
    params:
        default_target=workflow.default_target,  # track default target to ensure rule is re-triggered
    message:
        "Creating FILEGRAPH dag in multiple formats using the final configuration."
    shell:
        r"""
        # Generate DOT file using nested snakemake with the dumped final config
        echo "[Rule filegraph] Using final config file: {input.config_file}"
        snakemake --filegraph all --configfile {input.config_file} --quiet | sed -n "/digraph/,\$p" >{output.dot}

        # Generate visualizations from the DOT file
        if [ -s {output.dot} ]; then
            echo "[Rule filegraph] Generating PDF from DOT"
            dot -Tpdf -o {output.pdf} {output.dot} || {{ echo "Error: Failed to generate PDF. Is graphviz installed?" >&2; exit 1; }}

            echo "[Rule filegraph] Generating PNG from DOT"
            dot -Tpng -o {output.png} {output.dot} || {{ echo "Error: Failed to generate PNG. Is graphviz installed?" >&2; exit 1; }}

            echo "[Rule filegraph] Generating SVG from DOT"
            dot -Tsvg -o {output.svg} {output.dot} || {{ echo "Error: Failed to generate SVG. Is graphviz installed?" >&2; exit 1; }}

            echo "[Rule filegraph] Successfully generated all formats."
        else
            echo "[Rule filegraph] Error: Failed to generate valid DOT content." >&2
            exit 1
        fi
        """


rule doc:
    output:
        directory("doc/_build"),
    message:
        "Build documentation."
    shell:
        "pixi run build-docs {output} html"


rule sync:
    params:
        cluster=f"{config['remote']['ssh']}:{config['remote']['path']}",
    shell:
        """
        rsync -uvarh --ignore-missing-args --files-from=.sync-send . {params.cluster}
        rsync -uvarh --no-g {params.cluster}/resources . || echo "No resources directory, skipping rsync"
        rsync -uvarh --no-g {params.cluster}/results . || echo "No results directory, skipping rsync"
        rsync -uvarh --no-g {params.cluster}/logs . || echo "No logs directory, skipping rsync"
        """


rule sync_dry:
    params:
        cluster=f"{config['remote']['ssh']}:{config['remote']['path']}",
    shell:
        """
        rsync -uvarh --ignore-missing-args --files-from=.sync-send . {params.cluster} -n
        rsync -uvarh --no-g {params.cluster}/resources . -n || echo "No resources directory, skipping rsync"
        rsync -uvarh --no-g {params.cluster}/results . -n || echo "No results directory, skipping rsync"
        rsync -uvarh --no-g {params.cluster}/logs . -n || echo "No logs directory, skipping rsync"
        """


rule clean:
    message:
        "Remove all build results but keep downloaded data."
    run:
        import shutil

        shutil.rmtree("resources")
        shutil.rmtree("results")
        print("Data downloaded to data/ has not been cleaned.")
