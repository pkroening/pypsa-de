# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import copy
from collections.abc import Callable
from functools import partial, lru_cache

import os, sys, glob
import requests

import pandas as pd
import json
import yaml

path = workflow.source_path("../scripts/_helpers.py")
sys.path.insert(0, os.path.dirname(path))

from scripts._helpers import update_config_from_wildcards, load_data_versions
from scripts.mga.naming import mga_wildcards, parse_mga_wildcard
from scripts.mga.registry import get_objective_weights
from snakemake.utils import update_config


def get_config(config, keys, default=None):
    """Retrieve a nested value from a dictionary using a tuple of keys."""
    value = config
    for key in keys:
        if isinstance(value, list):
            value = value[key]
        else:
            value = value.get(key, default)
        if value == default:
            return default
    return value


def merge_configs(base_config, scenario_config):
    """Merge base config with a specific scenario without modifying the original."""
    merged = copy.deepcopy(base_config)
    update_config(merged, scenario_config)
    return merged


@lru_cache
def scenario_config(scenario_name):
    """Retrieve a scenario config based on the overrides from the scenario file."""
    return merge_configs(config, scenarios[scenario_name])


def static_getter(wildcards, keys, default):
    """Getter function for static config values."""
    config_with_wildcards = update_config_from_wildcards(
        config, wildcards, inplace=False
    )
    return get_config(config_with_wildcards, keys, default)


def dynamic_getter(wildcards, keys, default):
    """Getter function for dynamic config values based on scenario."""
    if "run" not in wildcards.keys():
        return get_config(config, keys, default)
    scenario_name = wildcards.run
    if scenario_name not in scenarios:
        raise ValueError(
            f"Scenario {scenario_name} not found in file {config['run']['scenarios']['file']}."
        )
    config_with_scenario = scenario_config(scenario_name)
    config_with_wildcards = update_config_from_wildcards(
        config_with_scenario, wildcards, inplace=False
    )
    return get_config(config_with_wildcards, keys, default)


def config_provider(*keys, default=None):
    """Dynamically provide config values based on 'run' -> 'name'.

    Usage in Snakemake rules would look something like:
    params:
        my_param=config_provider("key1", "key2", default="some_default_value")
    """
    # Using functools.partial to freeze certain arguments in our getter functions.
    if config["run"].get("scenarios", {}).get("enable", False):
        return partial(dynamic_getter, keys=keys, default=default)
    else:
        return partial(static_getter, keys=keys, default=default)


def scenario_wildcards(*exclude):
    """
    Scenario wildcards, the two axes of the mga study replaced by the `{mga}` wildcard.

    An objective and a slack name one run together, so they are crossed into the one
    wildcard the results carry rather than expanded over separately. The wildcards are
    the ones the summaries read the results back under, empty for the cost optimal
    pathway, see `mga_wildcards`.
    """
    exclude = ("alternative_objectives", "slack", *exclude)
    swc = {k: v for k, v in config["scenario"].items() if k not in exclude}
    swc["mga"] = list(mga_wildcards(config["scenario"]).values())

    return swc


def mga_run_wildcards(w):
    """Getter for the `{mga}` wildcard of every run, see `mga_wildcards`."""
    return mga_wildcards(config_provider("scenario", default={})(w))


NETWORK = (
    RESULTS
    + "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}{mga}.nc"
)


def solved_network(**wildcards) -> bool:
    """Whether one network of the study was solved, see `solve_sector_network_myopic`."""
    return Path(NETWORK.format(**wildcards)).exists()


def study_files(pattern: str, w, per_horizon: bool = True) -> list[str]:
    """
    Every file of the study a collector reads, the ones that did not solve left out.

    A pathway of the study can turn infeasible, a horizon of it reaching no net zero
    within its cost bound, and a snakemake job runs only once every input it names
    exists. Asked to, see `run: skip_unsolved`, the collectors of the study leave what
    did not solve out of the DAG rather than waiting on it; what they collected is
    written down beside the summary, see `make_global_summary`, so that a study can be
    read for what it holds and the pathways can be named in the config once it is final.

    A rule writing one file per planning horizon keeps the horizons that solved and a
    rule writing a whole pathway at once, see `evaluate_features`, only a pathway that
    solved throughout.

    The switch is off by default: a first run of the workflow holds nothing yet, and
    what a study is made of should not depend on when its DAG was built.

    Parameters
    ----------
    pattern : str
        Path of the file, in the wildcards of the study
    w : snakemake.io.Wildcards
        Wildcards of the collecting rule
    per_horizon : bool
        Whether the rule writes one file per planning horizon

    Returns
    -------
    list[str]
        Path per run of the study
    """
    scenario = config_provider("scenario", default={})(w)
    skip = config_provider("run", "skip_unsolved", default=False)(w)
    horizons = scenario["planning_horizons"]
    run = {"run": w.run} if "run" in w.keys() else {}

    files = []
    for cluster in scenario["clusters"]:
        for opt in scenario["opts"]:
            for sector_opt in scenario["sector_opts"]:
                for mga in mga_wildcards(scenario).values():
                    wildcards = dict(
                        clusters=cluster,
                        opts=opt,
                        sector_opts=sector_opt,
                        mga=mga,
                        **run,
                    )
                    solved = [
                        horizon
                        for horizon in horizons
                        if not skip
                        or solved_network(planning_horizons=horizon, **wildcards)
                    ]

                    if per_horizon:
                        files += [
                            pattern.format(planning_horizons=horizon, **wildcards)
                            for horizon in solved
                        ]
                    elif len(solved) == len(horizons):
                        files.append(pattern.format(**wildcards))

    return files


def mga_objective_weights(w):
    """
    Getter for the carrier weights of the objective one run searches along.

    A rule solving an mga run names the objective in a wildcard of its own, one reading
    a solved network back reads it off the `{mga}` wildcard. Passing the weights of the
    one objective rather than the whole mga config keeps a run from depending on what
    the others are searched along.
    """
    alternative_objective = (
        w.alternative_objectives
        if "alternative_objectives" in w.keys()
        else parse_mga_wildcard(w.mga)[0]
    )
    if not alternative_objective:
        return {}

    return get_objective_weights(
        config_provider("mga", default={})(w), alternative_objective
    )


def dataset_version(name: str, **dataset_config_overrides: str) -> pd.Series:
    """
    Return the dataset version information and url for a given dataset name.

    The dataset name is used to determine the source and version of the dataset from the configuration.
    Then the 'data/versions.csv' file is queried to find the matching dataset entry.

    Parameters
    ----------
    name : str
        The name of the dataset to retrieve version information for.
    **dataset_config_overrides : str
        entries to override the dataset config for the given `name`.

    Returns
    -------
    pd.Series
        A pandas Series containing the dataset version information, including source, version, tags, and URL
    """
    dataset_config = {**config["data"][name], **dataset_config_overrides}
    data_version_files = config["data"]["version_files"]

    data_versions = load_data_versions(
        *(
            (PROJ_DIR / path if not (path := Path(file)).is_absolute() else path)
            for file in data_version_files
        )
    )

    dataset = data_versions.loc[
        (data_versions["dataset"] == name)
        & (data_versions["source"] == dataset_config["source"])
        & (data_versions["supported"])  # Limit to supported versions only
        & (
            data_versions["version"] == dataset_config["version"]
            if "latest" != dataset_config["version"]
            else True
        )
        & (data_versions["latest"] if "latest" == dataset_config["version"] else True)
    ]

    if dataset.empty:
        raise ValueError(
            f"Dataset '{name}' with source '{dataset_config['source']}' for '{dataset_config['version']}' not found in {data_version_files}."
        )

    # Return single-row DataFrame as a Series
    dataset = dataset.squeeze()

    # Generate output folder path in the `data` directory
    dataset["folder"] = Path(
        "data", name, dataset["source"], dataset["version"]
    ).as_posix()

    return dataset


def solver_threads(w):
    solver_options = config_provider("solving", "solver_options")(w)
    option_set = config_provider("solving", "solver", "options")(w)
    solver_option_set = solver_options[option_set]
    threads = solver_option_set.get("threads") or solver_option_set.get("Threads") or 4
    return threads


def memory(w):
    factor = 3.0
    for o in w.opts.split("-"):
        m = re.match(r"^(\d+)h$", o, re.IGNORECASE)
        if m is not None:
            factor /= int(m.group(1))
            break
    for o in w.opts.split("-"):
        m = re.match(r"^(\d+)seg$", o, re.IGNORECASE)
        if m is not None:
            factor *= int(m.group(1)) / 8760
            break
    if w.clusters == "all" or w.clusters == "adm":
        return int(factor * (18000 + 180 * 4000))
    else:
        return int(factor * (10000 + 195 * int(w.clusters)))


def get_memory(base_memory: int | Callable, partition: str = "c23ms"):
    mem_per_core = {"c23ms": 2540, "c23mm": 5210}  # MiB
    if partition not in mem_per_core:
        raise ValueError(f"Partition {partition} is not supported by get_memory().")
    mem_per_core = mem_per_core[partition]

    def mem(wildcards, threads, attempt):
        mem_b = base_memory(wildcards) if callable(base_memory) else base_memory

        # base: round up on a multiple of the partition's memory per core
        mem_b = mem_per_core * -(-mem_b // mem_per_core)
        # cpus: cpus-per-task is equivalent to threads in Snakemake
        mem_t = mem_per_core * threads
        # # attempt (starting from 1): increase linearly
        # mem_a = (attempt - 0.4) * max(mem_b, mem_t)

        return int(max(mem_b, mem_t))  # mem_a

    return mem


def input_custom_extra_functionality(w):
    path = config_provider(
        "solving", "options", "custom_extra_functionality", default=False
    )(w)
    if path:
        return os.path.join(os.path.dirname(workflow.snakefile), path)
    return []


def output_model(path_template):
    def _output_model(w):
        if config_provider("solving", "options", "store_model")(w):
            return path_template.format(**dict(w))
        return []

    return _output_model


def solved_previous_horizon(w):
    planning_horizons = config_provider("scenario", "planning_horizons")(w)
    i = planning_horizons.index(int(w.planning_horizons))
    planning_horizon_p = str(planning_horizons[i - 1])

    return (
        RESULTS
        + "networks/base_s_{clusters}_{opts}_{sector_opts}_"
        + planning_horizon_p
        + w.mga
        + ".nc"
    )


def prepared_network(w, regionalise=True, modify=True):
    # the variants below come together in the modified network
    if modify:
        return resources(
            "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}_modified.nc"
        )

    regional = regionalise and config_provider("sector", "regionalise_eu_buses")(w)
    extended = (
        config_provider("sector", "district_heating", "subnodes", "enable")(w)
        and not regional
    )

    return resources(
        "networks/base"
        + ("-extended" if extended else "")
        + "_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}"
        + ("_regional" if regional else "")
        + ".nc"
    )


def input_cutout(wildcards, cutout_names="default"):

    cutouts_path = dataset_version("cutout")["folder"]

    if cutout_names == "default":
        cutout_names = config_provider("atlite", "default_cutout")(wildcards)

    if isinstance(cutout_names, list):
        return [f"{cutouts_path}/{cn}.nc" for cn in cutout_names]
    else:
        return f"{cutouts_path}/{cutout_names}.nc"
