# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config
from scripts._plot_mga import (
    by_scenario,
    clean_columns,
    finalize,
    panel_grid,
    plot_comparison,
    reset,
)
from scripts.make_global_summary import LEVELS

logger = logging.getLogger(__name__)
plt.switch_backend("Agg")
plt.style.use("bmh")

STACKED_LEGEND = {"loc": "outside lower center", "ncol": 6, "fontsize": "small"}


def _country_totals(
    file_path: str, n_header: int, n_index: int, country: str, levels: list[str]
) -> pd.DataFrame:
    """Sum the rows located in `country` per `levels`."""
    df = pd.read_csv(
        file_path,
        index_col=list(range(n_index)),
        header=list(range(n_header)),
    )
    totals = (
        df[df.index.get_level_values("location").str.startswith(country)]
        .groupby(level=levels, sort=False)
        .sum()
    )
    totals.columns = clean_columns(totals.columns)

    # Technologies absent from the country would only yield flat zero lines
    return totals[(totals != 0).any(axis="columns")]


def _plot_stacked(
    figure, x, frame, labels, colors, title, ylabel, save_dir: Path, filename
):
    """Stacked breakdown over all technologies of a single scenario."""
    fig, axes = reset(figure)
    axes[0].stackplot(x, frame.to_numpy(), labels=labels, colors=colors)
    finalize(fig, axes, title, ylabel, save_dir, filename, legend=STACKED_LEGEND)


def _plot_pathways(
    quantities: dict[str, pd.DataFrame],
    prop: str,
    country: str,
    save_path: Path,
    stacked: bool = False,
):
    """Plot the near optimal pathways of every quantity, keyed by its subdirectory."""
    columns = next(iter(quantities.values())).columns
    runs = columns.droplevel(
        ["planning_horizon", "alternative_objectives", "slack"]
    ).unique()
    horizons = list(columns.get_level_values("planning_horizon").unique())
    x = [int(h) for h in horizons]
    objectives = [
        o for o in columns.get_level_values("alternative_objectives").unique() if o
    ]
    slacks = [s for s in columns.get_level_values("slack").unique() if s]

    if not objectives or not slacks:
        logger.warning(f"No near optimal solutions found for {prop}, skipping plots.")
        return
    slack_range = max(float(s) for s in slacks)

    obj_figure = panel_grid(len(slacks))
    slack_figure = panel_grid(len(objectives))
    stack_figure = panel_grid(1, figsize=(16, 9)) if stacked else None

    for label, totals in quantities.items():
        scenarios = by_scenario(totals, horizons)
        save_dir = save_path / prop / label
        ylabel = " ".join(filter(None, (label, prop)))
        stack_labels = [" ".join(row) for row in totals.index]
        stack_colors = plt.cm.tab20(np.linspace(0, 1, len(totals)))

        for run in runs:
            run_str = "_".join(run)
            default = scenarios.get((*run, "", ""))
            mga = {
                (objective, slack): scenarios[(*run, objective, slack)]
                for objective in objectives
                for slack in slacks
                if (*run, objective, slack) in scenarios
            }

            y_default = None if default is None else default.to_numpy()
            y_mga = {key: frame.to_numpy() for key, frame in mga.items()}

            for i, row in enumerate(totals.index):
                plot_comparison(
                    obj_figure,
                    slack_figure,
                    x,
                    None if y_default is None else y_default[i],
                    {key: y[i] for key, y in y_mga.items()},
                    objectives,
                    slacks,
                    slack_range,
                    country,
                    ylabel,
                    save_dir,
                    f"{run_str}-{'_'.join(row)}_{country}.png",
                )

            if not stacked:
                continue

            stacks = {} if default is None else {("cost-optimal", "s0"): default}
            stacks.update(
                {
                    (objective, f"s{slack}"): frame
                    for (objective, slack), frame in mga.items()
                }
            )
            for (scenario, slack_label), frame in stacks.items():
                _plot_stacked(
                    stack_figure,
                    x,
                    frame,
                    stack_labels,
                    stack_colors,
                    f"{country} - {scenario} {slack_label}",
                    ylabel,
                    save_dir / "stacked",
                    f"{run_str}-{scenario}_{slack_label}_{country}.png",
                )

    for fig, _ in filter(None, (obj_figure, slack_figure, stack_figure)):
        plt.close(fig)


def plot_capacities(file_path: str, n_header: int, country: str, save_path: Path):
    totals = _country_totals(
        file_path, n_header, 3, country, levels=["component", "carrier"]
    )
    _plot_pathways({"": totals}, "capacities", country, save_path)


def plot_costs(file_path: str, n_header: int, country: str, save_path: Path):
    totals = _country_totals(
        file_path, n_header, 4, country, levels=["cost", "component", "carrier"]
    )

    # Not every technology has both cost types
    rows = totals.droplevel("cost").index.unique()
    capital, marginal = (
        totals[totals.index.get_level_values("cost") == cost]
        .droplevel("cost")
        .reindex(rows, fill_value=0.0)
        for cost in ("capital", "marginal")
    )

    _plot_pathways(
        {"capital": capital, "marginal": marginal, "total": capital + marginal},
        "costs",
        country,
        save_path,
        stacked=True,
    )


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "plot_pathways",
            configfiles=[
                "config/myopic-mga/config.default.yaml",
                "config/myopic-mga/config.test.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    # Currently, breaks for default (intended)
    country = snakemake.params.country

    n_header = len(LEVELS)

    save_path = Path(snakemake.output.pathways)

    plot_capacities(
        file_path=snakemake.input.nodal_capacities,
        n_header=n_header,
        country=country,
        save_path=save_path,
    )

    plot_costs(
        file_path=snakemake.input.nodal_costs,
        n_header=n_header,
        country=country,
        save_path=save_path,
    )
