# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config
from scripts.make_global_summary import LEVELS
from scripts.mga.labels import TOTAL
from scripts.mga.plot import (
    finalize,
    panel_grid,
    plot_comparison,
    reset,
)
from scripts.mga.study import (
    Study,
    by_scenario,
    clean_columns,
)

logger = logging.getLogger(__name__)
plt.switch_backend("Agg")
plt.style.use("bmh")

STACKED_LEGEND = {"loc": "outside lower center", "ncol": 6, "fontsize": "small"}


def _country_totals(
    file_path: str,
    n_header: int,
    n_index: int,
    country: str | None,
    levels: list[str],
) -> pd.DataFrame:
    """Sum the rows located in `country` per `levels`, all of them without one."""
    df = pd.read_csv(
        file_path,
        index_col=list(range(n_index)),
        header=list(range(n_header)),
    )
    if country:
        df = df[df.index.get_level_values("location").str.startswith(country)]
    totals = df.groupby(level=levels, sort=False).sum()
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
    country: str | None,
    save_path: Path,
    stacked: bool = False,
):
    """Plot the near optimal pathways of every quantity, keyed by its subdirectory."""
    # the run keeps its directory even where it holds nothing to plot
    save_path.mkdir(parents=True, exist_ok=True)
    region = country or TOTAL

    study = Study.spanned_by(next(iter(quantities.values())).columns)
    if not study.spans_alternatives:
        logger.warning(f"No near optimal solutions found for {prop}, skipping plots.")
        return

    obj_figure = panel_grid(len(study.slacks))
    slack_figure = panel_grid(len(study.objectives))
    stack_figure = panel_grid(1, figsize=(16, 9)) if stacked else None

    for label, totals in quantities.items():
        scenarios = by_scenario(totals, study.horizons)
        save_dir = save_path / label
        ylabel = " ".join(filter(None, (label, prop)))
        stack_labels = [" ".join(row) for row in totals.index]
        stack_colors = plt.cm.tab20(np.linspace(0, 1, len(totals)))

        for run in study.runs:
            run_str = "_".join(run)
            optimal, mga = study.pathways(scenarios, run)

            y_default = {slack: frame.to_numpy() for slack, frame in optimal.items()}
            y_mga = {key: frame.to_numpy() for key, frame in mga.items()}

            for i, row in enumerate(totals.index):
                plot_comparison(
                    obj_figure,
                    slack_figure,
                    study.x,
                    {slack: y[i] for slack, y in y_default.items()},
                    {key: y[i] for key, y in y_mga.items()},
                    study.objectives,
                    study.slacks,
                    study.slack_range,
                    region,
                    ylabel,
                    save_dir,
                    f"{run_str}-{'_'.join(row)}_{region}.png",
                )

            if not stacked:
                continue

            optimum = study.optimum(scenarios, run)
            stacks = {} if optimum is None else {("cost-optimal", "s0"): optimum}
            stacks.update(
                {
                    (objective, f"s{slack}"): frame
                    for (objective, slack), frame in mga.items()
                }
            )
            for (scenario, slack_label), frame in stacks.items():
                _plot_stacked(
                    stack_figure,
                    study.x,
                    frame,
                    stack_labels,
                    stack_colors,
                    f"{region} - {scenario} {slack_label}",
                    ylabel,
                    save_dir / "stacked",
                    f"{run_str}-{scenario}_{slack_label}_{region}.png",
                )

    for fig, _ in filter(None, (obj_figure, slack_figure, stack_figure)):
        plt.close(fig)


def plot_capacities(
    file_path: str, n_header: int, country: str | None, save_path: Path
):
    totals = _country_totals(
        file_path, n_header, 3, country, levels=["component", "carrier"]
    )
    _plot_pathways({"": totals}, "capacities", country, save_path)


def plot_costs(file_path: str, n_header: int, country: str | None, save_path: Path):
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
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    # a study without a country of interest plots the whole network
    country = snakemake.params.country

    n_header = len(LEVELS)

    plot_capacities(
        file_path=snakemake.input.nodal_capacities,
        n_header=n_header,
        country=country,
        save_path=Path(snakemake.output.capacities),
    )

    plot_costs(
        file_path=snakemake.input.nodal_costs,
        n_header=n_header,
        country=country,
        save_path=Path(snakemake.output.costs),
    )
