# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Plot the features every near optimal pathway was measured for.

Three views of the same summary, see `make_pathway_summary`, each drawn per group of
`mga: feature_groups:` so that a figure holds features of a kind and the pathways of
the objectives searching along them:

* the pathway of every feature on its own, compared over the objectives and over the
  slacks the way `plot_pathways` compares a technology, plus the envelope the
  objectives span around the cost optimal pathway at every slack,
* all features of one planning horizon at once, as a heatmap over the scenarios and as
  a line per scenario through the range of every feature,
* the same two plots over the pathways reduced to one value per feature.

Features carry incomparable units, so the two plots holding them side by side place a
scenario in the range the study spans for that feature rather than showing the value
itself: the lowest value a feature takes is at zero, the highest at one, and the cost
optimal pathway sits somewhere in between. What a cell or a vertex is worth in its own
unit is written next to it.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from scripts._helpers import configure_logging, set_scenario_config
from scripts.mga.naming import (
    parse_feature,
    parse_measure,
)
from scripts.mga.plot import (
    DEFAULT_LEGEND,
    finalize,
    objective_styles,
    panel_grid,
    plot_comparison,
    reset,
    slack_style,
)
from scripts.mga.registry import variant_name
from scripts.mga.study import (
    COST_OPTIMAL,
    Study,
    by_scenario,
    feature_groups,
    objective_groups,
    read_features,
    scenario_frame,
    slack_label,
)
from scripts.mga.units import (
    feature_labels,
    feature_units,
    magnitude,
    normalized,
    scale_label,
    scales,
)

logger = logging.getLogger(__name__)
plt.switch_backend("Agg")
plt.style.use("bmh")

RANGE_CMAP = "viridis"
RANGE_LABEL = "position in the near optimal range"

AGGREGATIONS = {
    "mean": lambda pathway: pathway.mean(axis="columns"),
    "final": lambda pathway: pathway.iloc[:, -1],
}


def plot_heatmap(
    frame: pd.DataFrame,
    units: dict[str, str],
    title: str,
    save_dir: Path,
    filename: str,
):
    """All features of all scenarios at once, coloured by where they sit in range."""
    position = normalized(frame)
    values = frame.div(scales(frame), axis="columns")
    n_rows, n_cols = frame.shape

    fig, ax = plt.subplots(
        figsize=(max(9.0, 0.85 * n_cols + 5), max(4.0, 0.4 * n_rows + 3)),
        layout="constrained",
    )
    ax.grid(False)
    mesh = ax.imshow(
        np.ma.masked_invalid(position.to_numpy()),
        cmap=plt.get_cmap(RANGE_CMAP).with_extremes(bad="0.85"),
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    for (i, j), share in np.ndenumerate(position.to_numpy()):
        value = values.iat[i, j]
        if not np.isfinite(value):
            continue
        ax.text(
            j,
            i,
            f"{value:.3g}",
            ha="center",
            va="center",
            fontsize="xx-small",
            color="white" if np.isfinite(share) and share < 0.55 else "black",
        )

    # An objective drives the feature it names, which is where the range ends
    for i, scenario in enumerate(frame.index):
        feature = variant_name(parse_feature(scenario), parse_measure(scenario))
        if scenario != COST_OPTIMAL and feature in frame.columns:
            ax.add_patch(
                Rectangle(
                    (frame.columns.get_loc(feature) - 0.5, i - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="crimson",
                    linewidth=1.5,
                )
            )

    if frame.index[0] == COST_OPTIMAL:
        ax.axhline(0.5, color="black", linewidth=1.2)

    ax.set_xticks(
        range(n_cols),
        feature_labels(frame, units),
        rotation=40,
        ha="right",
        rotation_mode="anchor",
        fontsize="small",
    )
    ax.set_yticks(range(n_rows), frame.index, fontsize="small")
    ax.set_title(title)

    bar = fig.colorbar(mesh, ax=ax, ticks=[0, 1], pad=0.02)
    bar.ax.set_yticklabels(["min", "max"])
    bar.set_label(RANGE_LABEL)

    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / filename)
    plt.close(fig)


def plot_parallel(
    frame: pd.DataFrame,
    units: dict[str, str],
    title: str,
    save_dir: Path,
    filename: str,
):
    """One line per scenario through the range of every feature."""
    position = normalized(frame)
    # A feature the study cannot move sits in the middle of its range rather than
    # nowhere, while a value it could not measure breaks the line of its scenario
    position = position.mask(position.isna() & frame.notna(), 0.5)
    values = frame.div(scales(frame), axis="columns")
    x = np.arange(frame.shape[1])
    styles = objective_styles([s for s in frame.index if s != COST_OPTIMAL])

    fig, ax = plt.subplots(
        figsize=(max(10.0, 0.7 * frame.shape[1] + 4), 7.5), layout="constrained"
    )
    for vertex in x:
        ax.axvline(vertex, color="0.5", linewidth=0.8, zorder=0)

    for scenario, row in position.iterrows():
        style = (
            {"color": "black", "linewidth": 2.5, "zorder": 3}
            if scenario == COST_OPTIMAL
            else {**styles[scenario], "alpha": 0.85}
        )
        ax.plot(x, row.to_numpy(), marker="o", markersize=4, label=scenario, **style)

    # What the two ends of every axis are worth in the unit of the feature
    for vertex, feature in zip(x, frame.columns):
        for value, y, va in (
            (values[feature].max(), 1.03, "bottom"),
            (values[feature].min(), -0.03, "top"),
        ):
            ax.annotate(
                f"{value:.3g}", (vertex, y), ha="center", va=va, fontsize="xx-small"
            )

    ax.set_xticks(
        x,
        feature_labels(frame, units),
        rotation=40,
        ha="right",
        rotation_mode="anchor",
        fontsize="small",
    )
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylim(-0.18, 1.18)
    ax.set_yticks([0, 1], ["min", "max"])
    ax.set_ylabel(RANGE_LABEL)
    ax.set_title(title)
    fig.legend(fontsize="small", **DEFAULT_LEGEND)

    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / filename)
    plt.close(fig)


def plot_range(
    figure,
    x,
    y_default,
    y_mga,
    slacks,
    slack_range,
    title,
    ylabel,
    save_dir: Path,
    filename,
):
    """The envelope the objectives span around the cost optimal pathway, per slack."""
    fig, axes = reset(figure)
    ax = axes[0]

    for slack in slacks:
        band = np.array([y for (_, s), y in y_mga.items() if s == slack])
        if not band.size:
            continue
        ax.fill_between(
            x,
            band.min(axis=0),
            band.max(axis=0),
            alpha=0.4,
            label=slack_label(slack),
            **slack_style(slack, slack_range),
        )

    # What no slack of the study moves is drawn over itself, see `plot_comparison`
    for y in y_default.values():
        ax.plot(x, y, marker="x", color="black", label=COST_OPTIMAL, zorder=3)

    finalize(fig, axes, title, ylabel, save_dir, filename)


def plot_features(
    features: pd.DataFrame,
    units: dict[str, str],
    groups_config: dict,
    region: str,
    save_path: Path,
):
    """Plot every view of the features of one region, keyed by its subdirectory."""
    study = Study.spanned_by(features.columns)
    if not study.spans_alternatives:
        logger.warning("No near optimal pathways found, skipping the feature plots.")
        return

    scenarios = by_scenario(features, study.horizons)
    groups = feature_groups(groups_config, features.index)
    objectives = objective_groups(study.objectives, groups)

    obj_figure = panel_grid(len(study.slacks))
    slack_figures = {group: panel_grid(len(held)) for group, held in objectives.items()}
    range_figure = panel_grid(1, figsize=(10, 5))

    for run in study.runs:
        run_str = "_".join(run)
        optimal, mga = study.pathways(scenarios, run)

        y_default = {slack: frame.to_numpy() for slack, frame in optimal.items()}
        y_mga = {key: frame.to_numpy() for key, frame in mga.items()}

        for feature in dict.fromkeys(f for held in groups.values() for f in held):
            logger.info(f"Plotting the pathways of {feature} in {region}")
            i = features.index.get_loc(feature)

            # One scale for every panel of the feature, taken over all its pathways
            exponent = magnitude(features.iloc[i])
            unit = scale_label(exponent, units.get(feature))
            scale = 10.0**exponent

            y = {slack: values[i] / scale for slack, values in y_default.items()}
            bands = {key: values[i] / scale for key, values in y_mga.items()}
            title = f"{feature} - {region}"
            ylabel = f"{feature} [{unit}]" if unit else feature
            filename = f"{run_str}-{feature}_{region}.png"

            for group, held in objectives.items():
                plot_comparison(
                    obj_figure,
                    slack_figures[group],
                    study.x,
                    y,
                    {key: band for key, band in bands.items() if key[0] in held},
                    held,
                    study.slacks,
                    study.slack_range,
                    title,
                    ylabel,
                    save_path / "pathways",
                    filename,
                    group,
                )
            plot_range(
                range_figure,
                study.x,
                y,
                bands,
                study.slacks,
                study.slack_range,
                title,
                ylabel,
                save_path / "pathways" / "range",
                filename,
            )

        # A horizon of its own is read off the pathway the way an aggregate reduces it
        reductions = {
            horizon: (lambda pathway, h=horizon: pathway[h])
            for horizon in study.horizons
        }
        for slack in study.slacks:
            for label, aggregate in (AGGREGATIONS | reductions).items():
                logger.info(f"Comparing all features of {region} at s={slack}, {label}")

                frame = scenario_frame(
                    scenarios, run, slack, study.objectives, aggregate
                )
                view = "horizons" if label in reductions else "aggregated"
                filename = f"{run_str}-s{slack}_{label}_{region}.png"

                for group, held in groups.items():
                    title = " - ".join(
                        filter(None, (region, slack_label(slack), label, group))
                    )
                    plot_heatmap(
                        frame[held],
                        units,
                        title,
                        save_path / view / "heatmap" / group,
                        filename,
                    )
                    plot_parallel(
                        frame[held],
                        units,
                        title,
                        save_path / view / "parallel" / group,
                        filename,
                    )

    for fig, _ in (obj_figure, *slack_figures.values(), range_figure):
        plt.close(fig)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "plot_features",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    # Currently, breaks for default (intended)
    region = snakemake.params.country

    plot_features(
        features=read_features(snakemake.input.features, region),
        units=feature_units(snakemake.params.features),
        groups_config=snakemake.params.groups,
        region=region,
        save_path=Path(snakemake.output.features),
    )
