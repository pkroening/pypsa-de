# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Draw the near optimal space the study explored, two features at a time.

One figure per plane a projection space is spanned by, see `projection_spaces`, holding
one panel per planning horizon. Inside a panel the slacks are nested: every pathway
searched at a slack is a point, the convex hull of them is what the study reached at
that slack, and a wider slack reaches around a narrower one. The pathway of the cost
optimum sits somewhere inside.

The outline of the widest slack carries the name of the objective that pulled it there,
so a corner can be read back to the run that found it. What is drawn is an inner
approximation of the space rather than its boundary, see `scripts.mga.hull`.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config
from scripts.mga.hull import (
    dimension_pairs,
    hull_polygon,
    projection,
    projection_spaces,
)
from scripts.mga.plot import (
    COST_OPTIMAL,
    DEFAULT_LEGEND,
    Study,
    by_scenario,
    read_features,
    reset,
    scenario_frame,
    slack_label,
    slack_style,
)
from scripts.mga.units import feature_units, magnitude, scale_label

logger = logging.getLogger(__name__)
plt.switch_backend("Agg")
plt.style.use("bmh")

PANEL_SIZE: tuple[float, float] = (4.2, 4.6)
FILL_ALPHA: float = 0.35
LABEL_OFFSET: float = 6.0
# Room inside the panel for the names the corners are written with
AXES_MARGIN: float = 0.14
# How close two corners sit before they are named together, per diagonal
SAME_CORNER: float = 0.03


def projection_grid(n_panels: int):
    """One roughly square panel per planning horizon, on one pair of axes."""
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(PANEL_SIZE[0] * n_panels + 2, PANEL_SIZE[1]),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    return fig, list(np.atleast_1d(axes))


def clouds_of(
    scenarios: dict[tuple, pd.DataFrame], study: Study, run: tuple
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    The pathways of one run as a point cloud per planning horizon and slack.

    Parameters
    ----------
    scenarios : dict[tuple, pd.DataFrame]
        Feature by horizon frame per scenario, see `by_scenario`
    study : Study
        Axes the summary spans
    run : tuple
        Cluster and options the scenarios belong to

    Returns
    -------
    dict[str, dict[str, pd.DataFrame]]
        Value per scenario and feature, per horizon and slack
    """
    return {
        horizon: {
            slack: scenario_frame(
                scenarios,
                run,
                slack,
                study.objectives,
                lambda pathway, h=horizon: pathway[h],
            )
            for slack in study.slacks
        }
        for horizon in study.horizons
    }


def axis_magnitudes(
    clouds: dict[str, dict[str, pd.DataFrame]], dims: tuple[str, str]
) -> pd.Series:
    """One magnitude per axis, taken over every panel so the panels stay comparable."""
    spanned = pd.concat(
        [
            cloud.reindex(columns=list(dims))
            for by_slack in clouds.values()
            for cloud in by_slack.values()
        ]
    )

    return pd.Series({dim: magnitude(spanned[dim]) for dim in dims})


def plot_projection(
    figure,
    clouds: dict[str, dict[str, pd.DataFrame]],
    dims: tuple[str, str],
    units: dict[str, str],
    slack_range: float,
    title: str,
    save_dir: Path,
    filename: str,
):
    """Draw the hull of every slack, nested, one panel per planning horizon."""
    fig, axes = reset(figure)
    exponents = axis_magnitudes(clouds, dims)
    scales = 10.0**exponents

    for ax, (horizon, by_slack) in zip(axes, clouds.items()):
        ax.set_title(horizon, fontsize="small")
        widest = max(by_slack, key=float)

        for slack, cloud in by_slack.items():
            points = projection(cloud, dims).div(scales)
            if points.empty:
                continue

            outline = hull_polygon(points)
            style = slack_style(slack, slack_range)
            ax.fill(
                outline[dims[0]],
                outline[dims[1]],
                alpha=FILL_ALPHA,
                label=slack_label(slack),
                **style,
            )
            alternatives = points.drop(index=COST_OPTIMAL, errors="ignore")
            ax.plot(
                alternatives[dims[0]],
                alternatives[dims[1]],
                linestyle="none",
                marker="o",
                markersize=3,
                **style,
            )

            if slack != widest:
                continue

            # Which run found a corner, read off the outline of the widest slack
            name_corners(ax, outline, dims)

        optimum = by_slack[widest]
        if COST_OPTIMAL in optimum.index:
            point = optimum.loc[COST_OPTIMAL, list(dims)].div(scales)
            ax.plot(
                point[dims[0]],
                point[dims[1]],
                marker="x",
                markersize=8,
                color="black",
                linestyle="none",
                label=COST_OPTIMAL,
                zorder=3,
            )

    for ax in axes:
        ax.margins(AXES_MARGIN)
        ax.set_xlabel(axis_label(dims[0], exponents, units))
        ax.tick_params(labelbottom=True)
    axes[0].set_ylabel(axis_label(dims[1], exponents, units))

    fig.suptitle(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize="small", **DEFAULT_LEGEND)

    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / filename)


def name_corners(ax, outline: pd.DataFrame, dims: tuple[str, str]):
    """
    Write the run that found a corner beside it, reading away from the outline.

    Several objectives reach the same corner of a plane, a technology none of them
    builds among them, so the names are pushed out along the ray from the middle of the
    outline rather than all in one direction.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Panel the outline is drawn in
    outline : pd.DataFrame
        The scenarios sitting on it, see `hull_polygon`
    dims : tuple[str, str]
        The two features spanning the plane
    """
    middle = outline.mean()
    for point, names in shared_corners(outline):
        away = (point - middle).to_numpy()
        away = away / (np.hypot(*away) or 1.0) * LABEL_OFFSET
        ax.annotate(
            "\n".join(names),
            (point[dims[0]], point[dims[1]]),
            textcoords="offset points",
            xytext=tuple(away),
            ha="left" if away[0] >= 0 else "right",
            va="bottom" if away[1] >= 0 else "top",
            fontsize="xx-small",
            color="0.3",
        )


def shared_corners(outline: pd.DataFrame) -> list[tuple[pd.Series, list[str]]]:
    """
    Gather the runs that reach the same corner of a plane under one name.

    Two objectives that leave a technology unbuilt sit on top of one another in a plane
    holding it, and writing both there twice over says less than writing them once, one
    under the other.

    Parameters
    ----------
    outline : pd.DataFrame
        The scenarios sitting on the outline, see `hull_polygon`

    Returns
    -------
    list[tuple[pd.Series, list[str]]]
        The runs sharing a corner, per corner, the cost optimum left out
    """
    span = np.hypot(*(outline.max() - outline.min()).to_numpy())
    corners: list[tuple[pd.Series, list[str]]] = []

    for scenario, point in outline.iterrows():
        if scenario == COST_OPTIMAL:
            continue

        for corner, names in corners:
            if np.hypot(*(point - corner).to_numpy()) <= SAME_CORNER * span:
                names.append(scenario)
                break
        else:
            corners.append((point, [scenario]))

    return corners


def axis_label(feature: str, exponents: pd.Series, units: dict[str, str]) -> str:
    """Name an axis by the unit and the magnitude its values are written in."""
    label = scale_label(int(exponents[feature]), units.get(feature))

    return f"{feature} [{label}]" if label else feature


def plot_projections(
    features: pd.DataFrame,
    projections_config: dict,
    units: dict[str, str],
    region: str,
    save_path: Path,
):
    """Plot every plane of every space the study is looked at in."""
    study = Study.spanned_by(features.columns)
    if not study.spans_alternatives:
        logger.warning("No near optimal pathways found, skipping the projections.")
        return

    spaces = projection_spaces(projections_config, features.index)
    if not spaces:
        logger.warning("No space is spanned by what the study measured.")
        return

    scenarios = by_scenario(features, study.horizons)
    figure = projection_grid(len(study.horizons))

    for run in study.runs:
        run_str = "_".join(run)
        clouds = clouds_of(scenarios, study, run)

        for space, dims in spaces.items():
            for pair in dimension_pairs(dims):
                logger.info(f"Projecting the study of {region} onto {pair}")

                plot_projection(
                    figure,
                    clouds,
                    pair,
                    units,
                    study.slack_range,
                    f"{region} - {space}",
                    save_path / space,
                    f"{run_str}-{'_'.join(pair)}_{region}.png",
                )

    plt.close(figure[0])


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "plot_projections",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    region = snakemake.params.country

    plot_projections(
        features=read_features(snakemake.input.features, region),
        projections_config=snakemake.params.projections,
        units=feature_units(snakemake.params.features),
        region=region,
        save_path=Path(snakemake.output.projections),
    )
