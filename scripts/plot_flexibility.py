# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Plot what committing to one feature leaves the rest of a design space.

Figure 5 of Van Greevenbroek, Grochowicz, Zeyringer and Benth (2025),
https://doi.org/10.1038/s41893-025-01556-2, read on the one country the study explores:
every feature of a space is held at a value in turn, and what is drawn is the mean width
of the space in the features that are not, against the widest it gets, see
`flexibility`. One at the value that leaves the most open, zero where the choice pins
everything else down. The curve is cut off where it reaches zero, the way the reference
cuts its own.

The features of a space share a unit but not a range, so each is swept in a column of
its own and read down the horizons rather than across the space. The value the cost
optimal pathway takes is marked on every curve, which is how much of the flexibility of
a horizon the cost optimum spends.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config
from scripts.mga.hull import SLICE_LEVELS, flexibility, projection, projection_spaces
from scripts.mga.plot import (
    DEFAULT_LEGEND,
    reset,
)
from scripts.mga.study import (
    COST_OPTIMAL,
    Study,
    by_scenario,
    clouds_of,
    read_features,
    slack_label,
)
from scripts.mga.units import feature_units, magnitude, scale_label, shared_unit

logger = logging.getLogger(__name__)
plt.switch_backend("Agg")
plt.style.use("bmh")

PANEL_SIZE: tuple[float, float] = (3.2, 2.6)
METRIC_LABEL: str = "design flexibility left"


def flexibility_grid(n_rows: int, n_cols: int):
    """
    One row per planning horizon and one column per feature swept.

    The features of a space share a unit but not a range, an electrolyser and a solar
    fleet being orders apart in megawatts, so they are drawn side by side rather than on
    one axis. A column shares its axis down the horizons, which is what makes the
    horizons comparable.
    """
    width, height = PANEL_SIZE
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(width * n_cols + 2, height * n_rows + 1),
        sharex="col",
        sharey=True,
        layout="constrained",
    )

    return fig, list(np.atleast_1d(axes).ravel())


def cut_off(curve: pd.Series) -> pd.Series:
    """Keep the stretch the study still spans something over, ends included."""
    inside = curve[curve > 0]
    if inside.empty:
        return inside

    return curve.loc[inside.index[0] : inside.index[-1]]


def feature_magnitudes(
    clouds: dict[str, dict[str, pd.DataFrame]], dims: list[str]
) -> pd.Series:
    """One magnitude per feature, taken over every slack so the figures line up."""
    spanned = pd.concat(
        [
            cloud.reindex(columns=dims)
            for by_slack in clouds.values()
            for cloud in by_slack.values()
        ]
    )

    return pd.Series({dim: magnitude(spanned[dim]) for dim in dims})


def plot_space(
    figure,
    clouds: dict[str, dict[str, pd.DataFrame]],
    dims: list[str],
    slack: str,
    units: dict[str, str],
    exponents: pd.Series,
    levels: int,
    title: str,
    save_dir: Path,
    filename: str,
):
    """Sweep every feature of one space, a row per horizon and a column per feature."""
    fig, axes = reset(figure)
    palette = plt.get_cmap("tab10")(np.arange(len(dims)) % 10)
    horizons = list(clouds)
    columns = len(axes) // len(horizons)

    # A space of fewer features than the widest one leaves its last columns empty
    for index, ax in enumerate(axes):
        ax.set_visible(index % columns < len(dims))

    for row, horizon in enumerate(horizons):
        points = projection(clouds[horizon][slack], tuple(dims))

        for col, dim in enumerate(dims):
            ax = axes[row * columns + col]
            scale = 10.0 ** exponents[dim]

            if row == 0:
                ax.set_title(dim, fontsize="small")
            if col == 0:
                ax.set_ylabel(horizon)
            if row == len(horizons) - 1:
                ax.set_xlabel(sweep_label(dim, units, exponents))

            curve = cut_off(flexibility(points, dim, levels))
            if curve.empty:
                logger.warning(f"Fixing {dim} in {horizon} leaves nothing to measure.")
                continue

            swept = curve.index.to_numpy() / scale
            ax.plot(swept, curve.to_numpy(), color=palette[col])

            if COST_OPTIMAL not in points.index:
                continue

            # Where the cost optimum sits on the sweep of its own feature
            at = points.loc[COST_OPTIMAL, dim] / scale
            ax.plot(
                at,
                np.interp(at, swept, curve.to_numpy(), left=np.nan, right=np.nan),
                marker="x",
                markersize=7,
                linestyle="none",
                color="black",
                label=COST_OPTIMAL,
                zorder=3,
            )

    axes[0].set_ylim(0, 1.05)
    fig.suptitle(f"{title} - {slack_label(slack)}")
    fig.supylabel(METRIC_LABEL)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize="small", **DEFAULT_LEGEND)

    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / filename)


def sweep_label(dim: str, units: dict[str, str], exponents: pd.Series) -> str:
    """Name the axis a feature is swept along by the unit it is measured in."""
    label = scale_label(int(exponents[dim]), units.get(dim))

    return f"held at [{label}]" if label else "held at"


def plot_flexibility(
    features: pd.DataFrame,
    projections_config: dict,
    units: dict[str, str],
    region: str,
    save_path: Path,
    levels: int = SLICE_LEVELS,
):
    """Plot the flexibility metric of every space the study is looked at in."""
    study = Study.spanned_by(features.columns)
    if not study.spans_alternatives:
        logger.warning("No near optimal pathways found, skipping the flexibility.")
        return

    spaces = projection_spaces(projections_config, features.index)
    if not spaces:
        logger.warning("No space is spanned by what the study measured.")
        return

    scenarios = by_scenario(features, study.horizons)
    figure = flexibility_grid(len(study.horizons), max(map(len, spaces.values())))

    for run in study.runs:
        run_str = "_".join(run)
        clouds = clouds_of(scenarios, study, run)

        for space, dims in spaces.items():
            exponents = feature_magnitudes(clouds, dims)
            # The widths are averaged over the features, so they had better agree
            shared_unit(dims, units)

            for slack in study.slacks:
                logger.info(f"Sweeping the {space} of {region} at s={slack}")

                plot_space(
                    figure,
                    clouds,
                    dims,
                    slack,
                    units,
                    exponents,
                    levels,
                    f"{region} - {space}",
                    save_path / space,
                    f"{run_str}-s{slack}_{space}_{region}.png",
                )

    plt.close(figure[0])


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "plot_flexibility",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    region = snakemake.params.country

    plot_flexibility(
        features=read_features(snakemake.input.features, region),
        projections_config=snakemake.params.projections,
        units=feature_units(snakemake.params.features),
        region=region,
        save_path=Path(snakemake.output.flexibility),
    )
