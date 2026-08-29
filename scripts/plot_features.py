# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Plot the features every near optimal pathway was measured for.

Three views of the same summary, see `make_feature_summary`:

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
from scripts.make_global_summary import LEVELS
from scripts.mga.naming import parse_feature
from scripts.mga.plot import (
    COST_OPTIMAL,
    DEFAULT_LEGEND,
    by_scenario,
    clean_columns,
    finalize,
    objective_styles,
    panel_grid,
    plot_comparison,
    reset,
    slack_label,
    slack_style,
)

logger = logging.getLogger(__name__)
plt.switch_backend("Agg")
plt.style.use("bmh")

RANGE_CMAP = "viridis"
RANGE_LABEL = "position in the near optimal range"
SI_PREFIXES = {0: "", 3: "k", 6: "M", 9: "G", 12: "T", 15: "P"}
SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
ZERO_SPAN = 1e-9

AGGREGATIONS = {
    "mean": lambda pathway: pathway.mean(axis="columns"),
    "final": lambda pathway: pathway.iloc[:, -1],
}

BUILT_IN_UNITS = {
    "cost": "EUR/a",
    "capex": "EUR/a",
    "opex": "EUR/a",
    "co2_emissions": "t/a",
    "co2_electricity_generated": "t/a",
    "co2_electricity_imported": "t/a",
    "co2_electricity_exported": "t/a",
    "co2_electricity_consumed": "t/a",
    "electricity_price": "EUR/MWh",
    "electricity_price_transmission": "EUR/MWh",
    "electricity_import_share": "-",
}


def read_features(file_path: str, region: str) -> pd.DataFrame:
    """
    Read the features measured for one region back off the summary.

    Parameters
    ----------
    file_path : str
        Summary of all pathways, see `make_feature_summary`
    region : str
        Country the features are read for

    Returns
    -------
    pd.DataFrame
        Value per feature and scenario, the features the region does not carry dropped
    """
    features = pd.read_csv(file_path, index_col=[0, 1], header=list(range(len(LEVELS))))
    features.columns = clean_columns(features.columns)

    return features.xs(region, level="region").dropna(how="all")


def feature_units(features_config: dict) -> dict[str, str]:
    """
    The unit every feature is measured in, as far as it is known.

    A built-in feature is measured by a function of its own and carries the unit that
    function reports, see `evaluate_features`. A feature defined by carrier weights is
    measured in whatever those weights make of the variables they apply to, which the
    config either names with a `unit` of its own or leaves unlabelled.

    Parameters
    ----------
    features_config : dict
        Features of the mga config

    Returns
    -------
    dict[str, str]
        Unit per feature, absent where nothing names one
    """
    configured = {
        feature: (spec or {}).get("unit")
        for feature, spec in (features_config or {}).items()
    }

    return BUILT_IN_UNITS | {f: unit for f, unit in configured.items() if unit}


def normalized(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Place every scenario in the range the study spans, feature by feature.

    Zero at the lowest value a feature takes over the scenarios and one at the highest,
    which is what puts quantities of different units on one axis. A feature the study
    cannot move carries no position within its range and comes out empty.

    Parameters
    ----------
    frame : pd.DataFrame
        Value per scenario and feature

    Returns
    -------
    pd.DataFrame
        Position within the range, per scenario and feature
    """
    low, high = frame.min(), frame.max()
    span = (high - low).where(lambda s: s > ZERO_SPAN * frame.abs().max())

    return frame.sub(low).div(span)


def magnitude(values) -> int:
    """The power of a thousand a quantity is written in, so its labels stay short."""
    largest = np.abs(np.asarray(values, dtype=float))
    largest = largest[np.isfinite(largest)]
    if not largest.size or not largest.max() > 0:
        return 0

    return int(np.clip(np.floor(np.log10(largest.max())) // 3 * 3, 0, 15))


def scale_label(exponent: int, unit: str | None) -> str:
    """How much of which unit the values of a feature are written in."""
    if unit:
        return f"{SI_PREFIXES[exponent]}{unit}"
    if exponent:
        return "10" + str(exponent).translate(SUPERSCRIPTS)

    return ""


def scales(frame: pd.DataFrame) -> pd.Series:
    """The factor every feature of a frame is written in, see `magnitude`."""
    return pd.Series(
        {feature: 10.0 ** magnitude(frame[feature]) for feature in frame.columns}
    )


def feature_labels(frame: pd.DataFrame, units: dict[str, str]) -> list[str]:
    """Name every feature by the unit and the magnitude its values are written in."""
    labels = []
    for feature in frame.columns:
        label = scale_label(magnitude(frame[feature]), units.get(feature))
        labels.append(f"{feature} [{label}]" if label else feature)

    return labels


def scenario_frame(
    scenarios: dict[tuple, pd.DataFrame],
    run: tuple,
    slack: str,
    objectives: list[str],
    aggregate,
) -> pd.DataFrame:
    """
    Reduce the pathway of every scenario searched at one slack to a row of features.

    The cost optimal pathway leads, so that the range a feature is placed in holds it
    as well and the plots can set it apart from the alternatives.

    Parameters
    ----------
    scenarios : dict[tuple, pd.DataFrame]
        Feature by horizon frame per scenario, see `by_scenario`
    run : tuple
        Cluster and options the scenarios belong to
    slack : str
        Slack the alternatives are searched at
    objectives : list[str]
        Names of the alternate objective functions
    aggregate : Callable[[pd.DataFrame], pd.Series]
        Reduction of a feature by horizon frame to one value per feature

    Returns
    -------
    pd.DataFrame
        Value per scenario and feature
    """
    pathways = {COST_OPTIMAL: scenarios.get((*run, "", ""))} | {
        objective: scenarios.get((*run, objective, slack)) for objective in objectives
    }

    return pd.DataFrame(
        {
            scenario: aggregate(pathway)
            for scenario, pathway in pathways.items()
            if pathway is not None
        }
    ).T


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
        feature = parse_feature(scenario)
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

    if y_default is not None:
        ax.plot(x, y_default, marker="x", color="black", label=COST_OPTIMAL, zorder=3)

    finalize(fig, axes, title, ylabel, save_dir, filename)


def plot_features(
    features: pd.DataFrame, units: dict[str, str], region: str, save_path: Path
):
    """Plot every view of the features of one region, keyed by its subdirectory."""
    columns = features.columns
    runs = columns.droplevel(
        ["planning_horizon", "alternative_objectives", "slack"]
    ).unique()
    horizons = sorted(columns.get_level_values("planning_horizon").unique(), key=int)
    x = [int(h) for h in horizons]
    objectives = [
        o for o in columns.get_level_values("alternative_objectives").unique() if o
    ]
    slacks = [s for s in columns.get_level_values("slack").unique() if s]

    if not objectives or not slacks:
        logger.warning("No near optimal pathways found, skipping the feature plots.")
        return
    slack_range = max(float(s) for s in slacks)

    scenarios = by_scenario(features, horizons)

    obj_figure = panel_grid(len(slacks))
    slack_figure = panel_grid(len(objectives))
    range_figure = panel_grid(1, figsize=(10, 5))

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

        for i, feature in enumerate(features.index):
            logger.info(f"Plotting the pathways of {feature} in {region}")

            # One scale for every panel of the feature, taken over all its pathways
            exponent = magnitude(features.iloc[i])
            unit = scale_label(exponent, units.get(feature))
            scale = 10.0**exponent

            y = None if y_default is None else y_default[i] / scale
            bands = {key: values[i] / scale for key, values in y_mga.items()}
            title = f"{feature} - {region}"
            ylabel = f"{feature} [{unit}]" if unit else feature
            filename = f"{run_str}-{feature}_{region}.png"

            plot_comparison(
                obj_figure,
                slack_figure,
                x,
                y,
                bands,
                objectives,
                slacks,
                slack_range,
                title,
                ylabel,
                save_path / "pathways",
                filename,
            )
            plot_range(
                range_figure,
                x,
                y,
                bands,
                slacks,
                slack_range,
                title,
                ylabel,
                save_path / "pathways" / "range",
                filename,
            )

        # A horizon of its own is read off the pathway the way an aggregate reduces it
        reductions = {
            horizon: (lambda pathway, h=horizon: pathway[h]) for horizon in horizons
        }
        for slack in slacks:
            for label, aggregate in (AGGREGATIONS | reductions).items():
                logger.info(f"Comparing all features of {region} at s={slack}, {label}")

                frame = scenario_frame(scenarios, run, slack, objectives, aggregate)
                view = "horizons" if label in reductions else "aggregated"
                title = f"{region} - {slack_label(slack)} - {label}"
                filename = f"{run_str}-s{slack}_{label}_{region}.png"

                plot_heatmap(
                    frame, units, title, save_path / view / "heatmap", filename
                )
                plot_parallel(
                    frame, units, title, save_path / view / "parallel", filename
                )

    for fig, _ in (obj_figure, slack_figure, range_figure):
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
        region=region,
        save_path=Path(snakemake.output.features),
    )
