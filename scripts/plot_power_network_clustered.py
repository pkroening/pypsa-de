# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Plot clustered electricity transmission network.

The map shows the regions of the clustered network, the node of each region, and the
AC lines and DC links between the nodes, with parallel branches summed per pair of
nodes. The regions of Germany are shaded. The figure is set in the fonts of the thesis
and written as pgf beside the pdf of the rule.
"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scripts._helpers import set_scenario_config
from scripts.plot_power_network import load_projection
from scripts.report import style

GW_WIDTH = 0.3  # line width per GW of capacity, in points
LEGEND_GW = [1, 5, 10]
SIMPLIFY = 4e3  # tolerance of the outlines, in metres of the projection, about 0.5 pt
NORTH = 64.0  # latitude of the upper edge; further north, Norway and Sweden hold no node
MARGIN = 0.02  # around the regions, as a share of their width
# Of the text height: with a caption of up to two lines, the figure stays below the 0.7
# of the page that LaTeX gives a float above text
HEIGHT = 0.62
FOCUS = "DE"
FOCUS_COLOR = "#e4e4e4"
LAND_COLOR = "#f2f2f2"  # land outside the model
REGION_EDGE = "#707070"
COUNTRY_EDGE = "#3c3c3c"
NODE_COLOR = "#0b0b0b"
WIDTH_COLOR = "#52514e"  # of the capacity entries of the legend


def branches(df: pd.DataFrame, capacity: str) -> pd.DataFrame:
    """The capacity in GW per pair of nodes, parallel branches summed."""
    ends = pd.DataFrame(
        np.sort(df[["bus0", "bus1"]].values, axis=1),
        index=df.index,
        columns=["bus0", "bus1"],
    )
    gw = df[capacity].div(1e3).groupby([ends.bus0, ends.bus1]).sum()

    return gw.rename("gw").reset_index()


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "plot_power_network_clustered",
            clusters=128,
            configfiles=["../../config/config.test.yaml"],
        )
    set_scenario_config(snakemake)
    style.setup()
    plt.rcParams["axes.grid"] = False

    n = pypsa.Network(snakemake.input.network)
    regions = gpd.read_file(snakemake.input.regions_onshore).set_index("name")
    proj = load_projection(snakemake.params.plotting)
    colors = snakemake.params.plotting["tech_colors"]

    # The extent of the regions in the projection, cut at the latitude `NORTH`, with a
    # margin on every side
    x0, y0, x1, y1 = (
        regions.to_crs(4326)
        .clip_by_rect(-180, -90, 180, NORTH)
        .to_crs(proj.proj4_init)
        .total_bounds
    )
    margin = MARGIN * (x1 - x0)
    x0, y0, x1, y1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
    west, south, east, _ = regions.to_crs(4326).total_bounds
    land = (
        gpd.GeoSeries(list(cfeature.LAND.with_scale("50m").geometries()), crs=4326)
        .clip((west - 10, south - 10, east + 10, NORTH + 10))
        .to_crs(proj.proj4_init)
        .simplify(SIMPLIFY)
    )

    regions = regions.to_crs(proj.proj4_init)
    regions["geometry"] = regions.simplify(SIMPLIFY)
    regions["country"] = regions.index.str[:2]
    countries = regions.dissolve("country")

    xy = proj.transform_points(ccrs.PlateCarree(), n.buses.x.values, n.buses.y.values)
    nodes = pd.DataFrame(xy[:, :2], index=n.buses.index, columns=["x", "y"])

    # The wider branch below, so that a narrower one on the same pair stays visible
    edges = pd.concat(
        [
            branches(n.lines, "s_nom").assign(color=colors["AC line"]),
            branches(n.links, "p_nom").assign(color=colors["DC link"]),
        ]
    ).sort_values("gw", ascending=False)
    segments = np.stack(
        [nodes.loc[edges.bus0].values, nodes.loc[edges.bus1].values], axis=1
    )

    # The map spans the width of the figure, which is set below, once the legend is known
    aspect = (y1 - y0) / (x1 - x0)
    height = HEIGHT * style.TEXT_HEIGHT
    fig, ax = plt.subplots(
        figsize=(height / aspect, height),
        layout="constrained",
        subplot_kw={"projection": proj},
    )
    fig.get_layout_engine().set(w_pad=0)
    ax.set_extent([x0, x1, y0, y1], crs=proj)
    ax.axis("off")
    land.plot(ax=ax, facecolor=LAND_COLOR, edgecolor="none")
    regions.plot(
        ax=ax,
        facecolor=np.where(regions.country == FOCUS, FOCUS_COLOR, "white"),
        edgecolor=REGION_EDGE,
        linewidth=0.4,
    )
    countries.plot(ax=ax, facecolor="none", edgecolor=COUNTRY_EDGE, linewidth=0.8)
    ax.add_collection(
        LineCollection(
            segments,
            colors=edges.color.values,
            linewidths=edges.gw.values * GW_WIDTH,
            capstyle="round",
            zorder=3,
        )
    )
    ax.scatter(
        nodes.x,
        nodes.y,
        s=20,
        color=NODE_COLOR,
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
    )

    # Two rows, what the map shows above the capacities of the branches; the legend
    # fills its columns first, so the rows are interleaved
    kinds = {
        "AC line": Line2D([], [], color=colors["AC line"], linewidth=2),
        "DC link": Line2D([], [], color=colors["DC link"], linewidth=2),
        "Node": Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=4.5,
            color=NODE_COLOR,
            markeredgecolor="white",
        ),
        "Region in Germany": Patch(
            facecolor=FOCUS_COLOR, edgecolor=REGION_EDGE, linewidth=0.4
        ),
    }
    capacities = {"Capacity:": Line2D([], [], linestyle="none")} | {
        rf"\qty{{{gw}}}{{\giga\watt}}": Line2D(
            [], [], color=WIDTH_COLOR, linewidth=gw * GW_WIDTH
        )
        for gw in LEGEND_GW
    }
    entries = [e for pair in zip(kinds.items(), capacities.items()) for e in pair]
    fig.legend(
        [handle for _, handle in entries],
        [label for label, _ in entries],
        loc="outside lower center",
        ncols=len(kinds),
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    # The width at which the map fills the figure: the map keeps its aspect ratio in the
    # height the legend leaves it
    fig.draw_without_rendering()
    legend = height * (1 - ax.get_position(original=True).height)
    fig.set_figwidth((height - legend) / aspect)

    path = Path(snakemake.output.map)
    fig.savefig(path, backend="pgf")
    fig.savefig(path.with_suffix(".pgf"), backend="pgf")
    plt.close(fig)
