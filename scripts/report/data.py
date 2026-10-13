# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The frozen results of the study, read once per summary and handed to every figure and
table of the report as one frame per region: a row per objective, slack and horizon, a
column per feature. The cost optimum is the run of no objective and no slack.
"""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import yaml

from scripts._helpers import rename_techs
from scripts.make_global_summary import LEVELS
from scripts.mga.features.capex import priced_technologies
from scripts.mga.registry import evaluate_weighted_feature
from scripts.mga.study import Study, clean_columns, read_features
from scripts.mga.units import feature_units
from scripts.regional.split import select_country

OPTIMUM: tuple[str, str] = ("", "")
RUN_LEVELS: list[str] = ["objective", "slack", "horizon"]
COST_ROW: str = "GlobalConstraint-near_cost_optimality_{region}"
# The buses of the electricity balance, the carrier group of `plot_balance_timeseries`
ELECTRICITY: list[str] = ["AC", "low voltage"]


class Results:
    def __init__(self, csvs: Path, config: Path):
        self.csvs = csvs
        self.config = config

    @property
    def units(self) -> dict[str, str]:
        with open(self.config) as file:
            config = yaml.safe_load(file)

        return feature_units(config["mga"]["features"])

    @cache
    def features(self, region: str = "DE") -> pd.DataFrame:
        return by_run(read_features(self.csvs / "features.csv", region))

    @cache
    def cost_row(self, region: str = "DE") -> pd.DataFrame:
        """
        The multipliers of the near-cost-optimality row of `region`, a row per run and
        horizon, see `evaluate_constraints`: `mu_max` in the units of the objective,
        `mu_max_eur` against the multiplier the run reads for the German row, empty
        where that one is not read as binding.
        """
        return self.constraint(COST_ROW.format(region=region))

    @cache
    def constraint(self, name: str) -> pd.DataFrame:
        """
        The measures of the row `name` of the constraint summary, such as
        `GlobalConstraint-co2_limit-DE`, a row per run and horizon, see
        `evaluate_constraints`: whether it binds and its multipliers, see `cost_row`;
        empty where a run holds no such row.
        """
        summary = pd.read_csv(
            self.csvs / "constraints.csv",
            index_col=[0, 1, 2],
            header=list(range(len(LEVELS))),
        )
        summary.columns = clean_columns(summary.columns)
        row = summary.xs(name, level="constraint")

        return by_run(row.droplevel("carrier"))

    @cache
    def costs(self, region: str = "DE", kind: str | None = None) -> pd.DataFrame:
        """
        The annual costs of `region` per run and horizon, a column per technology of
        the cost summary, see `rename_techs`: the capital or the marginal costs where
        `kind` names one, both summed otherwise, which is what the near-cost-optimality
        row of the region holds, see `make_summary`.
        """
        summary = self.nodal_costs(region, kind)
        technology = summary.index.get_level_values("carrier").map(rename_techs)

        return by_run(summary.groupby(technology).sum())

    @cache
    def capital_costs(self, region: str = "DE") -> pd.DataFrame:
        """
        The annualized capital costs of `region` per run and horizon, a column per
        capex feature of the mga config, each summing the carriers the feature weighs,
        see `priced_technologies`: the costs of every active component, the fleet
        standing in a horizon.
        """
        with open(self.config) as file:
            features = yaml.safe_load(file)["mga"]["features"]
        summary = self.nodal_costs(region, "capital")
        carriers = summary.index.get_level_values("carrier")
        priced = {}
        for feature, weights in priced_technologies(features).items():
            weighed = carriers.map(weights).fillna(0.0).to_numpy()
            priced[feature] = summary.mul(weighed, axis=0).sum()

        return by_run(pd.DataFrame(priced).T)

    def nodal_costs(self, region: str, kind: str | None = None) -> pd.DataFrame:
        """
        The rows of the cost summary at the nodes of `region`, a row per component and
        carrier, of the capital or the marginal costs where `kind` names one.
        """
        summary = pd.read_csv(
            self.csvs / "nodal_costs.csv",
            index_col=[0, 1, 2, 3],
            header=list(range(len(LEVELS))),
        )
        summary.columns = clean_columns(summary.columns)
        if kind is not None:
            summary = summary.xs(kind, level="cost", drop_level=False)
        at = summary.index.get_level_values("location").str.startswith(region)

        return summary[at]

    def nodal_capacities(self, region: str) -> pd.DataFrame:
        """
        The rows of the capacity summary at the nodes of `region`, a row per component,
        node and carrier, in MW, or MWh for a store.
        """
        summary = pd.read_csv(
            self.csvs / "nodal_capacities.csv",
            index_col=[0, 1, 2],
            header=list(range(len(LEVELS))),
        )
        summary.columns = clean_columns(summary.columns)
        at = summary.index.get_level_values("location").str.startswith(region)

        return summary[at]

    def nodal_energy_balance(self, region: str) -> pd.DataFrame:
        """
        The rows of the energy balance summary at the nodes of `region`, a row per
        component, carrier, node and bus carrier, in MWh a year, positive where a flow
        supplies its bus.
        """
        summary = pd.read_csv(
            self.csvs / "nodal_energy_balance.csv",
            index_col=[0, 1, 2, 3],
            header=list(range(len(LEVELS))),
        )
        summary.columns = clean_columns(summary.columns)
        at = summary.index.get_level_values("location").str.startswith(region)

        return summary[at]

    def network(
        self, horizon: int, objective: str = "", slack: str = ""
    ) -> pypsa.Network:
        """
        The solved network of a run in the investment period `horizon`, the cost
        optimum where no objective is named.
        """
        suffix = f"_{objective}_{slack}" if objective else ""
        path = next(
            (self.csvs.parent / "networks").glob(f"base_s_*_{horizon}{suffix}.nc")
        )

        return pypsa.Network(path)

    @cache
    def electricity_balance(self, horizon: int, region: str = "DE") -> pd.DataFrame:
        """
        What flows into and out of the electricity buses of `region` in the cost
        optimum of `horizon`, in MW: a row per snapshot, a column per component and
        carrier, positive where it supplies the buses, as `plot_balance_timeseries`
        reads it. Flows between two buses of the region cancel.
        """
        path = next((self.csvs.parent / "networks").glob(f"base_s_*_{horizon}.nc"))
        balance = pypsa.Network(path).statistics.energy_balance(
            aggregate_time=False,
            nice_names=False,
            groupby=["country", "carrier", "bus_carrier"],
        )
        balance = select_country(balance, region)
        at = balance.index.get_level_values("bus_carrier").isin(ELECTRICITY)

        return balance[at].groupby(["component", "carrier"]).sum().T

    @cache
    def measured_on_optimum(
        self, feature: str, horizon: int, region: str = "DE"
    ) -> float:
        """
        A weighted feature the postprocessing left out, measured on the cost optimum of
        `horizon` the way `evaluate_features` measures the others, off the feature
        weights the optimum dumped.
        """
        dumped = next((self.csvs.parent / "configs").glob("*_all_years.yaml"))
        with open(dumped) as file:
            features = yaml.safe_load(file)["mga"]["features"]
        path = next((self.csvs.parent / "networks").glob(f"base_s_*_{horizon}.nc"))
        network = pypsa.Network(path)

        return evaluate_weighted_feature(network, features, feature, region, {})

    @property
    def tech_colors(self) -> dict[str, str]:
        """The colours of the workflow's plots, off the config the optimum dumped."""
        dumped = next((self.csvs.parent / "configs").glob("*_all_years.yaml"))
        with open(dumped) as file:
            config = yaml.safe_load(file)

        return config["plotting"]["tech_colors"]

    @property
    def study(self) -> Study:
        return Study.spanned_by(read_features(self.csvs / "features.csv", "DE").columns)


def by_run(summary: pd.DataFrame) -> pd.DataFrame:
    """A summary turned to a row per objective, slack and horizon."""
    frame = summary.T.droplevel(["cluster", "opt"])
    frame.index = pd.MultiIndex.from_arrays(
        [
            frame.index.get_level_values("alternative_objectives"),
            frame.index.get_level_values("slack"),
            frame.index.get_level_values("planning_horizon").astype(int),
        ],
        names=RUN_LEVELS,
    )

    return frame


def optimum(frame: pd.DataFrame) -> pd.DataFrame:
    """The cost optimal pathway, horizon by feature."""
    return frame.xs(OPTIMUM, level=RUN_LEVELS[:2])


def explored(frame: pd.DataFrame, slack: str) -> pd.DataFrame:
    """
    The set of explored pathways of chapter 3 at `slack`: the runs of that slack, of
    every tighter one, and the cost optimum, which every slack holds, see `clouds_of`.
    The rows of the optimum measured against one slack, which carry the design
    flexibility alone, are left out.
    """
    objectives = frame.index.get_level_values("objective")
    slacks = pd.to_numeric(frame.index.get_level_values("slack"), errors="coerce")
    alternatives = (objectives != "") & (slacks <= float(slack))
    at_optimum = frame.index.droplevel("horizon").isin([OPTIMUM])

    return frame[alternatives | at_optimum]


def envelope(frame: pd.DataFrame, feature: str, slack: str) -> pd.DataFrame:
    """
    The least and the most of `feature` any pathway explored at `slack` holds, per
    horizon, see `explored`.
    """
    return explored(frame, slack)[feature].groupby("horizon").agg(["min", "max"])


def run(frame: pd.DataFrame, objective: str, slack: str) -> pd.DataFrame | None:
    """The pathway one objective found at one slack, None where the run is missing."""
    if (objective, slack) not in frame.index.droplevel("horizon"):
        return None

    return frame.xs((objective, slack), level=RUN_LEVELS[:2])


def change(frame: pd.DataFrame, feature: str) -> pd.Series:
    """
    How far every run moves `feature` off the cost optimum of the same horizon, as a
    share of the magnitude the optimum holds, so that a sign reads the same where the
    value lies below zero, as the net emissions of the final horizon do.
    """
    reference = optimum(frame)[feature]
    at = reference.reindex(frame.index.get_level_values("horizon")).to_numpy()

    return (frame[feature] - at) / np.abs(at)
