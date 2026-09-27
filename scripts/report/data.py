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

import pandas as pd
import yaml

from scripts.mga.study import Study, read_features
from scripts.mga.units import feature_units

OPTIMUM: tuple[str, str] = ("", "")
RUN_LEVELS: list[str] = ["objective", "slack", "horizon"]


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
        summary = read_features(self.csvs / "features.csv", region)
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

    @property
    def study(self) -> Study:
        return Study.spanned_by(read_features(self.csvs / "features.csv", "DE").columns)


def optimum(frame: pd.DataFrame) -> pd.DataFrame:
    """The cost optimal pathway, horizon by feature."""
    return frame.xs(OPTIMUM, level=RUN_LEVELS[:2])


def envelope(frame: pd.DataFrame, feature: str, slack: str) -> pd.DataFrame:
    """
    The least and the most of `feature` any run within `slack` holds, per horizon: the
    runs of that slack, of every tighter one, and the cost optimum, which every slack
    holds, see `clouds_of`.
    """
    slacks = pd.to_numeric(frame.index.get_level_values("slack"), errors="coerce")
    within = slacks <= float(slack)
    at_optimum = frame.index.droplevel("horizon").isin([OPTIMUM])

    return (
        frame.loc[within | at_optimum, feature].groupby("horizon").agg(["min", "max"])
    )


def run(frame: pd.DataFrame, objective: str, slack: str) -> pd.DataFrame | None:
    """The pathway one objective found at one slack, None where the run is missing."""
    if (objective, slack) not in frame.index.droplevel("horizon"):
        return None

    return frame.xs((objective, slack), level=RUN_LEVELS[:2])
