# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
How the value of a feature is written down and where it sits in the study.

Features carry incomparable units, so a plot holding several of them side by side needs
two things of every one: the unit and the magnitude its values are written in, so that
an axis label stays short and honest, and the position a value takes in the range the
study spans for that feature, which is what puts quantities of different units on one
axis at all.
"""

import numpy as np
import pandas as pd

SI_PREFIXES: dict[int, str] = {0: "", 3: "k", 6: "M", 9: "G", 12: "T", 15: "P"}
SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
ZERO_SPAN: float = 1e-9

BUILT_IN_UNITS: dict[str, str] = {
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
