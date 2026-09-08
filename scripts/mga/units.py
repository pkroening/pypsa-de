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

import logging

import numpy as np
import pandas as pd

from scripts.mga.registry import built_in_units, configured_units

logger = logging.getLogger(__name__)

SI_PREFIXES: dict[int, str] = {
    0: "",
    3: "k",
    6: "M",
    9: "G",
    12: "T",
    15: "P",
    18: "E",
}

# A unit stating a magnitude of its own, so that the two are folded together rather
# than written twice: megawatts of a study running in the millions are terawatts
SCALED_UNITS: dict[str, tuple[int, str]] = {
    f"{prefix}{base}": (exponent, base)
    for base in ("W", "Wh", "t")
    for exponent, prefix in SI_PREFIXES.items()
    if prefix
}
SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
ZERO_SPAN: float = 1e-9


def feature_units(features_config: dict) -> dict[str, str]:
    """
    The unit every feature is measured in, as far as it is known.

    A built-in feature is measured by a function of its own and carries the unit the
    family owning that function states, see `built_in_units` and `configured_units`. A
    feature defined by carrier weights is measured in whatever those weights make of the
    variables they apply to, which the config either names with a `unit` of its own or
    leaves unlabelled. A `unit` always wins, so a study may say what its own weights are
    worth.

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

    return (
        built_in_units()
        | configured_units(features_config)
        | {f: unit for f, unit in configured.items() if unit}
    )


def magnitude(values) -> int:
    """The power of a thousand a quantity is written in, so its labels stay short."""
    largest = np.abs(np.asarray(values, dtype=float))
    largest = largest[np.isfinite(largest)]
    if not largest.size or not largest.max() > 0:
        return 0

    return int(np.clip(np.floor(np.log10(largest.max())) // 3 * 3, 0, 15))


def scale_label(exponent: int, unit: str | None) -> str:
    """
    How much of which unit the values of a feature are written in.

    A unit carrying a magnitude already is folded together with the one the values are
    written in, so that megawatts counted in the millions read as terawatts rather than
    as megamegawatts. One that would run off the end of `SI_PREFIXES` keeps its own and
    states the rest as a power, and so does an area or a volume, whose prefix is
    squared or cubed and takes no other in front of it.

    Parameters
    ----------
    exponent : int
        Power of ten the values are written in, see `magnitude`
    unit : str | None
        Unit the feature is measured in, or None where nothing names one

    Returns
    -------
    str
        What one unit of the axis is worth, empty where neither is known
    """
    if unit in SCALED_UNITS:
        stated, base = SCALED_UNITS[unit]
        if stated + exponent in SI_PREFIXES:
            return f"{SI_PREFIXES[stated + exponent]}{base}"
    elif unit and not unit.endswith(("²", "³")):
        return f"{SI_PREFIXES[exponent]}{unit}"

    power = "10" + str(exponent).translate(SUPERSCRIPTS) if exponent else ""

    return f"{power} {unit}".strip() if unit else power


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


def shared_unit(features: list[str], units: dict[str, str]) -> str | None:
    """
    The one unit a projection space is measured in.

    A width of one feature is only worth putting next to the width of another where the
    two are counted in the same thing, see `mean_widths`, so a space claiming otherwise
    is measured in nothing and says so.

    Parameters
    ----------
    features : list[str]
        Features spanning the space, see `projection_spaces`
    units : dict[str, str]
        Unit per feature, see `feature_units`

    Returns
    -------
    str | None
        The unit they share, None where they do not name one or do not agree
    """
    stated = {units.get(feature) for feature in features}
    if len(stated) > 1:
        logger.warning(
            f"The features {features} are measured in {sorted(map(str, stated))}, "
            "so a width taken over them means nothing."
        )
        return None

    return stated.pop()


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
