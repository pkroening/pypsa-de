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
    The unit every feature is measured in, as far as one is known: a built-in feature
    carries what its family states, see `built_in_units` and `configured_units`, a
    weighted one what the config names under `unit`, which always wins.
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
    How much of which unit the values of a feature are written in, for an axis label. A
    unit carrying a magnitude is folded together with the one the values are written in,
    megawatts in the millions reading as terawatts; one running off `SI_PREFIXES`, or an
    area or a volume, keeps its own and states the rest as a power. Empty where neither
    is known.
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
    The one unit a projection space is measured in, None with a warning where its
    features name none or do not agree: a width of one feature is only worth putting
    next to another's in the same unit, see `mean_widths`.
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
    Place every scenario in the range the study spans, feature by feature, zero at the
    lowest value and one at the highest; a feature the study cannot move comes out
    empty.
    """
    low, high = frame.min(), frame.max()
    span = (high - low).where(lambda s: s > ZERO_SPAN * frame.abs().max())

    return frame.sub(low).div(span)
