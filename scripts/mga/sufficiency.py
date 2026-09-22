# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
How much of the energy it uses a country has to produce itself.

Van Greevenbroek et al. (2025), https://doi.org/10.1038/s41893-025-01556-2, hold every
country to `I <= (1 - gamma) / gamma * L`, the net inflow against the home production,
so that at least `gamma` of the energy it uses comes from inside it. The inflow is what
the import feature the config names counts, see `scripts.mga.features.imports`: what
crosses the border, read at the receiving bus, and what the model buys outside itself,
so a commodity generator is an import and never a home production. The home production
is what the country's own resources yield: its generators but for those bought outside,
those whose fuel a conversion draws and those taking energy rather than giving it, a
heat vent; the storage units an inflow drives, reservoir hydro; the ambient heat its
heat pumps lift, `efficiency - 1` of what they draw; and what a conversion named under
`converted` delivers, `efficiency` of what it draws, nuclear electricity rather than
the uranium behind it, which is then neither an import nor a production. The row is
read per horizon and carries no right hand side.
"""

import logging

import pandas as pd
import pypsa
from linopy.expressions import LinearExpression

from scripts.mga.features.imports import (
    BOUGHT_OUTSIDE,
    carries_imports,
    import_weights,
    import_weights_config,
)
from scripts.mga.labels import DYNAMIC
from scripts.mga.periods import PERIOD, horizons_of
from scripts.regional.components import in_country

logger = logging.getLogger(__name__)

# The config block, and the type of the rows it becomes
SELF_SUFFICIENCY: str = "self_sufficiency"
LEVELS: str = "levels"
FEATURE: str = "feature"
CONVERTED: str = "converted"

# The links whose efficiency above one is ambient heat of the country, no conversion
AMBIENT: str = "heat pump"


def self_sufficiency_limit_name(country: str, period: int | None = None) -> str:
    """The name of the row holding one country to its share, in one horizon."""
    name = f"{SELF_SUFFICIENCY}-{country}"

    return name if period is None else f"{name}-{int(period)}"


def snapshots_of(n: pypsa.Network, period: int | None) -> pd.Index:
    """The snapshots of one horizon, all of them where the network spans one."""
    if period is None:
        return n.snapshots

    return n.snapshots[n.snapshots.get_level_values(PERIOD) == period]


def converted_fuels(n: pypsa.Network, converted: dict | None) -> set[str]:
    """The carriers the conversions of `converted` draw, off the bus they take from."""
    drawn = n.links.loc[n.links["carrier"].isin(converted or {}), "bus0"]

    return set(drawn.map(n.buses["carrier"]))


def production_weights(
    n: pypsa.Network,
    weights_config: dict,
    country: str,
    groupers: dict[str, pd.Series] | None = None,
    converted: dict | None = None,
) -> dict[tuple[str, str, str], pd.Series | pd.DataFrame]:
    """
    Weights on everything a country produces itself, keyed like `import_weights`: one
    on a generator but for those bought outside, those whose fuel a conversion draws
    and those bounded at or below zero, one on the dispatch of a storage unit an inflow
    drives, and on a link `efficiency - 1` for a heat pump and `efficiency` times its
    weight for a conversion, per snapshot since the efficiency may vary.
    """
    fuels = set(weights_config.get(BOUGHT_OUTSIDE) or {}) | converted_fuels(
        n, converted
    )

    def own(component: str, mask: pd.Series) -> pd.Index:
        c = n.components[component]
        active = c.static.index.isin(c.active_assets)

        return c.static.index[
            mask & in_country(n, component, country, groupers) & active
        ]

    generators = n.generators
    resources = own(
        "Generator",
        ~generators["carrier"].isin(fuels) & (generators["p_max_pu"] > 0),
    )
    driven = own(
        "StorageUnit", n.get_switchable_as_dense("StorageUnit", "inflow").sum() > 0
    )
    lifting = n.links["carrier"].str.contains(AMBIENT, na=False)
    scale = n.links["carrier"].map(converted or {}).fillna(0.0).mask(lifting, 1.0)
    links = own("Link", scale != 0)
    efficiency = n.get_switchable_as_dense("Link", "efficiency", inds=links)
    delivered = efficiency * scale[links] - lifting[links].astype(float)

    weights = {
        (DYNAMIC, "Generator", "p"): pd.Series(1.0, index=resources),
        (DYNAMIC, "StorageUnit", "p_dispatch"): pd.Series(1.0, index=driven),
        (DYNAMIC, "Link", "p"): delivered,
    }

    return {key: w for key, w in weights.items() if not w.empty}


def flow_sum(
    n: pypsa.Network,
    weights: dict[tuple[str, str, str], pd.Series | pd.DataFrame],
    window: pd.Index,
) -> LinearExpression:
    """
    The weighted flows summed over the snapshots of one horizon, every snapshot
    counted with the hours it stands for.
    """
    hours = n.snapshot_weightings.objective.loc[window]
    terms = []
    for (_, component, attr), w in weights.items():
        if w.ndim == 2:
            names, w = w.columns, w.loc[window]
        else:
            names = w.index
        flows = n.model[f"{component}-{attr}"].loc[window, names]
        terms.append((flows * w * hours).sum())

    return sum(terms)


def self_sufficiency_levels(config: dict) -> dict[int, float]:
    """The share per planning horizon, a horizon without one free."""
    levels = {
        int(year): float(level)
        for year, level in (config.get(LEVELS) or {}).items()
        if level
    }
    for year, level in levels.items():
        if not 0 < level <= 1:
            raise ValueError(
                f"A self-sufficiency level is the share of its energy a country "
                f"produces itself, in (0, 1], not {level} for {year}."
            )

    return levels


def add_self_sufficiency_limits(
    n: pypsa.Network, planning_horizons: str | int | None = None
) -> None:
    """
    Hold every country to the share of its energy it produces itself, one row per
    country and horizon the config names a level for, see the module docstring; a
    no-op without one. A country nothing enters keeps no row, one producing nothing
    is refused, there being no share of nothing to bound the inflow by.
    """
    config = n.config.get(SELF_SUFFICIENCY) or {}
    levels = self_sufficiency_levels(config)
    if not levels:
        return

    scheduled = {
        int(year)
        for year in (n.config.get("scenario") or {}).get("planning_horizons") or []
    }
    if scheduled and (unscheduled := sorted(set(levels) - scheduled)):
        # A config stacked on another keeps the levels of the horizons it drops
        logger.warning(
            f"The self-sufficiency levels of {unscheduled} hold no horizon of this "
            f"study, which runs over {sorted(scheduled)}."
        )

    feature = config.get(FEATURE)
    spec = ((n.config.get("mga") or {}).get("features") or {}).get(feature)
    if not carries_imports(spec):
        raise ValueError(
            "A self-sufficiency limit counts what enters a country by an import "
            f"feature of the mga config, and `{FEATURE}: {feature}` names none."
        )
    weights_config = import_weights_config(spec)

    converted = config.get(CONVERTED) or {}
    twice = sorted(converted_fuels(n, converted) & set(weights_config[BOUGHT_OUTSIDE]))
    if twice:
        raise ValueError(
            f"{twice} is bought outside by {feature} and delivered by a conversion, "
            "which counts it on both sides of the row."
        )

    held = {}
    for period in horizons_of(n):
        year = planning_horizons if period is None else period
        if not year:
            raise ValueError(
                "A network of one unnamed horizon does not say which year its "
                "self-sufficiency level is the one of."
            )
        if int(year) in levels:
            held[period] = int(year)
    if not held:
        return

    groupers: dict[str, pd.Series] = {}
    terms = {}
    for country in sorted(set(n.buses["country"]) - {""}):
        entering = import_weights(n, weights_config, country, groupers)
        produced = production_weights(n, weights_config, country, groupers, converted)
        if not entering:
            logger.info(
                f"Nothing enters {country}, so it keeps no self-sufficiency row."
            )
        elif not produced:
            raise ValueError(
                f"{country} produces nothing of its own, so there is no share of its "
                "production to bound what enters it by."
            )
        else:
            terms[country] = entering, produced

    for period, year in held.items():
        window = snapshots_of(n, period)
        # I <= (1 - gamma) / gamma * L
        share = (1 - levels[year]) / levels[year]
        for country, (entering, produced) in terms.items():
            name = self_sufficiency_limit_name(country, period)
            if name not in n.global_constraints.index:
                n.add(
                    "GlobalConstraint",
                    name=name,
                    type=SELF_SUFFICIENCY,
                    sense="<=",
                    constant=0.0,
                    investment_period=period,
                )
            n.model.add_constraints(
                flow_sum(n, entering, window) - share * flow_sum(n, produced, window)
                <= 0,
                name=f"GlobalConstraint-{name}",
            )
        logger.info(
            f"Holding {len(terms)} countries to a self-sufficiency of {levels[year]} "
            f"in {year}."
        )
