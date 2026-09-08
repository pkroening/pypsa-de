# SPDX-FileCopyrightText: Peter Kröning and Contributors to <https://github.com/koen-vg/eu-hydrogen>
#
# SPDX-License-Identifier: MIT
"""
The ways an inequality feature enters the optimization.

`build_inequality_objective` makes the spread the objective and holds the cost inside
the slack, the sum of the squared or of the absolute differences between the regions
as the objective names it; `constrain_inequality_range` holds
the regions within a named range and minimizes what that costs. All are built from the
same shares, see `scripts.mga.features.inequality.shares`, which the measurement reads
back.
"""

import logging
from itertools import combinations

import numpy as np
import pandas as pd
import pypsa
import xarray as xr
from linopy import LinearExpression, QuadraticExpression, merge

from scripts.mga.features.inequality.naming import (
    INEQUALITY_INVESTMENT,
    base_feature,
    parse_denominator,
)
from scripts.mga.features.inequality.shares import inequality_shares, spread_against
from scripts.mga.naming import DIFFERENCE, QUADRATIC, parse_feature
from scripts.mga.periods import PERIOD, unweigh_periods
from scripts.regional.components import location_grouper
from scripts.regional.split import group_expression_by_country

logger = logging.getLogger(__name__)


def horizons_of(n: pypsa.Network) -> list:
    """The investment periods of a network, one unnamed horizon where it spans one."""
    return list(n.investment_periods) if n.has_investment_periods else [None]


def over_horizons(by_horizon: list[LinearExpression], n: pypsa.Network):
    """Lay one expression per horizon out over the period dimension, see `horizons_of`."""
    if not n.has_investment_periods:
        return by_horizon[0]

    periods = pd.Index(n.investment_periods, name=PERIOD)

    return merge(by_horizon, dim=PERIOD).assign_coords({PERIOD: periods})


def build_weighted_shares(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    population: pd.Series | None = None,
) -> tuple[dict[str, LinearExpression], float]:
    """
    The share of what every region is measured against that it takes up, as a linear
    expression.

    The weights are spread over the regions by `inequality_shares`, which
    `evaluate_features` reads the same way off the solved network. What already stands
    rides along as the constant term of the share of its region: a region built full
    early is levelled out by the others catching up rather than by tearing it down,
    which the myopic pathway does not allow anyway. A region nothing may be built in
    any more still carries its share and is what the others are levelled against, so it
    enters as a constant rather than being left out of the mean.

    A share is what a region carries in one horizon, so a perfect foresight run builds
    one per investment period out of the assets standing in it, see
    `inequality_shares`. Read
    over the pathway at once it would be neither: the vintages of an asset would add up
    as though they stood side by side, a retired one among them, and a region far ahead
    early would pass for even against one that catches up late.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    weights_config : dict
        Carrier weights of the alternate objective function
    alternative_objective : str
        Name of the alternate objective function
    country : str | None
        Country the study is about, or None for a study without one
    population : pd.Series | None
        People per region, needed by the objectives spreading a quantity per head

    Returns
    -------
    tuple[dict[str, LinearExpression], float]
        Share taken up, per region, and the magnitude a share is on, the part of it no
        decision of the horizon moves, see `dispersion_scale`
    """
    m = n.model
    per = parse_denominator(parse_feature(alternative_objective))
    frames = {
        period: inequality_shares(
            n, weights_config, country, per=per, population=population, period=period
        )
        for period in horizons_of(n)
    }
    regions = list(dict.fromkeys(r for f in frames.values() for r in f["region"]))
    if not regions:
        raise ValueError(
            f"None of the weights of {alternative_objective} apply to a component "
            "of the network inside the country, or its regions hold none of what the "
            "shares are measured against."
        )

    shares = {}
    for region in regions:
        by_horizon = []
        for period, weights in frames.items():
            expr = []
            const = 0.0
            group = weights[weights["region"] == region]
            for (component, attr), assets in group.groupby(level=["component", "attr"]):
                names = assets.index.get_level_values("name")
                w = pd.Series(assets["weight"].values, index=names)
                built = ~assets["extendable"].values
                if built.any():
                    const += float(
                        (
                            w[built]
                            * n.components[component].static.loc[names[built], attr]
                        ).sum()
                    )
                free = w[~built]
                if not free.empty:
                    variable = m[f"{component}-{attr}"]
                    expr.append((variable.sel(name=free.index) * free).sum())

            by_horizon.append(
                merge(expr) + const if expr else LinearExpression(None, m) + const
            )

        shares[region] = over_horizons(by_horizon, n)

    return shares, float(
        np.mean([float(np.abs(np.asarray(e.const)).mean()) for e in shares.values()])
    )


def installed_of(installed: pd.DataFrame | pd.Series, region: str, n: pypsa.Network):
    """What a region already carries, per horizon where the network spans several."""
    if installed.ndim == 1:
        return float(installed.get(region, 0.0))

    carried = installed.reindex(index=[region]).iloc[0]

    return xr.DataArray(
        carried.reindex(n.investment_periods).fillna(0.0).to_numpy(), dims=[PERIOD]
    )


def build_investment_shares(
    n: pypsa.Network,
    per: str,
    population: pd.Series,
) -> tuple[dict[str, LinearExpression], float]:
    """
    What every region invests in the horizon, per what it is measured against, as a
    linear expression.

    The counterpart of `n.statistics.expanded_capex` grouped by region: the annuity of
    the capacity the horizon decides on, which is the capex of the region less what is
    installed in it already. `build_cost_expression` carries the latter as the constant
    term of the capex expression for the non-extendable assets alone, so the installed
    capex of the extendable ones is taken off here as well and only the expansion is
    left. What is sunk is no decision of the horizon and is not what a region is asked
    to carry its share of.

    The investment hosts no potential, so it is taken per any other denominator, per
    head or per what industry draws over the average region, or left as it stands, see
    `spread_against`; the regions are the ones people are counted for.

    Under perfect foresight one share is built per investment period, out of the annuity
    that period is charged, so that the regions are levelled in every horizon rather
    than over the pathway as a whole. The annuities are left undiscounted: what is
    compared are the regions of one horizon against each other, and a discount common to
    them all says nothing about that, while carrying it would let evenness late in the
    pathway count for less than evenness early on. The measured side is discounted where
    it is read, so the discount is taken back off it, see `unweigh_periods`.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    per : str
        What the investment is taken per, see `INEQUALITY_DENOMINATORS`
    population : pd.Series
        People per region of the country, see `read_population`

    Returns
    -------
    tuple[dict[str, LinearExpression], float]
        Investment per region, and what a region already carries taken the same way,
        which is the magnitude an investment is on, see `dispersion_scale`
    """
    capex = group_expression_by_country(
        n.optimize.expressions.capex(groupby=location_grouper), level="location"
    )
    installed = unweigh_periods(
        n.statistics.installed_capex(
            groupby=location_grouper, aggregate_across_components=True
        ),
        n,
    )
    # A horizon is measured against what its regions hold in it, and a region holding
    # nothing in one of them carries no share
    if n.has_investment_periods:
        against = pd.DataFrame(
            {
                period: spread_against(n, per, population, population.index, period)
                for period in n.investment_periods
            }
        ).dropna()
        divisors = {
            region: xr.DataArray(row.to_numpy(), dims=[PERIOD])
            for region, row in against.iterrows()
        }
    else:
        against = spread_against(n, per, population, population.index)
        divisors = against.to_dict()
    if against.empty:
        raise ValueError(
            f"None of the regions {list(population.index)} holds what the investment "
            f"is taken per {per}, so none of them carries a share."
        )

    shares = {}
    for region, divisor in divisors.items():
        expr = capex.get(region, LinearExpression(None, n.model))
        shares[region] = (expr - installed_of(installed, region, n)) / divisor

    carried = installed.reindex(against.index).fillna(0.0).div(against)

    return shares, float(np.abs(carried.to_numpy()).mean())


def merge_shares(
    shares: dict[str, LinearExpression],
    alternative_objective: str,
) -> LinearExpression:
    """
    The share of every region as one expression over a dimension of its own.

    What `build_dispersion_objective` spreads and `constrain_inequality_range` holds
    together, built once so that the two read the same regions in the same order.

    Parameters
    ----------
    shares : dict[str, LinearExpression]
        Quantity spread over the regions, per region
    alternative_objective : str
        Name of the alternate objective function

    Returns
    -------
    LinearExpression
        Share of a region, over the region dimension
    """
    regions = pd.Index(shares, name="region")
    share = merge(list(shares.values()), dim="region").assign_coords(region=regions)

    if len(regions) < 2 or not (share.vars != -1).any():
        raise ValueError(
            f"{alternative_objective} spreads a quantity over the regions "
            f"{list(regions)}, none of which is free to carry more or less of it."
        )

    return share


def build_dispersion_objective(
    m,
    shares: dict[str, LinearExpression],
    alternative_objective: str,
) -> QuadraticExpression:
    """
    Spread a quantity as evenly as possible over the regions.

    How far the shares of the regions lie apart, the sum of the squared differences
    between every pair of them, see `inequality_dispersion`.

    The deviation from the mean is put into a variable of its own rather than squared
    where it stands, linopy squaring a single term at a time.

    Parameters
    ----------
    m : linopy.Model
        Model of the network to be optimized
    shares : dict[str, LinearExpression]
        Quantity spread over the regions, per region
    alternative_objective : str
        Name of the alternate objective function

    Returns
    -------
    QuadraticExpression
        Alternate objective function
    """
    share = merge_shares(shares, alternative_objective)
    deviation = share - share.sum("region") / len(shares)

    d = m.add_variables(coords=deviation.coords, name="inequality_deviation")
    m.add_constraints(deviation - d == 0, name="inequality_deviation_def")

    return len(shares) * (d * d).sum()


def build_difference_objective(
    m,
    shares: dict[str, LinearExpression],
    alternative_objective: str,
) -> LinearExpression:
    """
    Spread a quantity as evenly as possible over the regions, in absolute terms.

    The sum of the absolute differences between every pair of regions, see
    `inequality_difference`, each carried by a variable of its own bounded below by the
    difference either way round. Linear where `build_dispersion_objective` is
    quadratic, so the solve stays the LP the cost optimum is, and with a slope at its
    optimum, so the multiplier of the cost bound keeps a reading, see
    `constrain_inequality_range` for what the squares lose there.

    Parameters
    ----------
    m : linopy.Model
        Model of the network to be optimized
    shares : dict[str, LinearExpression]
        Quantity spread over the regions, per region
    alternative_objective : str
        Name of the alternate objective function

    Returns
    -------
    LinearExpression
        Alternate objective function
    """
    share = merge_shares(shares, alternative_objective)
    pairs = list(combinations(share.indexes["region"], 2))
    difference = merge(
        [share.sel(region=a) - share.sel(region=b) for a, b in pairs], dim="pair"
    ).assign_coords(pair=pd.Index([f"{a}-{b}" for a, b in pairs], name="pair"))

    d = m.add_variables(lower=0, coords=difference.coords, name="inequality_difference")
    m.add_constraints(d - difference >= 0, name="inequality_difference_upper")
    m.add_constraints(d + difference >= 0, name="inequality_difference_lower")

    return d.sum()


def share_rate(shares: dict[str, LinearExpression]) -> float:
    """The most a unit of a decision variable moves the share of a region by."""
    coeffs = [float(abs(expr.coeffs).max()) for expr in shares.values() if expr.nterm]
    if not coeffs:
        raise ValueError(
            "No decision of the horizon moves the share of a region, so there is "
            "nothing to size a cost against."
        )

    return max(coeffs)


def difference_scale(shares: dict[str, LinearExpression]) -> float:
    """
    The rate the absolute difference changes at, per unit of a decision variable.

    The counterpart of `dispersion_scale` for `build_difference_objective`, whose
    coefficients are one per pair and say as little about the decisions. A unit more in
    one region moves its difference to every other region by what it enters the share
    with, so the objective moves by at most `N - 1` times the largest such rate.

    Parameters
    ----------
    shares : dict[str, LinearExpression]
        Quantity spread over the regions, per region

    Returns
    -------
    float
        Scale of the objective, in objective units per unit of a decision variable
    """
    return (len(shares) - 1) * share_rate(shares)


def dispersion_scale(shares: dict[str, LinearExpression], reference: float) -> float:
    """
    The rate the dispersion changes at, per unit of a decision variable.

    What `regularise_with_cost` weighs a cost against, in place of the largest
    coefficient of a linear objective. The coefficients of the quadratic carry no such
    reading: `build_dispersion_objective` puts the number of regions on every squared
    deviation whatever the shares are measured in.

    A sum of squares is flat at its optimum, so a linear term added to it does not trade
    against its value but displaces it: a gradient `g` moves the deviation of a region
    by `g / (2 N)`. Sizing a cost against `2 N` times the magnitude a share is on
    therefore bounds by `delta` how far a region is pushed off even, measured in the
    share itself, which is what `delta` bounds on a linear objective as well.

    Parameters
    ----------
    shares : dict[str, LinearExpression]
        Quantity spread over the regions, per region
    reference : float
        Magnitude a share of a region is on, what a region carries as the network
        stands, reported by the builder the shares come from

    Returns
    -------
    float
        Scale of the objective, in objective units per unit of a decision variable
    """
    if not reference > 0:
        raise ValueError(
            "The shares are on no magnitude at all, so there is nothing to size a cost "
            "against."
        )

    return 2 * len(shares) * reference * share_rate(shares)


def build_inequality_shares(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    population: pd.Series | None = None,
) -> tuple[dict[str, LinearExpression], float]:
    """
    The quantity an inequality feature spreads, per region.

    What the two formulations of inequality are built from alike, see
    `build_inequality_objective` for the one making it the objective and
    `constrain_inequality_range` for the one holding it within a range.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    weights_config : dict
        Carrier weights of the alternate objective function
    alternative_objective : str
        Name of the alternate objective function
    country : str | None
        Country the study is about, or None for a study without one
    population : pd.Series | None
        People per region, needed by the objectives spreading a quantity per head

    Returns
    -------
    tuple[dict[str, LinearExpression], float]
        Share per region and the magnitude a share is on, see `dispersion_scale`
    """
    feature = parse_feature(alternative_objective)
    if base_feature(feature) == INEQUALITY_INVESTMENT:
        if population is None or population.empty:
            raise ValueError(
                f"{alternative_objective} spreads the investment of the horizon over "
                "the regions people are counted for, of which none are known."
            )
        return build_investment_shares(n, parse_denominator(feature), population)

    return build_weighted_shares(
        n, weights_config, alternative_objective, country, population
    )


def constrain_inequality_range(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    span: float,
    population: pd.Series | None = None,
) -> None:
    """
    Hold the regions within a range of one another, in place of spreading them evenly.

    The counterpart of `build_inequality_objective`, which measures how far the regions
    lie apart and minimizes it. A sum of squares is flat at its minimum, so the run
    stops where nothing more is to be gained and the multiplier of its cost bound goes
    to zero with it, see `near_optimal_mu`, leaving nothing the result can be priced
    with. Bounding the spread and minimizing the cost instead puts the same frontier the
    other way round: what comes back is what the evenness costs, in currency, and every
    multiplier of the run is a price already.

    The spread is the range the shares lie in rather than the sum of their squared
    deviations, a quantity linopy carries in a constraint and one region pair of rows
    rather than one per pair of regions. A `span` of a thousandth of a share is even for
    anything a decision rests on and stands well clear of what a solver resolves.

    A perfect foresight run gets one range per investment period, holding the regions
    together in every horizon it passes through rather than only where it ends up.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    weights_config : dict
        Carrier weights of the alternate objective function
    alternative_objective : str
        Name of the alternate objective function
    country : str | None
        Country the study is about, or None for a study without one
    span : float
        Range the shares of the regions are held within, in the unit of a share
    population : pd.Series | None
        People per region, needed by the objectives spreading a quantity per head
    """
    if span < 0:
        raise ValueError(
            f"{alternative_objective} holds its regions within {span}, which no two of "
            "them lie apart by less than."
        )

    shares, _ = build_inequality_shares(
        n, weights_config, alternative_objective, country, population
    )
    share = merge_shares(shares, alternative_objective)

    m = n.model
    coords = [share.indexes[PERIOD]] if PERIOD in share.dims else []
    upper = m.add_variables(name="inequality_upper", coords=coords)
    lower = m.add_variables(name="inequality_lower", coords=coords)
    m.add_constraints(share - upper <= 0, name="inequality_upper_bound")
    m.add_constraints(share - lower >= 0, name="inequality_lower_bound")
    m.add_constraints(upper - lower <= span, name="inequality_range")

    logger.info(
        f"Holding the {len(shares)} regions of {alternative_objective} within a range "
        f"of {span:.3e} in each of {max(len(coords[0]) if coords else 1, 1)} horizons "
        "and minimizing the cost under it."
    )


def build_inequality_objective(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    sense: int,
    population: pd.Series | None = None,
    measure: str = "",
) -> tuple[LinearExpression | QuadraticExpression, float]:
    """
    Build an objective function spreading a quantity as evenly as possible over the
    regions.

    Every region contributes a share that is comparable across regions of different
    size: what it invests per head, see `build_investment_shares`, or how much of its
    own potential it takes up, see `build_weighted_shares`, or either per what else
    the name says. The objective is how far
    those shares lie apart, by the measure the objective names: the sum of their
    squared differences, see `build_dispersion_objective`, or of their absolute ones,
    see `build_difference_objective`.

    Minimizing a sum of squares or of absolute values is convex; the same objective
    maximized is not, and is refused.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized
    weights_config : dict
        Carrier weights of the alternate objective function
    alternative_objective : str
        Name of the alternate objective function
    country : str | None
        Country the study is about, or None for a study without one
    sense : int
        Optimization sense of alternate objective function
    population : pd.Series | None
        People per region, needed by the objectives spreading a quantity per head
    measure : str
        How the spread is measured, see `parse_measure`: `QUADRATIC` for the sum of
        the squared differences, `DIFFERENCE` for the sum of the absolute ones

    Returns
    -------
    tuple[LinearExpression | QuadraticExpression, float]
        Alternate objective function and the rate it changes at, `set_mga_objective`
        normalising the one by the other, see `dispersion_scale` and `difference_scale`
    """
    if sense < 0:
        raise NotImplementedError(
            "Maximizing how unevenly a quantity is spread is not supported: the sum of "
            "squares is convex, as is the one of absolute differences, so only its "
            "minimization is a problem a solver can hand back the optimum of."
        )
    if measure not in (QUADRATIC, DIFFERENCE):
        raise ValueError(
            f"{alternative_objective} names {measure or 'no measure'} to spread its "
            f"quantity by; an objective is built for {QUADRATIC} or {DIFFERENCE}."
        )

    shares, reference = build_inequality_shares(
        n, weights_config, alternative_objective, country, population
    )

    if measure == DIFFERENCE:
        return (
            build_difference_objective(n.model, shares, alternative_objective),
            difference_scale(shares),
        )

    return (
        build_dispersion_objective(n.model, shares, alternative_objective),
        dispersion_scale(shares, reference),
    )
