# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The quantities the mga study optimizes for and measures afterwards.

A feature is defined once, by the carrier weights of the mga config, and is read twice:
`prepare_mga` turns it into an objective function over the decision variables and
`evaluate_features` measures it on the solved network. Both go through
`objective_weights`, or through `equality_shares` where the feature is about how evenly
a quantity is spread rather than how much of it there is, so that what a run is
optimized for is what is reported for it.

The rows holding a run near the cost optimum are named here for the same reason:
`prepare_mga` writes them and the evaluation reads the multiplier of the one belonging
to the country back off the solved network, see `near_optimal_mu`.

The wildcard a run is named by is built and read back here as well, so that the
workflow and everything reading the results split it the same way.
"""

import logging
import re
from collections.abc import Callable

import numpy as np
import pandas as pd
import pypsa
from pypsa.statistics import port_efficiency

from scripts._regional import country_grouper, get_cross_border_components

logger = logging.getLogger(__name__)

NO_COUNTRY: str = "no_country"
STATIC: str = "static"
DYNAMIC: str = "dynamic"

EQUALITY: str = "equality"
EQUALITY_INVESTMENT: str = "equality_investment"
# What a share is taken per where its feature names none, see
# `EQUALITY_DENOMINATORS`
POTENTIAL: str = "potential"

NEAR_COST_OPTIMALITY: str = "near_cost_optimality"
FOREIGN_COST_OPTIMALITY: str = f"{NEAR_COST_OPTIMALITY}_foreign"
MU_FLOOR: str = "mu_floor"
COST_WEIGHT: str = "cost_weight"
COST_OBJECTIVE: str = "cost_objective"
OBJECTIVE_SCALE: str = "objective_scale"

# A range an objective holds its regions within, written in the decimal the slack
# is written in so that one value spells one run, see `parse_range`
RANGE = re.compile(r"_R(?P<range>[0-9]+(?:\.[0-9]+)?)$")


def near_optimal_mu(n: pypsa.Network) -> float:
    """
    Read the rate a solved network trades its objective for currency at.

    The scale everything the mga problem measures is on. Dividing a multiplier of the
    mga problem by it states the same quantity in currency again: a nodal price becomes
    a price per MWh, and the weight an objective puts on a decision variable becomes the
    premium per unit that makes the alternative the cost optimum of a market. Finke,
    Weber and Bertsch (2026), https://doi.org/10.1016/j.ejor.2026.03.032.

    What a run pays for a unit of capital is what stationarity puts on it: the
    multiplier of the cost row of the country, the weight the regularisation already
    prices cost with, see `regularise_with_cost`, and what the objective prices it with
    of its own accord, see `COST_OBJECTIVE`. Dividing by the multiplier alone overstates
    every price by the share the others carry, so all three are read and added.

    The capital layer is the one a price is read off: a system carrying no fuel prices
    a megawatt hour by what the capacity serving it costs, not by what it burns. An
    objective naming one layer of the cost and not the other, `min-capex` pricing
    capital and `min-opex` operation, leaves the two a factor apart, and what is read
    off the layer this rate does not belong to is out by it. Every other objective
    weighs the two alike and carries no such split.

    An objective that is itself the cost of the country prices it at one, and the rate
    stands on that whatever the budget does. Its row is slack by construction, a cost
    being minimized under a bound above its own minimum, and carries the multiplier of
    zero that goes with it; the bound is kept all the same, so that a level of evenness
    the budget cannot pay for comes back as an infeasibility rather than as a premium.

    A cost optimal run carries no such row and its multipliers are prices already, which
    is what the neutral factor of one stands for.

    A multiplier at zero is the answer wherever the budget buys no improvement any more,
    the feature held by a floor of its own rather than by what a euro can move. The row
    is then tight without carrying a price, an active constraint of multiplier zero, so
    a run cannot be told by whether its costs reach the bound. What passes for zero is
    written onto the row when the run is set up, see `MU_FLOOR`: below it a multiplier
    is either under what the solver tells apart from zero or under the weight the
    objective already prices cost with itself, and states nothing either way. The gate
    is on the multiplier alone: the weight is positive whatever the budget does, and a
    rate resting on it would price a run by the term that breaks its degeneracy rather
    than by its budget. A network solved before the rows carried their type or their
    reading is refused rather than mistaken for a cost optimal one.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    float
        Rate the objective is traded for currency at, in objective units per unit of
        currency, one on a cost optimal network and nan where the budget carries no
        price of its own
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty:
        untyped = (
            rows.index[
                rows.index.str.startswith(NEAR_COST_OPTIMALITY)
                & (rows["type"] != FOREIGN_COST_OPTIMALITY)
            ]
            if not rows.empty
            else rows.index
        )
        if not untyped.empty:
            raise ValueError(
                f"The rows {list(untyped)} hold this run near the cost optimum, none of "
                f"them typed {NEAR_COST_OPTIMALITY}: the network was solved before the "
                "rows carried what they hold down, which is all that tells the country "
                "apart from its neighbours. Solve it again to read prices off it."
            )
        return 1.0

    if len(home) > 1:
        raise ValueError(
            f"A run is held near the cost optimum by one row of its own country, not "
            f"by {list(home)}."
        )

    unread = [
        column
        for column in (MU_FLOOR, COST_WEIGHT, COST_OBJECTIVE)
        if column not in rows or pd.isna(rows.at[home[0], column])
    ]
    if unread:
        raise ValueError(
            f"The row {home[0]} holds this run near the cost optimum without carrying "
            f"{unread}, what its multiplier has to stand out against and what has to "
            "be added to it: the network was solved before the reading was written, "
            "and a multiplier of its own order would be read as a price. Solve it "
            "again to read prices off it."
        )

    # The row bounds the costs from above, where a multiplier is negative by convention
    mu = -rows.at[home[0], "mu"]
    priced = float(rows.at[home[0], COST_OBJECTIVE])
    floor = float(rows.at[home[0], MU_FLOOR])
    if not priced and not mu > floor:
        logger.warning(
            f"The near optimal cost row {home[0]} carries the multiplier {mu:.3e}, "
            f"which does not stand out against the {floor:.3e} it has to: the budget "
            "is not what holds this run, whether or not its costs reach the bound, so "
            "there is no rate to state anything of it in currency at."
        )
        return float("nan")

    return float(priced + mu + rows.at[home[0], COST_WEIGHT])


def near_optimal_country(n: pypsa.Network) -> str | None:
    """
    The country a solved network is held near the cost optimum of.

    What `near_optimal_mu` states in currency and, with it, the one region of the run a
    price may be read for: a neighbour enters the objective only through the row
    bounding its own costs, see `set_mga_constraints`, so its multipliers come out on a
    scale of their own. A row over the whole network prices every country alike and
    names none, which is what the missing country stands for, and so does a cost optimal
    run carrying no row at all.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    str | None
        Country the run belongs to, none where every country is on the same scale
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty or home[0] == NEAR_COST_OPTIMALITY:
        return None

    return home[0].removeprefix(f"{NEAR_COST_OPTIMALITY}_")


def objective_scale(n: pypsa.Network) -> float:
    """
    The rate the objective of a solved network was normalised by.

    An objective whose coefficients say nothing about the units its quantity is measured
    in is divided by the rate it changes at before it is solved, see
    `build_equality_objective`, so that a share of it means the same as on an objective
    naming a capacity. What is measured off the solved network is on the scale of the
    quantity itself, so dividing it by this is what compares the two.

    A cost optimal run carries no cost row and no objective of its own to normalise,
    which is what the neutral factor of one stands for. A run whose row carries no scale
    was solved before it was written, and is refused the way `near_optimal_mu` refuses
    one: the four annotations of the row are written in one go, so a missing scale says
    the same as a missing floor, and a feature measured against an objective on another
    scale states a deviation that is all scale.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    float
        Rate the objective was divided by, one where it was left as it stands
    """
    rows = n.global_constraints
    home = rows.index[rows["type"] == NEAR_COST_OPTIMALITY]
    if home.empty:
        return 1.0

    if OBJECTIVE_SCALE not in rows or pd.isna(rows.at[home[0], OBJECTIVE_SCALE]):
        raise ValueError(
            f"The row {home[0]} holds this run near the cost optimum without carrying "
            f"the {OBJECTIVE_SCALE} its objective was normalised by: the network was "
            "solved before the scale was written, and what is measured off it would be "
            "read against an objective on another scale. Solve it again to check it."
        )

    return float(rows.at[home[0], OBJECTIVE_SCALE])


def mga_wildcards(scenario: dict) -> dict[tuple[str, str], str]:
    """
    The `{mga}` wildcard of the cost optimal run and of every near optimal one.

    The study spans one run per objective, slack and planning horizon, so the two
    scenario wildcards of the mga study are crossed here the way `expand` crosses the
    others. Objectives are added by the scenario config, see `config/config.mga.yaml`,
    so a run without one yields the cost optimal pathway alone.

    Parameters
    ----------
    scenario : dict
        Configuration of the scenario wildcards

    Returns
    -------
    dict[tuple[str, str], str]
        Wildcard of every run, keyed by the objective and slack it stands for
    """
    return {("", ""): ""} | {
        (alternative_objectives, slack): f"_{alternative_objectives}_{slack}"
        for alternative_objectives in scenario.get("alternative_objectives") or []
        for slack in scenario.get("slack") or []
    }


def parse_mga_wildcard(mga: str) -> tuple[str, str]:
    """
    Read the objective and slack of a run back off its wildcard, see `mga_wildcards`.

    Parameters
    ----------
    mga : str
        Wildcard of the run, e.g. "_min-imports_PE_0.05", empty for the cost optimal one

    Returns
    -------
    tuple[str, str]
        Objective and slack of the run, both empty for the cost optimal one
    """
    if not mga:
        return "", ""

    alternative_objective, sep, slack = mga.removeprefix("_").rpartition("_")
    if not sep:
        raise ValueError(
            f"The wildcard {mga} names neither the cost optimal run, whose wildcard is "
            "empty, nor an objective and the slack it is searched at."
        )

    return alternative_objective, slack


def parse_optimization_sense(alternative_objective: str) -> int:
    """
    Parse the optimization sense of an alternate objective function.

    Parameters
    ----------
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-capex"

    Returns
    -------
    int
        +1 for minimization, -1 for maximization
    """
    sense = alternative_objective.split(sep="-")[0]
    if sense.startswith("min"):
        return +1
    if sense.startswith("max"):
        return -1
    raise ValueError(f"Could not parse optimization sense {sense}")


def parse_feature(alternative_objective: str) -> str:
    """
    Parse the feature an alternate objective function optimizes for.

    Parameters
    ----------
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-imports_PE"

    Returns
    -------
    str
        Name of the feature, e.g. "imports_PE"
    """
    feature = alternative_objective.split(sep="-", maxsplit=1)[-1]

    return RANGE.sub("", feature)


def parse_range(alternative_objective: str) -> float | None:
    """
    Parse the range an alternate objective function holds its regions within.

    A feature may be optimized for at several levels of evenness, so the level is named
    in the objective rather than in a feature of its own: `min-equality_wind_R0.01`
    holds the regions within a hundredth of a share and minimizes what that costs, see
    `constrain_equality_range`. The feature keeps its name, see `parse_feature`, so that
    every level is measured as the same quantity and reads back as one.

    Written as a decimal, the way a slack is, so that a value has one spelling and one
    run: `R0.001` rather than `R1e-3`, which would also spell `R1E-3` and `R1.0e-3`, and
    would need the minus of an exponent in a name the sense is already separated by.

    Parameters
    ----------
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-equality_wind_R0.01"

    Returns
    -------
    float | None
        Range named by the objective, none where it names none
    """
    found = RANGE.search(alternative_objective)

    return None if found is None else float(found["range"])


def measures_imports(feature: str) -> bool:
    """
    Whether a feature counts what enters the country rather than what happens in it.

    Parameters
    ----------
    feature : str
        Name of the feature or of the objective function measuring it

    Returns
    -------
    bool
        Whether the feature is about imports
    """
    return "import" in feature


def measures_equality(feature: str) -> bool:
    """
    Whether a feature counts how evenly a quantity is spread rather than how much of it
    there is.

    Parameters
    ----------
    feature : str
        Name of the feature or of the objective function measuring it

    Returns
    -------
    bool
        Whether the feature is about the spread over the regions
    """
    return EQUALITY in feature


def parse_denominator(feature: str) -> str:
    """
    Read what a feature takes its shares per off its name, see `EQUALITY_DENOMINATORS`.

    Parameters
    ----------
    feature : str
        Name of the feature, e.g. "equality_wind_capita"

    Returns
    -------
    str
        Name of the denominator, `POTENTIAL` where the feature names none
    """
    for denominator in EQUALITY_DENOMINATORS:
        if feature.endswith(f"_{denominator}"):
            return denominator

    return POTENTIAL


def base_feature(feature: str) -> str:
    """
    The feature a variant takes its carrier weights from.

    A feature named after a denominator is the same quantity spread over something else,
    so it is defined once and named twice: `equality_wind_capita` carries the weights of
    `equality_wind`. A name that is defined in its own right keeps them, so a feature may
    always override what it would otherwise borrow.

    Parameters
    ----------
    feature : str
        Name of the feature, e.g. "equality_wind_capita"

    Returns
    -------
    str
        Name the weights are defined under
    """
    return feature.removesuffix(f"_{parse_denominator(feature)}")


def get_feature_weights(features_config: dict, feature: str) -> dict:
    """
    Look up the carrier weights a feature is defined by.

    Parameters
    ----------
    features_config : dict
        Features of the mga config
    feature : str
        Name of the feature, e.g. "imports_PE"

    Returns
    -------
    dict
        Weights per component, split into "static" and "dynamic" attributes
    """
    features = features_config or {}
    name = feature if feature in features else base_feature(feature)
    if name not in features:
        raise ValueError(
            f"There is no feature {feature} in the mga config to take weights from."
        )

    return (features[name] or {})["weights"]


def get_objective_weights(mga_config: dict, alternative_objective: str) -> dict:
    """
    Look up the carrier weights an alternate objective function is built from.

    An objective without weights of its own, given under `mga: alternative_objectives:`,
    optimizes for the feature of the same name, so that a study measuring a quantity can
    search along it without defining it twice.
    The costs and the emissions are measured by an expression of the network instead,
    see `set_mga_objective`, and carry no weights at all, which is what an empty mapping
    stands for.

    Parameters
    ----------
    mga_config : dict
        Configuration for mga study
    alternative_objective : str
        Name of the alternate objective function, e.g. "min-imports_PE"

    Returns
    -------
    dict
        Weights per component, split into "static" and "dynamic" attributes, empty
        where the objective is built from an expression rather than from weights
    """
    objectives = mga_config.get("alternative_objectives", None) or {}
    objective = objectives.get(alternative_objective, None) or {}
    weights = objective.get("weights", None)
    if weights is not None:
        return weights

    features = mga_config.get("features", None) or {}
    feature = parse_feature(alternative_objective)
    feature = feature if feature in features else base_feature(feature)

    return (features.get(feature, None) or {}).get("weights", None) or {}


def carrier_weights(static: pd.DataFrame, carriers: dict | None) -> pd.Series:
    """
    Spread the carrier weights of the mga config over the components.

    Parameters
    ----------
    static : pd.DataFrame
        Static data of the component class
    carriers : dict | None
        Weight per carrier, or None to weight nothing

    Returns
    -------
    pd.Series
        Weight per component
    """
    weights = pd.Series(0.0, index=static.index)
    for carrier, const in (carriers or {}).items():
        weights[static["carrier"] == carrier] = const

    return weights


def in_country(
    n: pypsa.Network,
    component: str,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
) -> pd.Series:
    """
    Mask of the components that sit in the country.

    Grouped the same way the costs are, see `country_grouper`. That grouping is the
    expensive part of measuring a feature and is the same for every country, so a caller
    walking over more than one hands in a dictionary to keep it in.

    Parameters
    ----------
    n : pypsa.Network
        Network to be measured
    component : str
        Name of the component class
    country : str | None
        Country the study is about, or None for a study without one
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    Returns
    -------
    pd.Series
        Whether the component belongs to the country, all True if there is none
    """
    if not country:
        return pd.Series(True, index=n.components[component].static.index)

    if groupers is None:
        groupers = {}

    return groupers.setdefault(component, country_grouper(n, component)) == country


def import_direction(
    n: pypsa.Network,
    component: str,
    country: str | None,
    cross_border: dict[str, pd.Series],
    groupers: dict[str, pd.Series] | None = None,
) -> pd.Series:
    """
    Weight of a connector by the direction it carries an import in.

    Connectors are counted by the direction they cross the border in, see
    `get_cross_border_components`.

    A fuel bought outside the model crosses no border: its connector hangs off the
    atmosphere it takes the embedded carbon from, which belongs to no country, and
    reading a direction off that would make every foreign import an export of the
    country. Such a connector counts wherever it arrives in the country instead.
    Its flow is measured at the same atmospheric port, so the efficiency turns it
    into the energy delivered, the way the import limit reads these links.

    Parameters
    ----------
    n : pypsa.Network
        Network to be measured
    component : str
        Name of the component class
    country : str | None
        Country the study is about, or None for a study without one
    cross_border : dict[str, pd.Series]
        Sign per component, as returned by `get_cross_border_components`
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    Returns
    -------
    pd.Series
        Weight per component
    """
    static = n.components[component].static
    direction = cross_border[component].astype(float)

    external = static["carrier"].str.contains("import", na=False)
    if not external.any():
        return direction

    arriving = in_country(n, component, country, groupers) * static["efficiency"]

    return direction.where(~external, arriving)


def port_weights(
    n: pypsa.Network, component: str, attr: str, w: pd.Series
) -> tuple[str, pd.Series]:
    """
    Move a weight on the flow at a port over to the variable that flow follows.

    Only the flow at the first port is a variable of the model, `Link-p` and `Line-s`.
    The flows at the other ports exist on the solved network alone and follow it by the
    efficiency the port injects with, `p0 = p` and `p1 = -efficiency * p`, so weighting
    one of them is weighting that variable by the efficiency. A feature is then about
    what a converter delivers rather than about what it draws, with every vintage
    counted by the efficiency it was built with.

    The efficiency has to be a constant for the two flows to stay proportional. Where
    it follows the weather, as the coefficient of performance of a heat pump does, the
    variable itself is to be weighted.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    component : str
        Name of the component class
    attr : str
        Name of the attribute, a port such as "p1" or a variable such as "p"
    w : pd.Series
        Weight per component

    Returns
    -------
    tuple[str, pd.Series]
        Name of the variable and the weight on it, both unchanged where the attribute
        is not a port
    """
    base = attr.rstrip("0123456789")
    port = attr[len(base) :]
    if not port or port not in n.components[component].ports:
        return attr, w

    efficiency = port_efficiency(n, component, port, dynamic=True)
    if isinstance(efficiency, pd.DataFrame):
        efficiency = efficiency[w.index]
        varying = efficiency.columns[efficiency.nunique() > 1]
        if not varying.empty:
            raise NotImplementedError(
                f"The efficiency of {sorted(varying)} varies over the snapshots, so "
                f"their {attr} is no constant multiple of the flow the model decides "
                f"on. Weight {base} instead."
            )
        efficiency = efficiency.iloc[0]

    # A passive branch names its ports after the power flowing over it rather than
    # after its variable, see `solved_values`
    variable = "s" if component in n.passive_branch_components else base

    return variable, -w * efficiency[w.index].to_numpy()


def objective_weights(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    imports: bool = False,
    groupers: dict[str, pd.Series] | None = None,
) -> dict[tuple[str, str, str], pd.Series]:
    """
    Spread the carrier weights of the mga config over the decision variables.

    Import features weight the connectors crossing the border by their direction,
    everything else weights components by their carrier. A fuel bought outside the
    model crosses no border and is counted where it arrives, see `import_direction`.

    A weight on the flow at a port is moved over to the variable that flow follows and
    is scaled by the efficiency of the port, see `port_weights`. Weights meeting on the
    same variable that way are added up.

    Only the country is measured. Capacities abroad are fixed to the cost optimum
    anyway, but their dispatch stays free, so without the restriction a national
    objective would be met by redispatching the rest of the model.

    Components left without a weight, by their carrier or by the region, are dropped
    rather than carried along at zero: they would add nothing but one variable per
    snapshot to the positive part an import objective is taken over.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    weights_config : dict
        Weights per component, see `get_objective_weights`
    country : str | None
        Country the study is about, or None for a study without one
    imports : bool
        Whether to count the connectors crossing the border by their direction
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    Returns
    -------
    dict[tuple[str, str, str], pd.Series]
        Weight per component, keyed by attribute kind, component class and the variable
        the weight applies to
    """
    unknown = set(weights_config) - {STATIC, DYNAMIC}
    if unknown:
        raise ValueError(
            f"Weights are split into the {STATIC} and {DYNAMIC} attributes of a "
            f"component, in the terms pypsa keeps them in, not into {sorted(unknown)}."
        )

    cross_border = get_cross_border_components(country, n) if imports else {}

    weights = {}
    for kind in (STATIC, DYNAMIC):
        for component, attrs in (weights_config.get(kind) or {}).items():
            comp = n.components[component]
            static = comp.static
            home = in_country(n, component, country, groupers)
            direction = (
                import_direction(n, component, country, cross_border, groupers)
                if kind == DYNAMIC and component in cross_border
                else None
            )
            for attr, carriers in (attrs or {}).items():
                w = carrier_weights(static, carriers)
                if kind == STATIC:
                    w = w.where(home & static.index.isin(comp.extendables), 0.0)
                elif direction is not None:
                    w = direction * (w if carriers else 1.0)
                else:
                    # Whatever is not a connector counts where it sits: the primary
                    # energy a country buys for itself is an import, and the dispatch
                    # of an asset is only part of a national objective inside the country
                    w = w.where(home, 0.0)

                w = w[w != 0]
                if w.empty:
                    continue

                if kind == DYNAMIC:
                    attr, w = port_weights(n, component, attr, w)

                key = (kind, component, attr)
                if key in weights:
                    w = w.add(weights[key], fill_value=0.0)
                weights[key] = w

    return weights


def equality_shares(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
    per: str = POTENTIAL,
    population: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Spread the carrier weights of the mga config over the regions a quantity is shared
    out between.

    An equality feature is not about how much of a quantity there is but about how
    evenly the regions carry it, so every weight is divided by what its region could
    host at most. A region then contributes the share of its own potential that is
    taken up, which is comparable across regions of different size and wind resource,
    and the weights stay constants of a linear expression, see
    `build_equality_objective`.

    The potential of a region is the potential of what may still be built there plus
    what already stands: the land use constraint takes the existing capacity off the
    potential of the extendable asset, so the two add up to the land the region has.
    Whatever is already built is part of the fleet a region carries and is counted with
    it, unlike in `objective_weights`, where a fixed capacity would only add a constant
    to a linear objective.

    Only static nominal capacities are measured this way. A region hosting a share of
    the turbines is what the feature is about, and a flow has no potential to be
    measured against.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    weights_config : dict
        Weights per component, see `get_objective_weights`
    country : str | None
        Country the study is about, or None for a study without one
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place
    per : str
        Name of what a region is measured against, see `EQUALITY_DENOMINATORS`
    population : pd.Series | None
        People per region, what the denominator spreading a quantity per head counts

    Returns
    -------
    pd.DataFrame
        Region, weight and extendability per component, keyed by component class,
        attribute and component, the weights normalised by what the region is measured
        against
    """
    columns = ["region", "weight", "extendable"]
    unknown = set(weights_config) - {STATIC}
    if unknown:
        raise ValueError(
            f"An equality feature is measured on the {STATIC} nominal capacities a "
            f"region hosts, not on its {sorted(unknown)} attributes."
        )

    entries = []
    for component, attrs in (weights_config.get(STATIC) or {}).items():
        comp = n.components[component]
        static = comp.static
        if "bus" not in static:
            raise ValueError(
                f"A component of {component} hangs off more than one bus, so there is "
                "no region carrying it."
            )
        home = in_country(n, component, country, groupers)
        for attr, carriers in (attrs or {}).items():
            w = carrier_weights(static, carriers).where(home, 0.0)
            w = w[w != 0]
            if w.empty:
                continue

            assets = static.loc[w.index]
            extendable = assets.index.isin(comp.extendables)
            potential = assets[f"{attr}_max"].where(extendable, assets[attr])
            if not np.isfinite(potential).all():
                unlimited = list(potential.index[~np.isfinite(potential)])
                raise ValueError(
                    f"The components {unlimited} carry no {attr}_max, so there is "
                    "nothing to measure the share of their region against."
                )

            entries.append(
                pd.DataFrame(
                    {
                        "component": component,
                        "attr": attr,
                        "name": w.index,
                        "region": assets["bus"]
                        .map(n.buses["location"])
                        .fillna(assets["bus"])
                        .values,
                        "weight": w.values,
                        "potential": (w * potential).values,
                        "extendable": extendable,
                    }
                )
            )

    if not entries:
        return pd.DataFrame(columns=columns)

    shares = pd.concat(entries, ignore_index=True)
    against = EQUALITY_DENOMINATORS[per](n, population, shares)

    # A region measured against nothing carries no share and would only divide by zero
    shares = shares[shares["region"].map(against) > 0].copy()
    shares["weight"] /= shares["region"].map(against)

    return shares.set_index(["component", "attr", "name"])[columns]


def equality_deviations(shares: pd.Series) -> pd.Series:
    """
    How far every region lies from the mean of them all.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region

    Returns
    -------
    pd.Series
        Deviation from the mean, per region
    """
    return shares - shares.mean()


def equality_dispersion(shares: pd.Series) -> float:
    """
    How unevenly a quantity is spread over the regions.

    The sum of the squared differences between every pair of regions, taken as the
    number of regions times their squared deviation from the mean,
    `sum_{i<j} (x_i - x_j)^2 = N * sum_i (x_i - mean)^2`. The second form is the one
    `build_equality_objective` hands the solver, one term per region rather than one
    per pair, so both sides of the optimization state the same quantity.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `equality_shares`

    Returns
    -------
    float
        Dispersion of the shares, zero where they are all the same
    """
    if len(shares) < 2:
        return 0.0

    return float(len(shares) * (equality_deviations(shares) ** 2).sum())


def industrial_electricity(n: pypsa.Network) -> pd.Series:
    """
    What industry draws from the grid in a year, per region.

    A denominator of its own for the equality features, see `EQUALITY_DENOMINATORS`,
    which spreads a capacity over what industry there is to serve rather than over the
    land there is to build on. Read off the loads rather than off their dispatch, so
    that it is the same constant before a solve and after one.

    Parameters
    ----------
    n : pypsa.Network
        Network, solved or not

    Returns
    -------
    pd.Series
        Electricity industry draws over the horizon, per region
    """
    loads = n.loads[n.loads["carrier"] == "industry electricity"]
    if loads.empty:
        return pd.Series(dtype=float)

    drawn = n.get_switchable_as_dense("Load", "p_set")[loads.index]
    drawn = drawn.mul(n.snapshot_weightings.objective, axis=0).sum()
    regions = n.buses["location"].reindex(loads["bus"]).fillna(loads["bus"])

    return drawn.groupby(regions.values).sum()


def equality_range(shares: pd.Series) -> float:
    """
    How far the most and the least developed region lie apart.

    What `constrain_equality_range` holds down, read back off the solved network. Only
    the two regions at the ends carry it, so it says what the widest gap is rather than
    how the rest are spread, which is what `equality_dispersion` says instead.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `equality_shares`

    Returns
    -------
    float
        Range the shares lie in, zero where they are all the same
    """
    if len(shares) < 2:
        return 0.0

    return float(shares.max() - shares.min())


def equality_gini(shares: pd.Series) -> float:
    """
    How unequally a quantity is spread over the regions, on the Gini scale.

    The mean absolute difference between every pair of regions over twice their mean:
    zero where every region carries the same, approaching one where one region carries
    everything. Dimensionless and bounded, unlike `equality_dispersion`, so the spread
    of one quantity compares with that of another and of another horizon.

    Measured after the fact rather than optimized for. A sum over pairs of absolute
    differences is neither linear nor a square linopy carries in an objective, which is
    what `build_dispersion_objective` spreads a quantity by instead.

    Every region weighs the same, as it does in the other measures. A quantity already
    stated per head, see `build_investment_shares`, is spread over regions accordingly
    rather than over the people living in them.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `equality_shares`

    Returns
    -------
    float
        Gini coefficient of the shares, zero where they are all the same and nan where
        a share comes out negative, which it is not defined over
    """
    values = np.sort(shares.to_numpy(dtype=float))
    if values.size < 2:
        return 0.0

    if (values < 0).any():
        logger.warning(
            f"The shares {list(np.round(values, 6))} hold a negative one, which no "
            "share of a potential is, and which the Gini coefficient is not defined "
            "over."
        )
        return float("nan")

    total = values.sum()
    if not total > 0:
        return 0.0

    rank = np.arange(1, values.size + 1)

    return float(
        2 * (rank * values).sum() / (values.size * total)
        - (values.size + 1) / values.size
    )


def equality_marginal(shares: pd.Series) -> pd.Series:
    """
    What one more unit in a region costs the objective it is spread evenly by.

    The gradient of `equality_dispersion`, `2 * N * (x_i - mean)`, the mean moving with
    the region contributing nothing to it. Negative where a region carries less than
    the others, which is where the objective calls for more.

    Parameters
    ----------
    shares : pd.Series
        Quantity spread over the regions, per region, see `equality_shares`

    Returns
    -------
    pd.Series
        Rate the dispersion changes at, per region
    """
    return 2 * len(shares) * equality_deviations(shares)


def on_average_region(
    counted: pd.Series | None, regions: pd.Index, what: str
) -> pd.Series:
    """
    A count of something a region holds, taken relative to the average region.

    What divides a share is then the order of one however many people or megawatt hours
    it counts, which leaves the share in the unit of the quantity rather than of the
    count. The ratios between the regions are untouched, so every measure reads the
    same spread, and the objective is spared a scale of its own from the units.

    Parameters
    ----------
    counted : pd.Series | None
        What every region holds, per region
    regions : pd.Index
        Regions a share is spread over
    what : str
        Name of the count, for the error where none of it is known

    Returns
    -------
    pd.Series
        Count of the region over that of the average one, per region
    """
    against = (
        pd.Series(dtype=float)
        if counted is None
        else counted.reindex(regions).fillna(0.0)
    )
    if not (against > 0).any():
        raise ValueError(
            f"The regions {list(regions)} are to be measured against the {what} they "
            "hold, of which none is known."
        )

    return against / against[against > 0].mean()


def potential_hosted(
    n: pypsa.Network, population: pd.Series | None, shares: pd.DataFrame
) -> pd.Series:
    """The potential a region hosts of the carriers a feature weighs, per region."""
    return shares.groupby("region")["potential"].sum()


def one_per_region(
    n: pypsa.Network, population: pd.Series | None, shares: pd.DataFrame
) -> pd.Series:
    """One, which leaves a quantity spread over the regions as it stands, per region."""
    return pd.Series(1.0, index=pd.Index(shares["region"].unique(), name="region"))


def people_of_region(
    n: pypsa.Network, population: pd.Series | None, shares: pd.DataFrame
) -> pd.Series:
    """The people living in a region, over those of the average one, per region."""
    return on_average_region(population, shares["region"].unique(), "people")


def industry_of_region(
    n: pypsa.Network, population: pd.Series | None, shares: pd.DataFrame
) -> pd.Series:
    """What industry draws in a region, over that of the average one, per region."""
    return on_average_region(
        industrial_electricity(n), shares["region"].unique(), "industrial demand"
    )


EQUALITY_DENOMINATORS: dict[
    str, Callable[[pypsa.Network, pd.Series | None, pd.DataFrame], pd.Series]
] = {
    POTENTIAL: potential_hosted,
    "absolute": one_per_region,
    "capita": people_of_region,
    "industry": industry_of_region,
}
"""What a share is taken per, per name a feature carries it under.

A feature is defined once and named once per denominator: `equality_wind` carries the
weights and `equality_wind_potential`, `equality_wind_capita` and the rest spread them
over one of these, see `base_feature`. A feature naming none is measured against
`POTENTIAL`, the potential of the region itself, a share of which is a share already."""


EQUALITY_MEASURES: dict[str, Callable[[pd.Series], float]] = {
    "": equality_dispersion,
    "range": equality_range,
    "gini": equality_gini,
}
"""How an equality feature is measured, per name the measure is reported under.

Every one of them is read off the same shares, see `equality_shares`, so a run
searched along one is reported on all of them. The unnamed one is what
`build_dispersion_objective` optimizes for and keeps the bare name of the feature."""


def read_population(path: str, country: str | None = None) -> pd.Series:
    """
    Read how many people live in every region off the clustered population layout.

    The layout counts them in thousands, per node of the clustered network, which is
    the region an equality feature spreads a quantity over. Whatever hangs off a
    nationalised commodity pool rather than off a node, see `national_buses`, belongs
    to no region and is left out of such a feature: spreading it over the regions by
    their population would add the same amount per head to each of them and leave every
    deviation from the mean where it was.

    Parameters
    ----------
    path : str
        Path of the clustered population layout
    country : str | None
        Country to keep the regions of, or None for all of them

    Returns
    -------
    pd.Series
        People per region
    """
    layout = pd.read_csv(path, index_col=0)
    if country:
        layout = layout[layout["ct"] == country]

    return (layout["total"] * 1e3).rename("population")
