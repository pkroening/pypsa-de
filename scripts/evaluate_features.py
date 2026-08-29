# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Measure the features of one near optimal pathway, per country and planning horizon.

A feature is a quantity a decision maker may care about, and the near optimal space is
described by the range each of them takes across the pathways. Costs, emissions and
prices are built in; everything else is defined by the carrier weights of the mga
config, the way the alternate objective functions are, see `_mga`. A feature naming
itself an equality is measured as the spread of those weights over the regions rather
than as their sum. A pathway optimized
for one of them therefore reports its own objective value under that feature.
"""

import logging
from collections.abc import Callable
from functools import partial

import pandas as pd
import pypsa

from scripts._carbon_flow import traded_emissions
from scripts._helpers import configure_logging, set_scenario_config
from scripts._mga import (
    EQUALITY_DENOMINATORS,
    EQUALITY_INVESTMENT,
    EQUALITY_MEASURES,
    NO_COUNTRY,
    POTENTIAL,
    STATIC,
    equality_marginal,
    equality_shares,
    get_feature_weights,
    measures_equality,
    measures_imports,
    near_optimal_country,
    near_optimal_mu,
    objective_scale,
    objective_weights,
    parse_denominator,
    parse_feature,
    parse_mga_wildcard,
    parse_optimization_sense,
    parse_range,
    read_population,
)
from scripts._regional import (
    country_grouper,
    get_cross_border_components,
    location_grouper,
)

logger = logging.getLogger(__name__)

TOTAL: str = "total"
INDEX: list[str] = ["component", "name"]
ELECTRICITY: list[str] = ["AC", "low voltage"]


def solved_values(
    n: pypsa.Network, component: str, attr: str, kind: str
) -> pd.DataFrame | pd.Series:
    """
    Read the optimized values of the variable a weight applies to.

    The counterpart of `n.model[f"{component}-{attr}"]`, which `objective_weights` is
    written against, see `pypsa.optimize.assign_solution`. A passive branch stores its
    flow as the one of its first port rather than under the name of its variable.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    component : str
        Name of the component class
    attr : str
        Name of the attribute
    kind : str
        Either "static" or "dynamic"

    Returns
    -------
    pd.DataFrame | pd.Series
        Snapshots by component for a dynamic attribute, value per component for a
        static one
    """
    c = n.components[component]

    if kind == STATIC:
        return c.static[f"{attr}_opt"]
    if component in n.passive_branch_components and attr == "s":
        return c.dynamic["p0"]

    return c.dynamic[attr]


def weighted_contributions(
    n: pypsa.Network,
    weights_config: dict,
    imports: bool,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
) -> pd.Series:
    """
    Measure what every component contributes to a quantity defined by carrier weights.

    Import features count only the positive part of every flow, so that exports on one
    connector cannot offset imports on another, and take it per component and snapshot,
    the way `build_weighted_objective` bounds the flows.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Weights per component, of a feature or of an objective function
    imports : bool
        Whether the weights count what crosses the border of the country
    country : str | None
        Country to measure, or None to measure the whole network
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    Returns
    -------
    pd.Series
        Contribution per component class and component
    """
    weights = objective_weights(
        n, weights_config, country, imports=imports, groupers=groupers
    )

    contributions = []
    flows, classes = [], []
    for (kind, component, attr), w in weights.items():
        values = solved_values(n, component, attr, kind)
        if kind == STATIC:
            contributions.append(
                pd.concat({component: values[w.index] * w}, names=INDEX)
            )
            continue

        flows.append(
            values[w.index]
            .mul(w, axis="columns")
            .mul(n.snapshot_weightings.objective, axis="index")
        )
        classes.append(component)

    if flows:
        flows = pd.concat(flows, axis="columns", keys=classes, names=INDEX, sort=False)
        if imports:
            # A component weighted twice contributes to the same flow, so the positive
            # part is taken once the weights it carries are added up
            if flows.columns.has_duplicates:
                flows = flows.T.groupby(level=INDEX).sum().T
            flows = flows.clip(lower=0)
        contributions.append(flows.sum())

    if not contributions:
        return pd.Series(dtype=float)

    return pd.concat(contributions).groupby(level=INDEX).sum()


def measured_shares(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
    per: str = POTENTIAL,
    population: pd.Series | None = None,
) -> pd.Series:
    """
    Measure the share every region takes up of what it is measured against.

    The counterpart of the expressions `build_equality_objective` spreads a quantity
    over the regions with, read off the optimized capacities.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Weights per component, of a feature or of an objective function
    country : str | None
        Country to measure, or None to measure the whole network
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    per : str
        Name of what a region is measured against, see `EQUALITY_DENOMINATORS`
    population : pd.Series | None
        People per region, what the denominator spreading a quantity per head counts

    Returns
    -------
    pd.Series
        Share taken up, per region
    """
    shares = equality_shares(n, weights_config, country, groupers, per, population)
    if shares.empty:
        return pd.Series(dtype=float)

    contributions = []
    for (component, attr), assets in shares.groupby(level=["component", "attr"]):
        names = assets.index.get_level_values("name")
        values = solved_values(n, component, attr, STATIC).loc[names]
        contributions.append(
            pd.Series(assets["weight"].values * values.values, index=assets["region"])
        )

    return pd.concat(contributions).groupby(level=0).sum()


def measured_investment_shares(n: pypsa.Network, population: pd.Series) -> pd.Series:
    """
    Measure what every region invested in the horizon, per head.

    The counterpart of the expressions `build_investment_shares` spreads the investment
    over the regions with, read off the optimized capacities. Whatever hangs off a
    nationalised commodity pool rather than off a node belongs to no region and is left
    out, see `read_population`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    population : pd.Series
        People per region, see `read_population`

    Returns
    -------
    pd.Series
        Annuity of the capacity the horizon decided on, per head, per region
    """
    expanded = n.statistics.expanded_capex(
        groupby=location_grouper, groupby_method="sum"
    )
    expanded = expanded.groupby(level="location").sum()

    return expanded.reindex(population.index).fillna(0.0) / population


def equality_contributions(
    n: pypsa.Network,
    weights_config: dict,
    feature: str,
    country: str | None,
    population: pd.Series | None = None,
) -> pd.Series:
    """
    Measure what every component contributes to an equality feature, at the margin.

    An equality objective is quadratic, so what a region is charged for a unit more is
    not a weight of the objective but its gradient, see `equality_marginal`: the further
    a region lies above the mean the dearer whatever puts it there, and a region below
    the mean is paid for the same unit. Times what the component contributes to the
    share of its region it is what the objective puts on the component.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    weights_config : dict
        Weights per component, of a feature or of an objective function
    feature : str
        Name of the equality feature
    country : str | None
        Country to measure, or None to measure the whole network
    population : pd.Series | None
        People per region, needed by the features spreading a quantity per head

    Returns
    -------
    pd.Series
        Contribution per component class and component
    """
    contributions = []

    if feature == EQUALITY_INVESTMENT:
        if country:
            home = n.buses["country"].reindex(population.index) == country
            population = population[home]
        shares = measured_investment_shares(n, population)
        rate = equality_marginal(shares) / population
        expanded = n.statistics.expanded_capex(groupby="name", groupby_method="sum")
        for component, values in expanded.groupby(level="component"):
            values = values.droplevel("component")
            regions = location_grouper(n, component).reindex(values.index)
            contributions.append(
                pd.concat({component: values * regions.map(rate)}, names=INDEX)
            )
    else:
        per = parse_denominator(feature)
        weights = equality_shares(
            n, weights_config, country, per=per, population=population
        )
        rate = equality_marginal(
            measured_shares(n, weights_config, country, per=per, population=population)
        )
        for (component, attr), assets in weights.groupby(level=["component", "attr"]):
            names = assets.index.get_level_values("name")
            values = solved_values(n, component, attr, STATIC).loc[names]
            weighted = pd.Series(assets["weight"].values * values.values, index=names)
            regions = pd.Series(assets["region"].values, index=names)
            contributions.append(
                pd.concat({component: weighted * regions.map(rate)}, names=INDEX)
            )

    if not contributions:
        return pd.Series(dtype=float)

    return pd.concat(contributions).groupby(level=INDEX).sum().dropna()


def evaluate_weighted_feature(
    n: pypsa.Network,
    features_config: dict,
    feature: str,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
    measure: str = "",
    population: pd.Series | None = None,
) -> float:
    """
    Measure a feature defined by carrier weights on the solved network.

    An equality feature reports how far the regions lie apart in the share of their
    potential they take up, everything else the sum of what the weighted components
    contribute.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    features_config : dict
        Features of the mga config
    feature : str
        Name of the feature
    country : str | None
        Country to measure, or None to measure the whole network
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place
    measure : str
        How an equality feature is read off its shares, see `EQUALITY_MEASURES`
    population : pd.Series | None
        People per region, what a feature spreading a quantity per head is measured
        against, see `EQUALITY_DENOMINATORS`

    Returns
    -------
    float
        Value of the feature
    """
    weights_config = get_feature_weights(features_config, feature)

    if measures_equality(feature):
        return EQUALITY_MEASURES[measure](
            measured_shares(
                n,
                weights_config,
                country,
                groupers,
                parse_denominator(feature),
                population,
            )
        )

    contributions = weighted_contributions(
        n,
        weights_config,
        measures_imports(feature),
        country,
        groupers,
    )

    return float(contributions.sum())


def cost_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    Measure what the network spends, per country.

    The counterpart of the cost rows `set_mga_constraints` keeps near the optimum.
    Unlike the `capex` objective these cover the non-extendable capacities as well,
    which are a constant of the horizon rather than something the optimization moves.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Expenditures per country, per feature
    """
    capex = n.statistics.capex(groupby=country_grouper, groupby_method="sum")
    opex = n.statistics.opex(groupby=country_grouper, groupby_method="sum")
    capex = capex.groupby(level="country").sum()
    opex = opex.groupby(level="country").sum()

    return {"capex": capex, "opex": opex, "cost": capex.add(opex, fill_value=0.0)}


def co2_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    Measure the CO2 a country puts into the atmosphere itself, its scope 1.

    The counterpart of the `co2_emissions` objective. Networks without an atmosphere
    bus, electricity only ones, yield nothing: their emissions are an attribute of the
    generator carriers rather than a flow.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Emissions per country, per feature
    """
    if "co2" not in n.buses.carrier.values:
        return {}

    emissions = n.statistics.energy_balance(
        components=["Link"], bus_carrier="co2", groupby=country_grouper
    )

    return {"co2_emissions": emissions.groupby(level="country").sum()}


def co2_electricity_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    Measure the CO2 of the power sector, before and after trade, per country.

    Splits the power sector off the emissions of a country and follows it across the
    border, see `_carbon_flow.traded_emissions`: what a country buys is scope 2 of its
    electricity, and netting it against what it sold on leaves the consumption based
    figure. Yields nothing on a network without an atmosphere bus, as `co2_features`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Emissions per country, per feature
    """
    if "co2" not in n.buses.carrier.values:
        return {}

    traded = traded_emissions(n)

    return {
        f"co2_electricity_{quantity}": traded[quantity] for quantity in traded.columns
    }


def transmission_bus(n: pypsa.Network) -> pd.Series:
    """
    The bus every electricity bus is supplied from one grid layer up.

    A load hangs off a low voltage bus wherever the distribution grid is modelled, and
    the price there carries the annuity of that grid on top of the one of the
    transmission bus feeding it. Mapping the one onto the other prices the same energy
    at both layers. A bus feeding itself is what a network without the grid leaves, and
    the two prices then coincide.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    pd.Series
        Bus the energy of an electricity bus is drawn from, per electricity bus
    """
    buses = n.buses.index[n.buses["carrier"].isin(ELECTRICITY)]
    upstream = pd.Series(buses, index=buses)

    grid = n.links[n.links["carrier"] == "electricity distribution grid"]
    feeds = pd.Series(grid["bus0"].to_numpy(), index=grid["bus1"].to_numpy())
    upstream.update(feeds[~feeds.index.duplicated()])

    return upstream


def net_electricity_imports(n: pypsa.Network, country: str) -> pd.Series:
    """
    What a country draws over its borders in electricity, per snapshot.

    Signed by `get_cross_border_components`, positive into the country, and restricted
    to the connectors electricity itself crosses on: every line, and the links running
    between two electricity buses. What a neighbour delivers in another carrier is
    priced on that carrier and does not set the price of a kilowatt hour.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    country : str
        Country to measure

    Returns
    -------
    pd.Series
        Net import in MW, per snapshot, negative while the country exports
    """
    net = pd.Series(0.0, index=n.snapshots)
    for component, sign in get_cross_border_components(country, n).items():
        if sign.empty:
            continue
        static = n.components[component].static.loc[sign.index]
        carriers = n.buses["carrier"]
        crossing = sign.index[
            carriers.reindex(static["bus0"]).isin(ELECTRICITY).to_numpy()
            & carriers.reindex(static["bus1"]).isin(ELECTRICITY).to_numpy()
        ]
        if crossing.empty:
            continue
        flow = n.components[component].dynamic["p0"].reindex(columns=crossing)
        net = net.add(flow.mul(sign[crossing], axis=1).sum(axis=1), fill_value=0.0)

    return net


def price_features(n: pypsa.Network) -> dict[str, pd.Series]:
    """
    Measure what a MWh of electricity costs the consumers of a country.

    The nodal prices of an mga run are multipliers of its own objective and are divided
    by the multiplier of the near optimal cost row to become prices again, see
    `near_optimal_mu`: what comes out is the price of the market whose cost optimum the
    alternative is. A run whose row does not bind is left without prices.

    Averaged over what the loads on the electricity buses of a country pay, so that an
    hour weighs as much as is consumed in it.

    Only the country the study is about is priced this way. A national objective leaves
    the costs of a neighbour in the run only through the row bounding them, see
    `set_mga_constraints`, so its prices come out scaled by the ratio of the two
    multipliers rather than in currency, and are far below what a market would pay
    wherever that row is slack. `evaluate_constraints` reports the ratio.

    A total is the price over all of them and is therefore one only where they share a
    scale, see `near_optimal_country`: over the whole network of a cost optimal run, and
    of a run held near the cost optimum by a row over that whole network. Averaging the
    countries of a national run would divide what they pay in currency by what its
    neighbours pay on a scale of their own, so that run reports no total.

    The price is reported at both grid layers. A load hangs off the distribution grid
    wherever it is modelled, so what it pays carries the annuity of that grid; the same
    energy priced at the bus feeding it, see `transmission_bus`, is what a wholesale
    market would charge for it. The difference between the two is that annuity.

    How much of the demand was consumed while the country was importing is reported
    along with them, see `net_electricity_imports`. It bounds what the scale of a
    neighbour can be doing to a price: in those hours the unit setting it sits abroad
    and is priced by the row of its own country rather than by the one this run is read
    against, so the two scales differ by whatever the two multipliers do.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[str, pd.Series]
        Price per country, per feature
    """
    consumers = {
        "components": ["Load"],
        "bus_carrier": ELECTRICITY,
        "groupby": country_grouper,
    }

    # A load is paid for rather than paid, which is what the sign of its revenue says
    paid = -n.statistics.revenue(**consumers).groupby(level="country").sum()
    demand = n.statistics.withdrawal(**consumers).groupby(level="country").sum()

    mu = near_optimal_mu(n)
    priced = near_optimal_country(n)
    price = paid.div(demand) / mu
    price[TOTAL] = float("nan") if priced else paid.sum() / demand.sum() / mu

    # The same energy, at the bus the grid it hangs off is fed from
    upstream = transmission_bus(n)
    loads = n.loads[n.loads["bus"].isin(upstream.index)]
    energy = n.loads_t.p[loads.index].mul(n.snapshot_weightings.objective, axis=0)
    prices = n.buses_t.marginal_price
    grid = (
        prices.reindex(columns=loads["bus"]).to_numpy()
        - prices.reindex(columns=upstream[loads["bus"]]).to_numpy()
    )
    by_country = country_grouper(n, "Load").reindex(loads.index)
    adder = (
        pd.Series((energy.to_numpy() * grid).sum(axis=0), index=loads.index)
        .groupby(by_country)
        .sum()
    )
    transmission = price - adder.div(demand) / mu
    transmission[TOTAL] = (
        float("nan") if priced else price[TOTAL] - adder.sum() / demand.sum() / mu
    )

    consumed = energy.T.groupby(by_country).sum().T
    importing = pd.Series(
        {
            country: float(
                consumed.loc[net_electricity_imports(n, country) > 0, country].sum()
                / consumed[country].sum()
            )
            for country in consumed.columns
        }
    )
    # Every import of a country is the export of another, so the network has none
    importing[TOTAL] = float("nan")

    return {
        "electricity_price": price,
        "electricity_price_transmission": transmission,
        "electricity_import_share": importing,
    }


def investment_features(
    n: pypsa.Network, population: pd.Series
) -> dict[str, pd.Series]:
    """
    Measure how unevenly the investment of a horizon falls on the people of a country.

    The counterpart of the `equality_investment` objective, how far the regions of a
    country lie apart in what they invest per head, read every way an equality feature
    is measured, see `EQUALITY_MEASURES`. The total is taken
    over the regions of the whole network, where the capacities of the countries whose
    dispatch alone is a decision sit at their cost optimum rather than anywhere the
    objective put them.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    population : pd.Series
        People per region, see `read_population`

    Returns
    -------
    dict[str, pd.Series]
        Spread per country, per feature and measure
    """
    shares = measured_investment_shares(n, population)
    countries = n.buses["country"].reindex(shares.index)

    measured = {}
    for measure, read in EQUALITY_MEASURES.items():
        spread = shares.groupby(countries).apply(read)
        spread[TOTAL] = read(shares)
        measured[
            f"{EQUALITY_INVESTMENT}_{measure}" if measure else EQUALITY_INVESTMENT
        ] = spread

    return measured


def built_in_features(
    population: pd.Series,
) -> dict[str, Callable[[pypsa.Network], dict[str, pd.Series]]]:
    """
    The features measured by a function of their own rather than by carrier weights.

    Their names are reserved: a feature of the mga config is measured this way unless it
    carries weights. Features sharing a function are measured in one go, so that leaving
    one of them in the config is enough to pay for the whole group.

    Parameters
    ----------
    population : pd.Series
        People per region, see `read_population`

    Returns
    -------
    dict[str, Callable[[pypsa.Network], dict[str, pd.Series]]]
        Function measuring the feature, per feature
    """
    return {
        **{
            f"{EQUALITY_INVESTMENT}_{measure}" if measure else EQUALITY_INVESTMENT: (
                partial(investment_features, population=population)
            )
            for measure in EQUALITY_MEASURES
        },
        "capex": cost_features,
        "opex": cost_features,
        "cost": cost_features,
        "co2_emissions": co2_features,
        "co2_electricity_generated": co2_electricity_features,
        "co2_electricity_imported": co2_electricity_features,
        "co2_electricity_exported": co2_electricity_features,
        "co2_electricity_consumed": co2_electricity_features,
        "electricity_price": price_features,
        "electricity_price_transmission": price_features,
        "electricity_import_share": price_features,
    }


def evaluate_features(
    n: pypsa.Network, features_config: dict, population: pd.Series
) -> pd.Series:
    """
    Measures what the mga config asks for, in the order it asks for it. A feature
    carrying weights is measured from them, everything else by the function reserving
    its name, see `built_in_features`.

    Imports are the one quantity that has no total: what a country buys from a
    neighbour is not something the network as a whole imports, and adding the countries
    up would count every flow inside the model twice. A built-in feature that cannot be
    added up either, a price among them, carries the total it is measured with.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    features_config : dict
        Features of the mga config
    population : pd.Series
        People per region, see `read_population`

    Returns
    -------
    pd.Series
        Value per feature and region, the regions being the countries of the network,
        the assets belonging to none, and the whole network
    """
    countries = sorted(filter(None, n.buses["country"].dropna().unique()))
    regions = [*countries, NO_COUNTRY, TOTAL]

    requested = features_config or {}
    built_in = built_in_features(population)
    weighted = {
        feature: "weights" in (spec or {}) for feature, spec in requested.items()
    }

    unknown = [f for f in requested if not weighted[f] and f not in built_in]
    if unknown:
        raise ValueError(
            f"The features {unknown} carry no weights and none of them is measured by "
            f"a function of its own. Available are {sorted(built_in)}."
        )

    # Every group once, in the order the config asks for it
    measured = {}
    for group in dict.fromkeys(built_in[f] for f in requested if not weighted[f]):
        measured |= group(n)

    groupers = {}
    features = {}
    for feature in requested:
        if not weighted[feature]:
            # The group of a feature yields nothing where the network cannot carry it
            names = (
                [f"{feature}_{m}" if m else feature for m in EQUALITY_MEASURES]
                if measures_equality(feature)
                else [feature]
            )
            for name in names:
                values = measured.get(name, pd.Series(dtype=float))
                values = values.rename(index={"": NO_COUNTRY})
                features[name] = values.reindex(regions)
                if TOTAL not in values.index:
                    # A quantity that is not added up over the countries, a price among
                    # them, brings the total of its own
                    features[name][TOTAL] = values.sum(min_count=1)
            continue

        # An equality feature is read off its shares every way they are taken and
        # every way they are measured, so that a run searched along one of them is
        # reported on all of them, each under the name it would be searched under
        variants = (
            [
                (f"{feature}_{per}", measure)
                for per in EQUALITY_DENOMINATORS
                for measure in EQUALITY_MEASURES
            ]
            if measures_equality(feature)
            else [(feature, "")]
        )
        for named, measure in variants:
            values = pd.Series(
                {
                    country: evaluate_weighted_feature(
                        n,
                        features_config,
                        named,
                        country,
                        groupers,
                        measure,
                        population,
                    )
                    for country in countries
                }
            ).reindex(regions)
            if not measures_imports(feature):
                # Measured without a country, which leaves every component weighted,
                # rather than added up over the countries, which would drop what
                # belongs to none
                values[TOTAL] = evaluate_weighted_feature(
                    n,
                    features_config,
                    named,
                    None,
                    measure=measure,
                    population=population,
                )
            features[f"{named}_{measure}" if measure else named] = values

    return pd.concat(features, names=["feature", "region"])


def check_objective(
    n: pypsa.Network,
    features_config: dict,
    country: str | None,
    alternative_objective: str,
    features: pd.Series,
    population: pd.Series | None = None,
) -> None:
    """
    Log how far the measured feature is from the objective value it was optimized for.

    The two are the same quantity read off either side of the optimization, so they
    agree up to what the solver leaves between the flows and the variable bounding them.
    An objective carrying a whisper of cost, see `regularise_with_cost`, holds one more
    term than the feature does, and the two part by what that term is worth at the
    solution: what is reported is then the share of the objective the cost carries,
    which is how far the run was pulled off the extreme it is named after. An equality
    objective carries one too, sized by `dispersion_scale` rather than by the
    coefficients of the quadratic, and parts from the measured dispersion the same way;
    it is also normalised by the rate it changes at, see `objective_scale`, which the
    measured dispersion is put on before the two are compared.
    Only the features the objective is built from are checked this way, the ones
    measured from their weights and the equality ones: another built-in feature is read
    off `n.statistics`, which the objective is built to match rather than to reproduce,
    and the `capex` objective leaves out the non-extendable capacities.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    features_config : dict
        Features of the mga config
    country : str | None
        Country the study is about, or None for a study without one
    alternative_objective : str
        Name of the alternate objective function the network was optimized for
    features : pd.Series
        Measured features, see `evaluate_features`
    population : pd.Series | None
        People per region, what a feature spreading a quantity per head is measured
        against, see `EQUALITY_DENOMINATORS`
    """
    feature = parse_feature(alternative_objective)
    spec = (features_config or {}).get(feature, None) or {}
    if not country or ("weights" not in spec and not measures_equality(feature)):
        return

    span = parse_range(alternative_objective)
    if span is not None:
        # The run minimizes the cost of holding the regions together, so the objective
        # is that cost and what is left to check is the range it bought
        shares = measured_shares(
            n,
            get_feature_weights(features_config, feature),
            country,
            per=parse_denominator(feature),
            population=population,
        )
        measured = float(shares.max() - shares.min())
        message = (
            f"The regions of {feature} lie {measured:.3e} apart, held within "
            f"{span:.3e} at a cost of {n.objective:.6e}"
        )
        if measured > span * (1 + 1e-2):
            logger.warning(f"{message}: the range does not hold.")
        else:
            logger.info(message)
        return

    # An objective whose coefficients say nothing about its units is normalised before
    # it is solved, see `objective_scale`, and the measured feature is not
    value = (
        parse_optimization_sense(alternative_objective)
        * features[feature, country]
        / objective_scale(n)
    )
    deviation = abs(value - n.objective) / max(abs(n.objective), 1.0)

    regularisation = (n.meta.get("mga") or {}).get("objective_regularisation")
    if regularisation:
        message = (
            f"The cost term carries {deviation:.2%} of the objective of "
            f"{alternative_objective}: {value:.6e} of {feature} against "
            f"{n.objective:.6e} optimized for"
        )
    else:
        message = (
            f"Measured {feature} of {country} deviates by {deviation:.2%} from the "
            f"objective value of {alternative_objective}: {value:.6e} against {n.objective:.6e}"
        )
    if deviation > 1e-2:
        logger.warning(message)
    else:
        logger.info(message)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "evaluate_features",
            clusters="6",
            opts="",
            sector_opts="",
            mga="_min-imports_PE_0.05",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    pypsa.set_option("params.statistics.nice_names", False)
    pypsa.set_option("params.statistics.drop_zero", False)

    features_config = snakemake.params.features
    country = snakemake.params.country
    population = read_population(snakemake.input.clustered_pop_layout)
    alternative_objective, _ = parse_mga_wildcard(snakemake.wildcards.mga)

    features = {}
    for horizon, path in zip(
        snakemake.params.planning_horizons, snakemake.input.networks, strict=True
    ):
        logger.info(f"Measuring features of {path}")

        n = pypsa.Network(path)
        features[horizon] = evaluate_features(n, features_config, population)

        if alternative_objective:
            check_objective(
                n,
                features_config,
                country,
                alternative_objective,
                features[horizon],
                population,
            )

        del n

    pd.DataFrame(features).rename_axis(columns="planning_horizon").to_csv(
        snakemake.output.features
    )
