# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What enters the country, counted by the direction it crosses the border in.

An import is the energy a country uses or stores, not everything that touches its
border: what is wheeled through in the same hour was never the country's to spend.
How much of that is netted out is named by the feature, see `IMPORT_NETTINGS`:

- `gross` counts every inflow on its own, whatever leaves elsewhere,
- `net_carrier` nets the flows of one commodity against one another,
- `net_total` nets every commodity against every other.

Netting is taken per snapshot and over the country as a whole, so `net_carrier` is
`use + storage charging - production - discharge` of the hour. It nets neither a
transit through a conversion (gas in, electricity out) nor one through a store
(energy taken in one hour and given back in another), and it cancels a surplus in
the north against a shortfall in the south whatever the grid between them carries;
the `inequality` features are the ones splitting a quantity over the regions.

`net_total` lets an export of one commodity pay for an import of another, so a part
of a quantity (`imports_PE_fossil_net_total`) may come out larger than the whole
(`imports_PE_net_total`); under `gross` and `net_carrier` a part stays bounded by it.
A netting also cancels the flows of a group only where their weights agree, which the
electricity equivalents, weighting every commodity by an efficiency, do not.

The net inflow is the self-sufficiency of van Greevenbroek et al. (2025),
https://doi.org/10.1038/s41893-025-01556-2, read at the receiving bus as there: what
a connector loses on the way stays with the exporter, see `arrival_efficiency`, the
way `trade_matrix` follows the electricity trade. Both sides of the family are built
here, the objective by `build_import_objective` and the measurement by
`import_contributions`, off the one set of weights of `import_weights`.
"""

import re

import pandas as pd
import pypsa
from linopy import merge
from linopy.expressions import LinearExpression

from scripts.mga.labels import DYNAMIC, INDEX
from scripts.mga.weights import (
    constant_port_efficiency,
    solved_values,
    weighted_expressions,
)
from scripts.regional.buses import get_buses_of_country
from scripts.regional.components import get_cross_border_components, in_country

IMPORTS: str = "imports"
COMMODITY: str = "commodity"

# What an import feature is defined by: what crosses the border, per commodity it
# arrives as, and what the model buys outside, per carrier standing for the world
# market, see `import_weights`
CROSSING: str = "imports"
BOUGHT_OUTSIDE: str = "bought_outside"

# What a netting takes the flows of one snapshot together over, everything under
# `net_total` sharing the one group
GROSS: str = "gross"
NET_CARRIER: str = "net_carrier"
NET_TOTAL: str = "net_total"
IMPORT_NETTINGS: tuple[str, ...] = (GROSS, NET_CARRIER, NET_TOTAL)

ALL_COMMODITIES: str = "all"

# The netting a feature is measured under, named at the end of it
NETTING = re.compile(rf"_(?P<netting>{'|'.join(IMPORT_NETTINGS)})$")

# The variable the flow of a connector or of a purchase is a weight on, per class
FLOW: dict[str, str] = {"Line": "s", "Link": "p", "Generator": "p"}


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


def carries_imports(spec: dict | None) -> bool:
    """Whether a feature of the mga config is defined by what enters the country."""
    return bool(spec) and (CROSSING in spec or BOUGHT_OUTSIDE in spec)


def import_weights_config(spec: dict) -> dict:
    """The two mappings an import feature is defined by, either empty where unnamed."""
    return {
        CROSSING: spec.get(CROSSING) or {},
        BOUGHT_OUTSIDE: spec.get(BOUGHT_OUTSIDE) or {},
    }


def _netting(feature: str) -> str | None:
    """The netting a name carries, none where it carries none."""
    found = NETTING.search(feature)

    return None if found is None else found["netting"]


def parse_netting(feature: str) -> str:
    """
    Read how much of what crosses the border is netted off a feature name.

    An import feature is named after its netting, `imports_PE_net_carrier` being the
    weights of `imports_PE` netted per commodity. There is no default: how a flow is
    counted is half of what the feature says, so a name leaving it out is refused
    rather than read as one of the three.

    Parameters
    ----------
    feature : str
        Name of the feature or of the objective function measuring it, e.g.
        "min-imports_PE_net_carrier"

    Returns
    -------
    str
        Name of the netting, see `IMPORT_NETTINGS`
    """
    netting = _netting(feature)
    if netting is None:
        raise ValueError(
            f"The import feature {feature} does not say how what crosses the border "
            f"is netted. End it in one of {list(IMPORT_NETTINGS)}, as in "
            f"{netted_feature(f'{IMPORTS}_PE', NET_CARRIER)}."
        )

    return netting


def base_import_feature(feature: str) -> str:
    """
    The feature a netting takes its weights from.

    A netting counts the same quantity another way, so it is defined once and named
    three times: `imports_PE_gross` and `imports_PE_net_carrier` both carry the
    weights of `imports_PE`.

    Parameters
    ----------
    feature : str
        Name of the feature, e.g. "imports_PE_net_carrier"

    Returns
    -------
    str
        Name the weights are defined under
    """
    return NETTING.sub("", feature)


def netted_feature(feature: str, netting: str) -> str:
    """
    Name a feature is measured under once it is netted a given way.

    Parameters
    ----------
    feature : str
        Name the weights are defined under, e.g. "imports_PE_fossil"
    netting : str
        Name of the netting, see `IMPORT_NETTINGS`

    Returns
    -------
    str
        Name of the netted feature, e.g. "imports_PE_fossil_net_carrier"
    """
    return f"{feature}_{netting}"


def bought_outside(n: pypsa.Network, component: str, weights_config: dict) -> pd.Series:
    """
    Whether a component buys outside the model rather than crossing a border.

    The feature names the carriers standing for the world market the model does not
    reach into, see `BOUGHT_OUTSIDE`; they are the ones a direction cannot be read
    off, see `import_weights`.

    Parameters
    ----------
    n : pypsa.Network
        Network to be measured
    component : str
        Name of the component class
    weights_config : dict
        What the feature is defined by, see `import_weights_config`

    Returns
    -------
    pd.Series
        Whether the component buys outside the model, per component
    """
    static = n.components[component].static

    return static["carrier"].isin(weights_config.get(BOUGHT_OUTSIDE) or {})


def import_commodity(
    n: pypsa.Network, component: str, weights_config: dict
) -> pd.Series:
    """
    The commodity the weighted flow of every component is measured in.

    A connector crossing the border joins two buses of one carrier, read off the
    first of them, and what is bought outside the model arrives at the bus its
    efficiency delivers to, see `import_weights`. The carrier of that bus is what the
    flow is weighted and netted by: electricity reaches a country over both a line and
    a dc link, hydrogen over a pipeline and its retrofit, and a fuel bought abroad over
    the same bus a neighbour ships it to.

    Parameters
    ----------
    n : pypsa.Network
        Network to be measured
    component : str
        Name of the component class
    weights_config : dict
        What the feature is defined by, see `import_weights_config`

    Returns
    -------
    pd.Series
        Carrier of the bus the flow is measured at, per component
    """
    static = n.components[component].static
    buses = static["bus0"] if "bus0" in static else static["bus"]
    outside = bought_outside(n, component, weights_config)
    if outside.any() and "bus1" in static:
        buses = buses.where(~outside, static["bus1"])

    return buses.map(n.buses["carrier"])


def netting_groups(
    n: pypsa.Network, component: str, netting: str, weights_config: dict
) -> pd.Series | None:
    """
    What the flows of one snapshot are added up over before the positive part.

    The three nettings differ in this alone: `gross` adds up nothing and bounds every
    component on its own, `net_carrier` adds up the flows of one commodity and
    `net_total` those of all of them, see the module docstring.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    component : str
        Name of the component class
    netting : str
        Name of the netting, see `IMPORT_NETTINGS`
    weights_config : dict
        What the feature is defined by, see `import_weights_config`

    Returns
    -------
    pd.Series | None
        Group per component, none where every component stands for itself
    """
    if netting == GROSS:
        return None
    if netting == NET_TOTAL:
        return pd.Series(ALL_COMMODITIES, index=n.components[component].static.index)

    return import_commodity(n, component, weights_config)


def arrival_efficiency(n: pypsa.Network, sign: pd.Series, country: str) -> pd.Series:
    """
    What a link entering the country delivers of what it carries, per link.

    A connector is weighted on its flow at its first bus, which for a link entering
    the country is what the neighbour sends. An import is what arrives: the weight is
    scaled by the efficiency of the port the link delivers to inside the country, the
    one carrying the commodity read off the first bus, so that the losses on the way
    stay with the exporter. A link leaving the country, or one crossing no border, is
    read at its first bus as it is, which is the country's own port or none.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    sign : pd.Series
        Direction per link, see `get_cross_border_components`
    country : str
        Country the border belongs to

    Returns
    -------
    pd.Series
        Factor per link, one wherever the flow is read where it is
    """
    static = n.links
    factor = pd.Series(1.0, index=static.index)
    entering = static.index[sign.reindex(static.index).fillna(0) > 0]
    if entering.empty:
        return factor

    home, _ = get_buses_of_country(n, country)
    carriers = n.buses["carrier"]
    commodity = static.loc[entering, "bus0"].map(carriers)
    for port in n.components["Link"].ports:
        column = f"bus{port}"
        if port == "0" or column not in static:
            continue
        buses = static.loc[entering, column]
        arriving = entering[
            buses.isin(home).to_numpy() & (buses.map(carriers) == commodity).to_numpy()
        ]
        if not arriving.empty:
            factor[arriving] = constant_port_efficiency(
                n, "Link", port, arriving
            ).to_numpy()

    return factor


def import_weights(
    n: pypsa.Network,
    weights_config: dict,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
) -> dict[tuple[str, str, str], pd.Series]:
    """
    Spread what an import feature names over the flow variables.

    A connector crossing the border is weighted by the commodity it carries, see
    `import_commodity`, and signed by the direction it crosses in, see
    `get_cross_border_components`; one entering the country counts what arrives, see
    `arrival_efficiency`. A fuel bought outside the model crosses no border:
    its connector hangs off the atmosphere it takes the embedded carbon from, which
    belongs to no country, and reading a direction off that would make every foreign
    import an export of the country. Such a connector counts wherever it arrives in the
    country instead, weighted by its own carrier. Its flow is measured at the same
    atmospheric port, so the efficiency turns it into the energy delivered, the way
    the import limit reads these links. A component the feature leaves without a
    weight, or one switched off, is dropped rather than carried along at zero, see
    `objective_weights`.

    Parameters
    ----------
    n : pypsa.Network
        Network to be optimized or measured
    weights_config : dict
        What the feature is defined by, see `import_weights_config`
    country : str | None
        Country the study is about, which an import is read against the border of
    groupers : dict[str, pd.Series] | None
        Country per component of the classes grouped so far, extended in place

    Returns
    -------
    dict[tuple[str, str, str], pd.Series]
        Weight per component, keyed by attribute kind, component class and the variable
        the weight applies to
    """
    unknown = set(weights_config) - {CROSSING, BOUGHT_OUTSIDE}
    if unknown:
        raise ValueError(
            f"An import feature is defined by {CROSSING}, per commodity crossing the "
            f"border, and {BOUGHT_OUTSIDE}, per carrier bought outside the model, not "
            f"by {sorted(unknown)}."
        )
    if not country:
        raise ValueError(
            "An import is read against the border of a country, so the mga config has "
            "to name one."
        )

    crossing = weights_config.get(CROSSING) or {}
    purchases = weights_config.get(BOUGHT_OUTSIDE) or {}
    cross_border = get_cross_border_components(country, n)

    weights = {}
    for component, attr in FLOW.items():
        comp = n.components[component]
        static = comp.static
        outside = bought_outside(n, component, weights_config)
        w = pd.Series(0.0, index=static.index)
        if component in cross_border:
            commodity = import_commodity(n, component, weights_config)
            w = commodity.map(crossing).fillna(0.0) * cross_border[component]
            if component == "Link":
                w = w * arrival_efficiency(n, cross_border[component], country)
        if outside.any():
            bought = static["carrier"].map(purchases).fillna(0.0) * in_country(
                n, component, country, groupers
            )
            if component == "Link":
                bought = bought * static["efficiency"]
            w = w.where(~outside, bought)
        w = w.where(static.index.isin(comp.active_assets), 0.0)
        w = w[w != 0]
        if not w.empty:
            weights[(DYNAMIC, component, attr)] = w

    return weights


def build_import_objective(
    n: pypsa.Network,
    weights_config: dict,
    alternative_objective: str,
    country: str | None,
    sense: int,
) -> LinearExpression:
    """
    Build an objective counting what enters the country: the positive part of the
    weighted flows, see `import_weights`, bounded from below by a variable per
    snapshot, per component under `gross`, per commodity under `net_carrier` and over
    all of them under `net_total`, see `netting_groups`, so that what leaves the
    country cannot pay for what enters it beyond the group the netting cancels within.
    Minimized only, the positive part bounding the flows from above the other way
    round; `import_contributions` reads it the same way off the solved network.
    """
    netting = parse_netting(alternative_objective)
    if sense < 0:
        raise NotImplementedError(
            "Maximizing imports is not supported: the positive part taken below "
            "only bounds the flows from above when the objective is minimized."
        )
    if not country:
        raise ValueError(
            "For optimization of cross border components a country has to be defined in the mga config."
        )

    weights = import_weights(n, weights_config, country)

    terms, grouped = [], {}
    for (_, component, _), expr in weighted_expressions(n, weights, sense).items():
        groups = netting_groups(n, component, netting, weights_config)
        if groups is None:
            terms.append(expr)
            continue

        # A netting bounds the flows of a group where they meet rather than one by
        # one, so they are added up over the country before the positive part below
        members = groups[expr.indexes["name"]]
        for group, names in members.groupby(members):
            grouped.setdefault(group, []).append(expr.sel(name=names.index).sum("name"))

    if not terms and not grouped:
        raise ValueError(
            f"None of the weights of {alternative_objective} apply to a component "
            "of the network, inside the country."
        )

    if grouped:
        # One expression per group, on a dimension of its own
        commodities = pd.Index(sorted(grouped), name=COMMODITY)
        flows = merge(
            [merge(grouped[c], join="outer") for c in commodities], dim=COMMODITY
        ).assign_coords({COMMODITY: commodities})
    else:
        flows = merge(terms, join="outer")

    m = n.model
    imports = m.add_variables(name="imports", coords=flows.coords, lower=0)
    m.add_constraints(flows - imports <= 0, name="imports_sign")

    return imports.sum()


def import_contributions(
    n: pypsa.Network,
    weights_config: dict,
    feature: str,
    country: str | None,
    groupers: dict[str, pd.Series] | None = None,
) -> pd.Series:
    """
    Measure what every component contributes to an import feature, per component class
    and component: the positive part of every flow per snapshot over whatever the
    netting of the feature cancels within, the way `build_import_objective` bounds the
    flows. A group takes nothing in the snapshots its flows cancel in, and what its
    components carry in the others is what they contribute, an export counting against
    its group; the components keep an account of their own, which
    `evaluate_cost_recovery` reads the premium off.
    """
    netting = parse_netting(feature)
    weights = import_weights(n, weights_config, country, groupers)

    flows, classes = [], []
    for (kind, component, attr), w in weights.items():
        values = solved_values(n, component, attr, kind)
        flows.append(
            values[w.index]
            .mul(w, axis="columns")
            .mul(n.snapshot_weightings.objective, axis="index")
        )
        classes.append(component)

    if not flows:
        return pd.Series(dtype=float)

    flows = pd.concat(flows, axis="columns", keys=classes, names=INDEX, sort=False)
    # A component weighted twice contributes to the same flow, so the positive part is
    # taken once the weights it carries are added up
    if flows.columns.has_duplicates:
        flows = flows.T.groupby(level=INDEX).sum().T
    if netting == GROSS:
        flows = flows.clip(lower=0)
    else:
        # A netted group takes nothing in the snapshots its flows cancel in, and what
        # its components carry in the others is what they contribute, an export
        # counting against the group the way the objective nets it
        groups = pd.concat(
            {
                component: netting_groups(n, component, netting, weights_config)
                for component in flows.columns.unique(level=INDEX[0])
            },
            names=INDEX,
        ).reindex(flows.columns)
        netted = flows.T.groupby(groups).transform("sum").T
        flows = flows.where(netted > 0, 0.0)

    return flows.sum().groupby(level=INDEX).sum()
