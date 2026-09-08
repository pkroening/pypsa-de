# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What enters the country, counted by the direction it crosses the border in.

An import is the energy a country uses or stores, not everything that touches its
border: what enters on one connector and leaves on another in the same hour is
wheeled through and was never the country's to spend. How much of that is netted
out is named by the feature itself, see `IMPORT_NETTINGS`:

- `gross` counts every inflow on its own, whatever leaves elsewhere,
- `net_carrier` nets the flows of one commodity against one another,
- `net_total` nets every commodity against every other.

Netting is taken within one snapshot and over the country as a whole, which is what
`build_weighted_objective` bounds and what `weighted_contributions` reads back.
Adding up the balance of every bus of one commodity inside the country turns the net
inflow of a snapshot into `use + storage charging - production - discharge`, so
`net_carrier` is the energy the country used or stored, where `gross` is what its
wires carried. Three things that leaves:

1. Transit through a conversion. Gas imported, burnt and exported as electricity
   nets in neither commodity: one leg is positive and the other is clipped, so it
   is counted. `net_total` cancels it where the weights carry every commodity into
   one unit, which is what the electricity equivalents of `imports_ELEQ` do -- their
   weights are the efficiency each fuel reaches an AC bus with, so a megawatt hour
   of gas going in and the share of a megawatt hour of electricity it makes coming
   out are the same number. Under the primary energy of `imports_PE`, weighting
   every commodity by one, `net_total` credits an exported megawatt hour of
   electricity with a whole megawatt hour of the fuel it was made from, and what is
   left standing as the import is the conversion loss.
2. Transit through a store. Energy taken in one snapshot and given back in another
   is counted when it arrives, the netting reaching no further than the hour. That
   is the definition rather than a gap in it: what is stored was taken by the
   country, whatever it is spent on later.
3. The grid inside the country. The netting is over the country as a whole, so a
   surplus exported in the north cancels a shortfall covered from abroad in the
   south, however little the grid between the two can carry. What a region depends
   on is not read off a national balance; the `inequality` features are the ones
   splitting a quantity over the regions.

Netting every commodity against every other also unmoors a part of a quantity from
the whole it is taken from: `imports_PE_net_total` lets the electricity leaving the
country pay for the gas entering it, where `imports_PE_fossil_net_total` has no
export of a fuel to pay with, so the part may come out larger than the whole. Under
`gross` and `net_carrier` a part stays bounded by it.

A netting only says something where the weights of one group agree: it cancels the
flows of the group against one another, so weighting two of them differently would
have an export cancel more or less than the import it stands against. The
electricity equivalents are the case to watch, every commodity being weighted by an
efficiency of its own.
"""

import re

import pandas as pd
import pypsa

from scripts.mga.labels import DYNAMIC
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

    A connector crossing the border joins two buses of one carrier and is measured at
    the first of them, and what is bought outside the model arrives at the bus its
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
    `get_cross_border_components`. A fuel bought outside the model crosses no border:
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
