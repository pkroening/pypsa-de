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
the whole it is taken from: `imports_net_total_PE` lets the electricity leaving the
country pay for the gas entering it, where `imports_net_total_PE_fossil` has no
export of a fuel to pay with, so the part may come out larger than the whole. Under
`gross` and `net_carrier` a part stays bounded by it.

A netting only says something where the weights of one group agree: it cancels the
flows of the group against one another, so weighting two of them differently would
have an export cancel more or less than the import it stands against. The
electricity equivalents are the case to watch, every commodity being weighted by an
efficiency of its own.
"""

import pandas as pd
import pypsa

from scripts.regional.components import in_country

IMPORTS: str = "imports"
COMMODITY: str = "commodity"

# What a netting takes the flows of one snapshot together over, everything under
# `net_total` sharing the one group
GROSS: str = "gross"
NET_CARRIER: str = "net_carrier"
NET_TOTAL: str = "net_total"
IMPORT_NETTINGS: tuple[str, ...] = (GROSS, NET_CARRIER, NET_TOTAL)

ALL_COMMODITIES: str = "all"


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


def _netting(feature: str) -> str | None:
    """
    The netting a name carries, if it carries one.

    Parameters
    ----------
    feature : str
        Name of the feature or of the objective function measuring it

    Returns
    -------
    str | None
        Name of the netting, none where the name does not spell one out
    """
    return next((n for n in IMPORT_NETTINGS if f"_{n}" in feature), None)


def parse_netting(feature: str) -> str:
    """
    Read how much of what crosses the border is netted off a feature name.

    An import feature is named after its netting, `imports_net_carrier_PE` being the
    weights of `imports_PE` netted per commodity. There is no default: how a flow is
    counted is half of what the feature says, so a name leaving it out is refused
    rather than read as one of the three.

    Parameters
    ----------
    feature : str
        Name of the feature or of the objective function measuring it, e.g.
        "min-imports_net_carrier_PE"

    Returns
    -------
    str
        Name of the netting, see `IMPORT_NETTINGS`
    """
    netting = _netting(feature)
    if netting is None:
        raise ValueError(
            f"The import feature {feature} does not say how what crosses the border "
            f"is netted. Name one of {list(IMPORT_NETTINGS)} in it, as in "
            f"{netted_feature(IMPORTS, NET_CARRIER)}."
        )

    return netting


def base_import_feature(feature: str) -> str:
    """
    The feature a netting takes its carrier weights from.

    A netting counts the same quantity another way, so it is defined once and named
    three times: `imports_gross_PE` and `imports_net_carrier_PE` both carry the
    weights of `imports_PE`.

    Parameters
    ----------
    feature : str
        Name of the feature, e.g. "imports_net_carrier_PE"

    Returns
    -------
    str
        Name the weights are defined under
    """
    netting = _netting(feature)

    return feature if netting is None else feature.replace(f"_{netting}", "", 1)


def netted_feature(feature: str, netting: str) -> str:
    """
    Name a feature is measured under once it is netted a given way.

    The netting follows the quantity it applies to rather than the carriers it is
    taken over, `imports_net_carrier_PE_fossil` being the fossil part of the primary
    energy netted per commodity.

    Parameters
    ----------
    feature : str
        Name the weights are defined under, e.g. "imports_PE_fossil"
    netting : str
        Name of the netting, see `IMPORT_NETTINGS`

    Returns
    -------
    str
        Name of the netted feature
    """
    head, _, tail = feature.partition(IMPORTS)

    return f"{head}{IMPORTS}_{netting}{tail}"


def bought_outside(static: pd.DataFrame) -> pd.Series:
    """
    Whether a component buys a fuel outside the model rather than crossing a border.

    The carriers of what the model does not reach in are named after the import they
    stand for, and they are the ones a direction cannot be read off, see
    `import_direction`.

    Parameters
    ----------
    static : pd.DataFrame
        Static data of the component class

    Returns
    -------
    pd.Series
        Whether the component buys outside the model, per component
    """
    return static["carrier"].str.contains("import", na=False)


def import_commodity(n: pypsa.Network, component: str) -> pd.Series:
    """
    The commodity the weighted flow of every component is measured in.

    A connector crossing the border joins two buses of one carrier and is measured at
    the first of them, and what is bought outside the model arrives at the bus its
    efficiency delivers to, see `import_direction`. The carrier of that bus is what
    the flow is netted against: electricity reaches a country over both a line and a
    dc link, hydrogen over a pipeline and its retrofit, and a fuel bought abroad over
    the same bus a neighbour ships it to.

    Parameters
    ----------
    n : pypsa.Network
        Network to be measured
    component : str
        Name of the component class

    Returns
    -------
    pd.Series
        Carrier of the bus the flow is measured at, per component
    """
    static = n.components[component].static
    buses = static["bus0"] if "bus0" in static else static["bus"]

    outside = bought_outside(static)
    if outside.any() and "bus1" in static:
        buses = buses.where(~outside, static["bus1"])

    return buses.map(n.buses["carrier"])


def netting_groups(n: pypsa.Network, component: str, netting: str) -> pd.Series | None:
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

    Returns
    -------
    pd.Series | None
        Group per component, none where every component stands for itself
    """
    if netting == GROSS:
        return None

    if netting == NET_TOTAL:
        return pd.Series(ALL_COMMODITIES, index=n.components[component].static.index)

    return import_commodity(n, component)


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

    outside = bought_outside(static)
    if not outside.any():
        return direction

    arriving = in_country(n, component, country, groupers) * static["efficiency"]

    return direction.where(~outside, arriving)
