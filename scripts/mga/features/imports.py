# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
What enters the country, counted by the direction it crosses the border in.
"""

import pandas as pd
import pypsa

from scripts.regional.components import in_country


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
