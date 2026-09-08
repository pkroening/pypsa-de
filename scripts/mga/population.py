# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The people a region holds, what the features spreading a quantity per head count.
"""

import pandas as pd


def read_population(path: str, country: str | None = None) -> pd.Series:
    """
    Read how many people live in every region off the clustered population layout.

    The layout counts them in thousands, per node of the clustered network, which is
    the region an inequality feature spreads a quantity over. Whatever hangs off a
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
