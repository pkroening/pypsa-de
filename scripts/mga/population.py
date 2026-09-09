# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The people a region holds, what the features spreading a quantity per head count.
"""

import pandas as pd


def read_population(path: str, country: str | None = None) -> pd.Series:
    """
    People per node of the clustered network, off the clustered population layout,
    which counts them in thousands. Whatever hangs off a nationalised commodity pool,
    see `national_buses`, belongs to no node and is left out of a feature spread per
    head.

    Parameters
    ----------
    path : str
        Path of the clustered population layout
    country : str | None
        Country to keep the regions of, or None for all of them
    """
    layout = pd.read_csv(path, index_col=0)
    if country:
        layout = layout[layout["ct"] == country]

    return (layout["total"] * 1e3).rename("population")
