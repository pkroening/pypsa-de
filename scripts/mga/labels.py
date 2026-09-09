# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The vocabulary the mga study indexes and selects its results by.
"""

import pandas as pd

NO_COUNTRY: str = "no_country"
TOTAL: str = "total"
INDEX: list[str] = ["component", "name"]

STATIC: str = "static"
DYNAMIC: str = "dynamic"


def named_rows(index: pd.Index) -> pd.Index:
    """
    Name the blank cells of an index read back from a csv, the row counterpart of
    `clean_columns`: a blank reads as a missing value and would drop out of every
    grouping.
    """
    if not isinstance(index, pd.MultiIndex):
        return index.fillna("")

    return pd.MultiIndex.from_frame(index.to_frame(index=False).fillna(""))
