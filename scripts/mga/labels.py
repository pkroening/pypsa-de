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
    Name the rows left blank by whatever wrote them, a component belonging to no
    carrier among them.

    A blank is written as an empty cell and reads back as a missing value, which would
    drop the row out of every grouping it is put through. The row counterpart of
    `clean_columns`, and applied the same way: by whoever reads a csv of the study back.

    Parameters
    ----------
    index : pd.Index
        Index of a summary or of the measurements of one pathway

    Returns
    -------
    pd.Index
        The same index, every blank cell named as one
    """
    if not isinstance(index, pd.MultiIndex):
        return index.fillna("")

    return pd.MultiIndex.from_frame(index.to_frame(index=False).fillna(""))
