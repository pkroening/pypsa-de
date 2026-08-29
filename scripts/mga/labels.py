# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
The vocabulary the mga study indexes and selects its results by.
"""

NO_COUNTRY: str = "no_country"
TOTAL: str = "total"
INDEX: list[str] = ["component", "name"]

STATIC: str = "static"
DYNAMIC: str = "dynamic"

# Transmission and distribution make up one electricity pool per region: the link
# between them never crosses a border and rooftop generation is not left out
ELECTRICITY_CARRIERS: list[str] = ["AC", "low voltage"]
