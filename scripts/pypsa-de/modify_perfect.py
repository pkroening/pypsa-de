# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Adjust a pathway solved at once to the PyPSA-DE specifications of the German fleet.

`modify_brownfield` does the same per horizon of a myopic run, where a network holds one
year and what the year forbids can be dropped from it. A perfect foresight run holds
every year in one network, so the fleet half is written against the periods instead.
"""

import logging

import numpy as np
import pypsa

from scripts._helpers import (
    configure_logging,
    mock_snakemake,
    set_scenario_config,
    update_config_from_wildcards,
)

logger = logging.getLogger(__name__)


def generation_ban(n, bans, carriers):
    """
    Retire the fleet of a carrier in the year its country bans it.

    A ban is a lifetime here rather than a removal: `get_active_assets` reads it per
    period, so the fleet runs until the year of the ban and stands idle after it. The
    `active` flag would not do, holding one value for the whole pathway.
    """
    for ct, ban_year in bans.items():
        assets = n.links.index[
            (n.links.index.str[:2] == ct) & n.links.carrier.isin(carriers)
        ]
        if assets.empty:
            continue

        # a plant retiring by itself before the ban keeps the lifetime it has
        lifetime = np.minimum(
            n.links.lifetime[assets],
            (int(ban_year) - n.links.build_year[assets]).clip(lower=0),
        )
        logger.info(
            f"Ban on {', '.join(carriers)} in {ct} from {ban_year}: retiring "
            f"{(lifetime < n.links.lifetime[assets]).sum()} of {len(assets)} links early"
        )
        n.links.loc[assets, "lifetime"] = lifetime


if __name__ == "__main__":
    if "snakemake" not in globals():
        snakemake = mock_snakemake(
            "modify_perfect",
            clusters=27,
            opts="",
            sector_opts="none",
            run="perfect",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)
    logger.info("Adjusting the pathway to PyPSA-DE specifications")

    n = pypsa.Network(snakemake.input.network)

    generation_ban(
        n,
        snakemake.params.coal_ban,
        ["coal", "lignite", "urban central coal CHP", "urban central lignite CHP"],
    )

    generation_ban(n, snakemake.params.nuclear_ban, ["nuclear"])

    n.export_to_netcdf(snakemake.output.network)
