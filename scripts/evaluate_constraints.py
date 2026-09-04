# SPDX-FileCopyrightText: Peter Kröning
#
# SPDX-License-Identifier: MIT
"""
Rank the constraints of every solved network of one pathway by their shadow price.

A constraint is active where its Lagrange multiplier is non-zero, the rate at which the
objective moves once the right hand side of the row is relaxed by a unit. Ranking the
constraints by it shows what holds a pathway where it is, and what the near optimal
bounds of the mga study, see `set_mga_constraints`, cost the optimization. A multiplier
carries the unit of the row it belongs to, so the ranking compares like for like within
a family of rows rather than across all of them.

Only the multipliers pypsa writes back onto the solved network are available here: the
one of every global constraint, the near optimal and the emission rows among them, and
the nodal prices. The bounds of the components follow with
`solving: options: assign_all_duals: true`, at the price of solving every network again.

Every multiplier is reported twice: as the solver left it, on the scale of whatever the
run optimizes, and divided by the multiplier of the near optimal cost row, which puts it
back into currency, see `near_optimal_mu`. The two are the same on a cost optimal run.
"""

import logging

import numpy as np
import pandas as pd
import pypsa

from scripts._helpers import configure_logging, set_scenario_config
from scripts.mga.nearoptimal import near_optimal_mu

logger = logging.getLogger(__name__)

ACTIVE_TOLERANCE: float = 1e-6


def summarize_duals(duals: np.ndarray) -> dict[str, float]:
    """
    Reduce the multipliers of a group of rows to how hard the group binds.

    Parameters
    ----------
    duals : np.ndarray
        Multiplier per row of the group

    Returns
    -------
    dict[str, float]
        Number of rows, number of active ones, the largest multiplier by magnitude and
        the mean over the active rows
    """
    duals = duals[~np.isnan(duals)]
    active = duals[np.abs(duals) > ACTIVE_TOLERANCE]

    return {
        "constraints": duals.size,
        "active": active.size,
        "mu_max": duals[np.abs(duals).argmax()] if duals.size else np.nan,
        "mu_mean": active.mean() if active.size else np.nan,
    }


def global_constraint_duals(
    n: pypsa.Network,
) -> dict[tuple[str, str], dict[str, float]]:
    """
    Read the multiplier of every global constraint, each of them a row of its own.

    These carry the bounds the mga study puts on the network, whose row scaling
    `unscale_constraint_duals` has already taken off `mu`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[tuple[str, str], dict[str, float]]
        Summarized multipliers, per constraint and carrier
    """
    return {
        (f"GlobalConstraint-{name}", ""): summarize_duals(np.array([mu]))
        for name, mu in n.global_constraints["mu"].dropna().items()
    }


def component_duals(n: pypsa.Network) -> dict[tuple[str, str], dict[str, float]]:
    """
    Read the multipliers pypsa wrote back onto the components, grouped by carrier.

    Every dynamic attribute holding a multiplier is one family of rows, a bound of the
    component per snapshot: the capacities as `mu_upper` and `mu_lower`, the ramps, the
    state of charge of the stores, and the nodal balance as `marginal_price`. The latter
    is the only one pypsa scales back by the snapshot weightings, so it is a price per
    unit rather than per weighted snapshot.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    dict[tuple[str, str], dict[str, float]]
        Summarized multipliers, per constraint and carrier
    """
    duals = {}
    for c in n.components:
        carriers = c.static.get("carrier")
        for attr, values in c.dynamic.items():
            if values.empty or not (attr.startswith("mu") or attr == "marginal_price"):
                continue

            row = (
                "nodal_balance"
                if attr == "marginal_price"
                else attr.removeprefix("mu_")
            )
            if carriers is None:
                duals[f"{c.name}-{row}", ""] = summarize_duals(values.to_numpy())
                continue

            groups = carriers.reindex(values.columns).fillna("")
            for carrier, members in values.columns.to_series().groupby(groups):
                duals[f"{c.name}-{row}", carrier] = summarize_duals(
                    values[members].to_numpy()
                )

    return duals


def evaluate_constraints(n: pypsa.Network) -> pd.DataFrame:
    """
    Rank the constraints of one solved network by the multiplier they carry.

    Parameters
    ----------
    n : pypsa.Network
        Solved network

    Returns
    -------
    pd.DataFrame
        Summarized multipliers per constraint and carrier, in the units of the run and
        in currency, the ones binding hardest first
    """
    components = component_duals(n)
    if not components:
        logger.warning(
            "The network carries no multipliers of its components. Solve with "
            "`solving: options: assign_all_duals: true` to have pypsa write them back."
        )

    duals = global_constraint_duals(n) | components
    constraints = pd.DataFrame(
        duals.values(),
        index=pd.MultiIndex.from_tuples(duals, names=["constraint", "carrier"]),
    )
    constraints[["constraints", "active"]] = constraints[
        ["constraints", "active"]
    ].astype(int)
    constraints[["mu_max_eur", "mu_mean_eur"]] = constraints[
        ["mu_max", "mu_mean"]
    ].to_numpy() / near_optimal_mu(n)

    return constraints.sort_values("mu_max", key=abs, ascending=False)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "evaluate_constraints",
            clusters="6",
            opts="",
            sector_opts="",
            mga="_min-imports_net_carrier_PE_0.05",
            configfiles=[
                "config/config.mga.yaml",
                "config/test/config.mga.yaml",
            ],
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    constraints = {}
    for horizon, path in zip(
        snakemake.params.planning_horizons, snakemake.input.networks, strict=True
    ):
        logger.info(f"Ranking the constraints of {path}")

        n = pypsa.Network(path)
        constraints[horizon] = evaluate_constraints(n)

        del n

    pd.concat(constraints, names=["planning_horizon"]).to_csv(
        snakemake.output.constraints
    )
