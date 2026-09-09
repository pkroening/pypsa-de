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
the nodal prices. The bounds of the components are not among them, see
`solving: options: assign_all_duals`.

Every multiplier is reported twice: as the solver left it, on the scale of whatever the
run optimizes, and divided by the multiplier of the near optimal cost row, which puts it
back into currency, see `near_optimal_mu`. The two are the same on a cost optimal run.

A nodal price stands for a whole carrier here, one row per bus and snapshot, so it is
averaged over the energy its bus carries and the ranking goes by that mean rather than
by the most extreme row of the group: the balance of a bus that trades nothing is
degenerate and carries whatever multiplier the solver happened to leave, which used to
head the ranking. The energy the group is weighed by is reported beside it.
"""

import logging

import numpy as np
import pandas as pd
import pypsa

from scripts._helpers import configure_logging, set_scenario_config
from scripts.mga.nearoptimal import near_optimal_mu

logger = logging.getLogger(__name__)

ACTIVE_TOLERANCE: float = 1e-6


def summarize_duals(
    duals: np.ndarray, weights: np.ndarray | None = None
) -> dict[str, float]:
    """
    Reduce the multipliers of a group of rows to how hard the group binds: the number of
    rows, the active ones, the largest multiplier by magnitude and the mean over the
    active rows weighted by `weights`, every row counting the same without them.
    """
    duals = np.asarray(duals, dtype=float)
    if weights is None:
        weights = np.ones_like(duals)
    weights = np.broadcast_to(weights, duals.shape)

    known = ~np.isnan(duals)
    duals, weights = duals[known], weights[known]
    active = np.abs(duals) > ACTIVE_TOLERANCE

    return {
        "constraints": duals.size,
        "active": int(active.sum()),
        "mu_max": duals[np.abs(duals).argmax()] if duals.size else np.nan,
        "mu_mean": (
            np.average(duals[active], weights=weights[active])
            if weights[active].sum()
            else np.nan
        ),
    }


def global_constraint_duals(
    n: pypsa.Network,
) -> dict[tuple[str, str], dict[str, float]]:
    """
    The multiplier of every global constraint, each a row of its own, the scaling of the
    mga rows already taken off by `unscale_constraint_duals`.
    """
    return {
        (f"GlobalConstraint-{name}", ""): summarize_duals(np.array([mu]))
        for name, mu in n.global_constraints["mu"].dropna().items()
    }


def nodal_price_duals(n: pypsa.Network) -> dict[tuple[str, str], dict[str, float]]:
    """
    The nodal prices pypsa wrote onto the buses, summarised per carrier and weighed by
    the energy the bus carries; a price is the multiplier of the balance, the one row
    pypsa scales back to a price per unit.
    """
    prices = n.buses_t.marginal_price
    if prices.empty:
        return {}

    carriers = n.buses["carrier"].reindex(prices.columns).fillna("")
    energy = (
        n.statistics.supply(groupby="bus")
        .groupby("bus")
        .sum()
        .reindex(prices.columns)
        .fillna(0.0)
    )

    return {
        ("Bus-nodal_balance", carrier): summarize_duals(
            prices[members].to_numpy(), energy[members].to_numpy()
        )
        | {"energy": energy[members].sum()}
        for carrier, members in prices.columns.to_series().groupby(carriers)
    }


def evaluate_constraints(n: pypsa.Network) -> pd.DataFrame:
    """
    Rank the constraints of one solved network by the multiplier they carry, per
    constraint and carrier, in the units of the run and in currency, the ones binding
    hardest first.
    """
    duals = global_constraint_duals(n) | nodal_price_duals(n)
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

    return constraints.sort_values("mu_mean", key=abs, ascending=False)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "evaluate_constraints",
            clusters="6",
            opts="",
            sector_opts="",
            mga="",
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
