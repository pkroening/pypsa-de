import logging
import sys

import numpy as np
import pandas as pd
from xarray import DataArray

from scripts.prepare_sector_network import determine_emission_sectors
from scripts.regional.co2 import CO2_SCALE

logger = logging.getLogger(__name__)


def investment_years(n, snakemake):
    """The years the constraints are read for, one per investment period."""
    if n.has_investment_periods:
        return [int(period) for period in n.investment_periods]
    return [int(snakemake.wildcards.planning_horizons[-4:])]


def period_snapshots(n, investment_year):
    """The snapshots one investment year is measured over."""
    if not n.has_investment_periods:
        return n.snapshots
    sns = n.snapshots[n.snapshots.get_level_values("period") == investment_year]
    # slicing drops the name, and linopy names the dimension of a variable by it
    sns.name = n.snapshots.name
    return sns


def period_of(n, investment_year):
    """
    The period a constraint belongs to, which `split_perfect_foresight` reads to keep
    it in the network of its own period and to bring its dual back onto the annual
    scale. A myopic run holds one period and leaves it unset.
    """
    return investment_year if n.has_investment_periods else np.nan


def period_suffix(n, investment_year):
    """
    Tells the constraint of one period from those of another, where a run holds
    several. A myopic run holds one and keeps the names it always had.
    """
    return f"-{investment_year}" if n.has_investment_periods else ""


def add_capacity_limits(n, investment_year, limits_capacity, sense="maximum"):
    suffix = period_suffix(n, investment_year)

    for c in n.iterate_components(limits_capacity):
        logger.info(f"Adding {sense} constraints for {c.list_name}")

        # Every vintage still standing in this period counts towards its limit, and
        # none that is retired or not yet built
        active = (
            c.get_active_assets(investment_year)
            if n.has_investment_periods
            else c.static.active
        )

        attr = "e" if c.name == "Store" else "p"
        units = "MWh or tCO2" if c.name == "Store" else "MW"

        for carrier in limits_capacity[c.name]:
            for ct in limits_capacity[c.name][carrier]:
                if investment_year not in limits_capacity[c.name][carrier][ct].keys():
                    continue

                limit = 1e3 * limits_capacity[c.name][carrier][ct][investment_year]

                logger.info(
                    f"Adding constraint on {c.name} {carrier} capacity in {ct} to be {sense} {limit} {units}"
                )

                valid_components = (
                    (c.static.index.str[:2] == ct)
                    & (c.static.carrier.str[: len(carrier)] == carrier)
                    & ~c.static.carrier.str.contains("thermal")
                )  # exclude solar thermal

                existing_index = c.static.index[
                    valid_components & ~c.static[attr + "_nom_extendable"] & active
                ]
                extendable_index = c.static.index[
                    valid_components & c.static[attr + "_nom_extendable"] & active
                ]

                if extendable_index.empty:
                    logger.info(
                        f"No extendable {c.name} with carrier {carrier} found in {ct}. Skipping constraint."
                    )
                    continue

                existing_capacity = c.static.loc[existing_index, attr + "_nom"].sum()

                logger.info(
                    f"Existing {c.name} {carrier} capacity in {ct}: {existing_capacity} {units}"
                )

                nom = n.model[c.name + "-" + attr + "_nom"].loc[extendable_index]

                lhs = nom.sum()

                cname = f"capacity_{sense}-{ct}-{c.name}-{carrier.replace(' ', '-')}{suffix}"

                if cname in n.global_constraints.index:
                    logger.warning(
                        f"Global constraint {cname} already exists. Dropping and adding it again."
                    )
                    n.global_constraints.drop(cname, inplace=True)

                rhs = limit - existing_capacity

                if sense == "maximum":
                    if rhs <= 0:
                        logger.warning(
                            f"Existing capacity in {ct} for carrier {carrier} already exceeds the limit of {limit} MW. Limiting capacity expansion for this investment period to 0."
                        )
                        rhs = 0

                    n.model.add_constraints(
                        lhs <= rhs,
                        name=f"GlobalConstraint-{cname}",
                    )
                    n.add(
                        "GlobalConstraint",
                        cname,
                        constant=rhs,
                        sense="<=",
                        type="",
                        carrier_attribute="",
                        investment_period=period_of(n, investment_year),
                    )

                elif sense == "minimum":
                    n.model.add_constraints(
                        lhs >= rhs,
                        name=f"GlobalConstraint-{cname}",
                    )
                    n.add(
                        "GlobalConstraint",
                        cname,
                        constant=rhs,
                        sense=">=",
                        type="",
                        carrier_attribute="",
                        investment_period=period_of(n, investment_year),
                    )
                else:
                    logger.error("sense {sense} not recognised")
                    sys.exit()


def add_production_limits(n, investment_year, limits_production, sense="maximum"):

    assert limits_production.keys() == {"Link"}, (
        "limits_production only supports Link components"
    )

    sns = period_snapshots(n, investment_year)
    weights = n.snapshot_weightings.generators.loc[sns]
    suffix = period_suffix(n, investment_year)

    for carrier in limits_production["Link"]:
        for ct in limits_production["Link"][carrier]:
            if investment_year not in limits_production["Link"][carrier][ct].keys():
                continue

            limit = 1e6 * limits_production["Link"][carrier][ct][investment_year]
            logger.info(
                f"Adding constraint on {'Link'} {carrier} production in {ct} to be {sense} {limit} MWh/a"
            )

            valid_components = (n.links.index.str[:2] == ct) & (
                n.links.carrier == carrier
            )
            efficiency = n.links.loc[valid_components, "efficiency"]
            lhs = (
                n.model["Link-p"].loc[sns, efficiency.index] * weights * efficiency
            ).sum()

            cname = f"production_{sense}-{ct}-Link-{carrier.replace(' ', '-')}{suffix}"

            if cname in n.global_constraints.index:
                logger.warning(
                    f"Global constraint {cname} already exists. Dropping and adding it again."
                )
                n.global_constraints.drop(cname, inplace=True)

            if sense == "maximum":
                n.model.add_constraints(
                    lhs <= limit,
                    name=f"GlobalConstraint-{cname}",
                )
                n.add(
                    "GlobalConstraint",
                    cname,
                    constant=limit,
                    sense="<=",
                    type="",
                    carrier_attribute="",
                    investment_period=period_of(n, investment_year),
                )
            elif sense == "minimum":
                n.model.add_constraints(
                    lhs >= limit,
                    name=f"GlobalConstraint-{cname}",
                )
                n.add(
                    "GlobalConstraint",
                    cname,
                    constant=limit,
                    sense=">=",
                    type="",
                    carrier_attribute="",
                    investment_period=period_of(n, investment_year),
                )
            else:
                logger.error("sense {sense} not recognised")
                sys.exit()


def add_power_limits(n, investment_year, limits_power_max):
    """
    " Restricts the maximum inflow/outflow of electricity from/to a country.
    """

    sns = period_snapshots(n, investment_year)
    suffix = period_suffix(n, investment_year)

    def add_pos_neg_aux_variables(n, idx, var_name, infix):
        """
        For every snapshot in the network `n` this functions adds auxiliary variables corresponding to the positive and negative parts of the dynamical variables of the network components specified in the index `idx`. The `infix` parameter is used to create unique names for the auxiliary variables and constraints.

        Parameters
        ----------
        n : pypsa.Network
            The PyPSA network object containing the model.
        idx : pandas.Index
            The index of the network component (e.g., lines or links) for which to create auxiliary variables.
        infix : str
            A string used to create unique names for the auxiliary variables and constraints.
        """
        var = n.model[var_name].loc[sns, idx]
        aux_pos = n.model.add_variables(
            name=f"{var_name}-{infix}-aux-pos",
            lower=0,
            coords=[sns, idx],
        )
        aux_neg = n.model.add_variables(
            name=f"{var_name}-{infix}-aux-neg",
            upper=0,
            coords=[sns, idx],
        )
        n.model.add_constraints(
            aux_pos >= var,
            name=f"{var_name}-{infix}-aux-pos-constr",
        )
        n.model.add_constraints(
            aux_neg <= var,
            name=f"{var_name}-{infix}-aux-neg-constr",
        )
        return aux_pos, aux_neg

    for ct in limits_power_max:
        if investment_year not in limits_power_max[ct].keys():
            continue

        lim = 1e3 * limits_power_max[ct][investment_year]  # in MW

        logger.info(
            f"Adding constraint on electricity import/export from/to {ct} to be < {lim} MW"
        )
        # identify interconnectors

        incoming_lines = n.lines.query(
            f"not bus0.str.startswith('{ct}') and bus1.str.startswith('{ct}') and active"
        )
        outgoing_lines = n.lines.query(
            f"bus0.str.startswith('{ct}') and not bus1.str.startswith('{ct}') and active"
        )
        incoming_links = n.links.query(
            f"not bus0.str.startswith('{ct}') and bus1.str.startswith('{ct}') and carrier == 'DC' and active"
        )
        outgoing_links = n.links.query(
            f"bus0.str.startswith('{ct}') and not bus1.str.startswith('{ct}') and carrier == 'DC' and active"
        )

        # define auxiliary variables for positive and negative parts of line and link flows

        incoming_lines_aux_pos, incoming_lines_aux_neg = add_pos_neg_aux_variables(
            n, incoming_lines.index, "Line-s", f"incoming-{ct}{suffix}"
        )

        outgoing_lines_aux_pos, outgoing_lines_aux_neg = add_pos_neg_aux_variables(
            n, outgoing_lines.index, "Line-s", f"outgoing-{ct}{suffix}"
        )

        incoming_links_aux_pos, incoming_links_aux_neg = add_pos_neg_aux_variables(
            n, incoming_links.index, "Link-p", f"incoming-{ct}{suffix}"
        )

        outgoing_links_aux_pos, outgoing_links_aux_neg = add_pos_neg_aux_variables(
            n, outgoing_links.index, "Link-p", f"outgoing-{ct}{suffix}"
        )
        # To constraint the absolute values of imports and exports, we have to sum the
        # corresponding positive and negative flows separately, using the auxiliary variables

        import_lhs = (
            incoming_links_aux_pos
            + incoming_lines_aux_pos
            - outgoing_links_aux_neg
            - outgoing_lines_aux_neg
        ).sum(dim="name") / 10

        export_lhs = (
            outgoing_links_aux_pos
            + outgoing_lines_aux_pos
            - incoming_links_aux_neg
            - incoming_lines_aux_neg
        ).sum(dim="name") / 10

        n.model.add_constraints(
            import_lhs <= lim / 10, name=f"Power-import-limit-{ct}{suffix}"
        )
        n.model.add_constraints(
            export_lhs <= lim / 10, name=f"Power-export-limit-{ct}{suffix}"
        )


def h2_import_limits(n, investment_year, limits_volume_max):
    sns = period_snapshots(n, investment_year)
    weights = n.snapshot_weightings.generators.loc[sns]
    suffix = period_suffix(n, investment_year)

    for ct in limits_volume_max["h2_import"]:
        limit = limits_volume_max["h2_import"][ct][investment_year] * 1e6

        logger.info(f"limiting H2 imports in {ct} to {limit / 1e6} TWh/a")
        pipeline_carrier = [
            "H2 pipeline",
            "H2 pipeline (Kernnetz)",
            "H2 pipeline retrofitted",
        ]
        incoming = n.links.index[
            (n.links.carrier.isin(pipeline_carrier))
            & (n.links.bus0.str[:2] != ct)
            & (n.links.bus1.str[:2] == ct)
        ]
        outgoing = n.links.index[
            (n.links.carrier.isin(pipeline_carrier))
            & (n.links.bus0.str[:2] == ct)
            & (n.links.bus1.str[:2] != ct)
        ]

        incoming_p = (n.model["Link-p"].loc[sns, incoming] * weights).sum()
        outgoing_p = (n.model["Link-p"].loc[sns, outgoing] * weights).sum()

        lhs = incoming_p - outgoing_p

        cname = f"H2_import_limit-{ct}{suffix}"

        n.model.add_constraints(lhs <= limit, name=f"GlobalConstraint-{cname}")

        if cname in n.global_constraints.index:
            logger.warning(
                f"Global constraint {cname} already exists. Dropping and adding it again."
            )
            n.global_constraints.drop(cname, inplace=True)

        n.add(
            "GlobalConstraint",
            cname,
            constant=limit,
            sense="<=",
            type="",
            carrier_attribute="",
            investment_period=period_of(n, investment_year),
        )

        logger.info("Adding H2 export ban")

        cname = f"H2_export_ban-{ct}{suffix}"

        n.model.add_constraints(lhs >= 0, name=f"GlobalConstraint-{cname}")

        if cname in n.global_constraints.index:
            logger.warning(
                f"Global constraint {cname} already exists. Dropping and adding it again."
            )
            n.global_constraints.drop(cname, inplace=True)

        n.add(
            "GlobalConstraint",
            cname,
            constant=0,
            sense=">=",
            type="",
            carrier_attribute="",
            investment_period=period_of(n, investment_year),
        )


def electricity_import_limits(n, investment_year, limits_volume_max):
    sns = period_snapshots(n, investment_year)
    weights = n.snapshot_weightings.generators.loc[sns]
    suffix = period_suffix(n, investment_year)

    for ct in limits_volume_max["electricity_import"]:
        limit = limits_volume_max["electricity_import"][ct][investment_year] * 1e6

        if limit < 0:
            limit *= weights.sum() / 8760

        logger.info(f"limiting electricity imports in {ct} to {limit / 1e6} TWh/a")

        incoming_line = n.lines.index[
            (n.lines.carrier == "AC")
            & (n.lines.bus0.str[:2] != ct)
            & (n.lines.bus1.str[:2] == ct)
            & n.lines.active
        ]
        outgoing_line = n.lines.index[
            (n.lines.carrier == "AC")
            & (n.lines.bus0.str[:2] == ct)
            & (n.lines.bus1.str[:2] != ct)
            & n.lines.active
        ]

        incoming_link = n.links.index[
            (n.links.carrier == "DC")
            & (n.links.bus0.str[:2] != ct)
            & (n.links.bus1.str[:2] == ct)
            & n.links.active
        ]
        outgoing_link = n.links.index[
            (n.links.carrier == "DC")
            & (n.links.bus0.str[:2] == ct)
            & (n.links.bus1.str[:2] != ct)
            & n.links.active
        ]

        incoming_line_p = (n.model["Line-s"].loc[sns, incoming_line] * weights).sum()
        outgoing_line_p = (n.model["Line-s"].loc[sns, outgoing_line] * weights).sum()

        incoming_link_p = (n.model["Link-p"].loc[sns, incoming_link] * weights).sum()
        outgoing_link_p = (n.model["Link-p"].loc[sns, outgoing_link] * weights).sum()

        lhs = (incoming_link_p - outgoing_link_p) + (incoming_line_p - outgoing_line_p)

        cname = f"Electricity_import_limit-{ct}{suffix}"

        n.model.add_constraints(lhs <= limit, name=f"GlobalConstraint-{cname}")

        if cname in n.global_constraints.index:
            logger.warning(
                f"Global constraint {cname} already exists. Dropping and adding it again."
            )
            n.global_constraints.drop(cname, inplace=True)

        n.add(
            "GlobalConstraint",
            cname,
            constant=limit,
            sense="<=",
            type="",
            carrier_attribute="",
            investment_period=period_of(n, investment_year),
        )


def add_national_co2_budgets(n, snakemake, national_co2_budgets, investment_year):
    """
    Add a set of emissions limit constraints for specified countries.

    The countries and emissions limits are specified in the config file entry 'co2_budget_national'.

    Parameters
    ----------
    n : pypsa.Network
    snakemake : snakemake.io.Snakemake
    national_co2_budgets : dict
    investment_year : int

    """
    logger.info("Adding national CO2 budgets")
    sns = period_snapshots(n, investment_year)
    weights = n.snapshot_weightings.generators.loc[sns]
    suffix = period_suffix(n, investment_year)
    nyears = weights.sum() / 8760

    sectors = determine_emission_sectors(n.config["sector"])
    energy_totals = pd.read_csv(snakemake.input.energy_totals, index_col=[0, 1])

    # convert MtCO2 to tCO2
    co2_totals = 1e6 * pd.read_csv(snakemake.input.co2_totals_name, index_col=0)

    co2_total_totals = co2_totals[sectors].sum(axis=1) * nyears

    for ct in national_co2_budgets:
        cname = f"co2_limit-{ct}{suffix}"
        limit = co2_total_totals[ct] * national_co2_budgets[ct][investment_year]
        logger.info(
            f"Limiting emissions in country {ct} to {national_co2_budgets[ct][investment_year]:.1%} of "
            f"1990 levels, i.e. {limit:,.2f} tCO2/a",
        )

        if f"GlobalConstraint-{cname}" in n.model.constraints:
            n.model.constraints[f"GlobalConstraint-{cname}"].rhs = limit / CO2_SCALE
            n.global_constraints.loc[cname, "constant"] = limit
            continue

        raise RuntimeError(
            f"No CO2 budget of {ct} whose bound could be moved. Set `co2_constraint` "
            "to `regional`, so that `add_co2limit` writes one per country."
        )

        if ct != "DE":
            logger.error(
                f"CO2 budget for countries other than `DE` is not yet supported. Found country {ct}. Please check the config file."
            )

        lhs = []

        for port in [col[3:] for col in n.links if col.startswith("bus")]:
            links = n.links.index[
                (n.links.index.str[:2] == ct)
                & (n.links[f"bus{port}"] == "co2 atmosphere")
                & ~n.links.carrier.str.contains(
                    "shipping|aviation"
                )  # first exclude aviation to multiply it with a domestic factor later
            ]

            logger.info(
                f"For {ct} adding following link carriers to port {port} CO2 constraint: {n.links.loc[links, 'carrier'].unique()}"
            )

            if port == "0":
                efficiency = -1.0
            elif port == "1":
                efficiency = n.links.loc[links, "efficiency"]
            else:
                efficiency = n.links.loc[links, f"efficiency{port}"]

            lhs.append((n.model["Link-p"].loc[sns, links] * efficiency * weights).sum())

        # Aviation demand
        domestic_aviation = energy_totals.loc[
            (ct, snakemake.params.energy_year), "total domestic aviation"
        ]
        international_aviation = energy_totals.loc[
            (ct, snakemake.params.energy_year), "total international aviation"
        ]
        domestic_aviation_factor = domestic_aviation / (
            domestic_aviation + international_aviation
        )
        aviation_links = n.links[
            (n.links.index.str[:2] == ct) & (n.links.carrier == "kerosene for aviation")
        ]
        lhs.append(
            (
                n.model["Link-p"].loc[sns, aviation_links.index]
                * aviation_links.efficiency2
                * weights
            ).sum()
            * domestic_aviation_factor
        )
        logger.info(
            f"Adding domestic aviation emissions for {ct} with a factor of {domestic_aviation_factor}"
        )

        # Shipping oil
        domestic_navigation = energy_totals.loc[
            (ct, snakemake.params.energy_year), "total domestic navigation"
        ]
        international_navigation = energy_totals.loc[
            (ct, snakemake.params.energy_year), "total international navigation"
        ]
        domestic_navigation_factor = domestic_navigation / (
            domestic_navigation + international_navigation
        )
        shipping_links = n.links[
            (n.links.index.str[:2] == ct) & (n.links.carrier == "shipping oil")
        ]
        lhs.append(
            (
                n.model["Link-p"].loc[sns, shipping_links.index]
                * shipping_links.efficiency2
                * weights
            ).sum()
            * domestic_navigation_factor
        )

        # Shipping methanol
        shipping_meoh_links = n.links[
            (n.links.index.str[:2] == ct) & (n.links.carrier == "shipping methanol")
        ]
        if not shipping_meoh_links.empty:  # no shipping methanol in 2025
            lhs.append(
                (
                    n.model["Link-p"].loc[sns, shipping_meoh_links.index]
                    * shipping_meoh_links.efficiency2
                    * weights
                ).sum()
                * domestic_navigation_factor
            )

        logger.info(
            f"Adding domestic shipping emissions for {ct} with a factor of {domestic_navigation_factor}"
        )

        # Adding Efuel imports and exports to constraint
        incoming_oil = n.links.index[n.links.index == f"EU renewable oil -> {ct} oil"]
        outgoing_oil = n.links.index[n.links.index == f"{ct} renewable oil -> EU oil"]

        lhs.append(
            (-1 * n.model["Link-p"].loc[sns, incoming_oil] * 0.2571 * weights).sum()
        )
        lhs.append((n.model["Link-p"].loc[sns, outgoing_oil] * 0.2571 * weights).sum())

        incoming_methanol = n.links.index[
            n.links.index == f"EU methanol -> {ct} methanol"
        ]
        outgoing_methanol = n.links.index[
            n.links.index == f"{ct} methanol -> EU methanol"
        ]

        # the carbon a unit of methanol carries, the same on every industry methanol
        # link whether the demand is pooled EU-wide or resolved per node
        methanol_emissions = n.links.loc[
            n.links.carrier == "industry methanol", "efficiency2"
        ].iloc[0]
        lhs.append(
            (
                -1
                * n.model["Link-p"].loc[sns, incoming_methanol]
                * methanol_emissions
                * weights
            ).sum()
        )

        lhs.append(
            (
                n.model["Link-p"].loc[sns, outgoing_methanol]
                * methanol_emissions
                * weights
            ).sum()
        )

        # Methane
        incoming_CH4 = n.links.index[n.links.index == f"EU renewable gas -> {ct} gas"]
        outgoing_CH4 = n.links.index[n.links.index == f"{ct} renewable gas -> EU gas"]

        lhs.append(
            (-1 * n.model["Link-p"].loc[sns, incoming_CH4] * 0.198 * weights).sum()
        )

        lhs.append((n.model["Link-p"].loc[sns, outgoing_CH4] * 0.198 * weights).sum())

        lhs = sum(lhs)

        n.model.add_constraints(
            lhs <= limit,
            name=f"GlobalConstraint-{cname}",
        )

        if cname in n.global_constraints.index:
            logger.warning(
                f"Global constraint {cname} already exists. Dropping and adding it again."
            )
            n.global_constraints.drop(cname, inplace=True)

        n.add(
            "GlobalConstraint",
            cname,
            constant=limit,
            sense="<=",
            type="",
            carrier_attribute="",
            investment_period=period_of(n, investment_year),
        )


def force_boiler_profiles_existing_per_load(n):
    """
    This scales the boiler dispatch to the load profile with a factor common to
    all boilers at load.
    """

    logger.info("Forcing boiler profiles for existing ones")

    decentral_boilers = n.links.index[
        n.links.carrier.str.contains("boiler")
        & ~n.links.carrier.str.contains("urban central")
        & ~n.links.p_nom_extendable
    ]

    if decentral_boilers.empty:
        return

    boiler_loads = n.links.loc[decentral_boilers, "bus1"]
    boiler_loads = boiler_loads[boiler_loads.isin(n.loads_t.p_set.columns)]
    decentral_boilers = boiler_loads.index
    boiler_profiles_pu = n.loads_t.p_set[boiler_loads].div(
        n.loads_t.p_set[boiler_loads].max(), axis=1
    )
    boiler_profiles_pu.columns = decentral_boilers
    boiler_profiles = DataArray(
        boiler_profiles_pu.multiply(n.links.loc[decentral_boilers, "p_nom"], axis=1)
    )

    boiler_load_index = pd.Index(boiler_loads.unique())
    boiler_load_index.name = "Load"

    # per load scaling factor
    n.model.add_variables(coords=[boiler_load_index], name="Load-profile_factor")

    # clumsy indicator matrix to map boilers to loads
    df = pd.DataFrame(index=boiler_load_index, columns=decentral_boilers, data=0.0)
    for k, v in boiler_loads.items():
        df.loc[v, k] = 1.0

    lhs = n.model["Link-p"].loc[:, decentral_boilers] - (
        boiler_profiles * DataArray(df) * n.model["Load-profile_factor"]
    ).sum("Load")

    n.model.add_constraints(lhs, "=", 0, "Link-fixed_profile")

    # hack so that PyPSA doesn't complain there is nowhere to store the variable
    n.loads["profile_factor_opt"] = 0.0


def force_boiler_profiles_existing_per_boiler(n, investment_year):
    """
    This scales each boiler dispatch to be proportional to the load profile.
    """
    sns = period_snapshots(n, investment_year)
    suffix = period_suffix(n, investment_year)

    logger.info(
        "Forcing each existing boiler dispatch to be proportional to the load profile"
    )

    # A boiler already held to a profile per unit, see `fix_new_boiler_profiles`, keeps
    # the one it has: a second profile of its own would contradict the first.
    decentral_boilers = n.links.index[
        n.links.carrier.str.contains("boiler")
        & ~n.links.carrier.str.contains("urban central")
        & ~n.links.p_nom_extendable
    ].difference(n.links_t.p_min_pu.columns)

    if decentral_boilers.empty:
        return

    boiler_loads = n.links.loc[decentral_boilers, "bus1"]
    boiler_loads = boiler_loads[boiler_loads.isin(n.loads_t.p_set.columns)]
    decentral_boilers = boiler_loads.index
    boiler_loads_t = n.loads_t.p_set.loc[sns, boiler_loads]
    boiler_profiles_pu = boiler_loads_t.div(boiler_loads_t.max(), axis=1)
    boiler_profiles_pu.columns = decentral_boilers
    boiler_profiles = DataArray(
        boiler_profiles_pu.multiply(n.links.loc[decentral_boilers, "p_nom"], axis=1)
    )

    # will be per unit, and one scaling per period: a boiler retired halfway along a
    # perfect foresight pathway is held to zero there, and sharing one scaling with the
    # periods it does run in would carry that zero back over the whole pathway
    name = f"Link-fixed_profile_scaling{suffix}"
    n.model.add_variables(coords=[decentral_boilers], name=name)

    lhs = (
        (1, n.model["Link-p"].loc[sns, decentral_boilers]),
        (
            -boiler_profiles,
            n.model[name],
        ),
    )

    n.model.add_constraints(lhs, "=", 0, name)

    # hack so that PyPSA doesn't complain there is nowhere to store the variable
    n.links[f"fixed_profile_scaling{suffix}_opt"] = 0.0


def add_h2_derivate_limit(n, investment_year, limits_volume_max):
    sns = period_snapshots(n, investment_year)
    weights = n.snapshot_weightings.generators.loc[sns]
    suffix = period_suffix(n, investment_year)

    for ct in limits_volume_max["h2_derivate_import"]:
        limit = limits_volume_max["h2_derivate_import"][ct][investment_year] * 1e6

        logger.info(f"limiting H2 derivate imports in {ct} to {limit / 1e6} TWh/a")

        incoming = n.links.loc[
            [
                "EU renewable oil -> DE oil",
                "EU methanol -> DE methanol",
                "EU renewable gas -> DE gas",
            ]
        ].index
        outgoing = n.links.loc[
            [
                "DE renewable oil -> EU oil",
                "DE methanol -> EU methanol",
                "DE renewable gas -> EU gas",
            ]
        ].index

        carrier_idx_dict = {
            # Every carrier should respect the limit individually
            "renewable_oil": 0,
            "methanol": 1,
            "renewable_gas": 2,
            # Exports of one carrier should not compensate for imports of another carrier
            "H2_derivate_oil_meoh": [0, 1],
            "H2_derivate_oil_gas": [0, 2],
            "H2_derivate_meoh_gas": [1, 2],
            # The sum of all carriers should respect the limit
            "H2_derivate_oil_meoh_gas": [0, 1, 2],
        }
        for carrier, idx in carrier_idx_dict.items():
            cname = f"{carrier}_import_limit-{ct}{suffix}"

            incoming_p = (n.model["Link-p"].loc[sns, incoming[idx]] * weights).sum()
            outgoing_p = (n.model["Link-p"].loc[sns, outgoing[idx]] * weights).sum()

            lhs = incoming_p - outgoing_p

            n.model.add_constraints(lhs <= limit, name=f"GlobalConstraint-{cname}")

            if cname in n.global_constraints.index:
                logger.warning(
                    f"Global constraint {cname} already exists. Dropping and adding it again."
                )
                n.global_constraints.drop(cname, inplace=True)

            n.add(
                "GlobalConstraint",
                cname,
                constant=limit,
                sense="<=",
                type="",
                carrier_attribute="",
                investment_period=period_of(n, investment_year),
            )

    # Export bans on efuels are implemented in modify_prenetwork by restricting p_max_pu of the DE -> EU links


def adapt_nuclear_output(n, investment_year):
    sns = period_snapshots(n, investment_year)
    weights = n.snapshot_weightings.generators.loc[sns]
    suffix = period_suffix(n, investment_year)

    logger.info(
        "limiting german electricity generation from nuclear to 2020 value of 61 TWh"
    )
    limit = 61e6

    nuclear_de_index = n.links.index[
        (n.links.carrier == "nuclear") & (n.links.index.str[:2] == "DE")
    ]

    nuclear_gen = (
        n.model["Link-p"].loc[sns, nuclear_de_index]
        * n.links.loc[nuclear_de_index, "efficiency"]
        * weights
    ).sum()

    lhs = nuclear_gen

    cname = f"Nuclear_generation_limit-DE{suffix}"

    n.model.add_constraints(lhs <= limit, name=f"GlobalConstraint-{cname}")

    if cname in n.global_constraints.index:
        logger.warning(
            f"Global constraint {cname} already exists. Dropping and adding it again."
        )
        n.global_constraints.drop(cname, inplace=True)

    n.add(
        "GlobalConstraint",
        cname,
        constant=limit,
        sense="<=",
        type="",
        carrier_attribute="",
        investment_period=period_of(n, investment_year),
    )


def add_decentral_heat_budgets(n, decentral_heat_budgets, investment_year):
    sns = period_snapshots(n, investment_year)
    weights = n.snapshot_weightings.generators.loc[sns]
    suffix = period_suffix(n, investment_year)

    carrier_dict = {
        "heat_pump": [
            "rural air heat pump",
            "rural ground heat pump",
            "urban decentral air heat pump",
        ],
        "resistive_heater": [
            "rural resistive heater",
            "urban decentral resistive heater",
        ],
        "biomass_boiler": [
            "rural biomass boiler",
            "urban decentral biomass boiler",
        ],
    }

    for asset_type, budget_dict in decentral_heat_budgets.items():
        assets = n.links.index[n.links.carrier.isin(carrier_dict[asset_type])]

        if assets.empty:
            logger.warning(
                f"No {asset_type}s found in the network. Skipping decentral {asset_type} budgets."
            )
            continue
            continue

        if investment_year not in budget_dict["DE"].keys():
            logger.warning(
                f"No decentral {asset_type} budget for {investment_year} found in the config file. Skipping."
            )
            continue
            continue

        logger.info(f"Adding decentral {asset_type} budgets")

        for ct in budget_dict:
            if ct != "DE":
                logger.error(
                    f"{asset_type.capitalize()} budget for countries other than `DE` is not yet supported. Found country {ct}. Please check the config file."
                )

            limit = budget_dict[ct][investment_year] * 1e6

            logger.info(
                f"Limiting decentral {asset_type} energy consumption in country {ct} to {limit} MWh.",
            )
            ct_assets = assets[assets.str.startswith(ct)]

            # A heat pump runs from its heat bus to its electricity bus and the other
            # two run the other way round, so what they draw reads `-p * efficiency`
            # for the one and `p` for the other
            heat_at_bus0 = (
                n.links.bus0[ct_assets].map(n.buses.carrier).str.contains("heat")
            )
            factor = -n.get_switchable_as_dense("Link", "efficiency", sns, ct_assets)
            factor.loc[:, ~heat_at_bus0] = 1.0

            lhs = (n.model["Link-p"].loc[sns, ct_assets] * factor * weights).sum()
            cname = f"decentral_{asset_type}_limit-{ct}{suffix}"
            if cname in n.global_constraints.index:
                logger.warning(
                    f"Global constraint {cname} already exists. Dropping and adding it again."
                )
                n.global_constraints.drop(cname, inplace=True)

            n.model.add_constraints(
                lhs <= limit,
                name=f"GlobalConstraint-{cname}",
            )
            n.add(
                "GlobalConstraint",
                cname,
                constant=limit,
                sense="<=",
                type="",
                carrier_attribute="",
                investment_period=period_of(n, investment_year),
            )


def additional_functionality(n, snapshots, snakemake):
    logger.info("Adding Ariadne-specific functionality")

    constraints = snakemake.params.solving["constraints"]

    # Every one of these bounds a year. A myopic solve holds the one its wildcard
    # names; a perfect foresight solve holds them all at once, and each is read for
    # the period it belongs to and bounds the snapshots of that period alone.
    for investment_year in investment_years(n, snakemake):
        logger.info(f"Adding constraints for {investment_year}")

        add_capacity_limits(
            n, investment_year, constraints["limits_capacity_min"], "minimum"
        )

        add_capacity_limits(
            n, investment_year, constraints["limits_capacity_max"], "maximum"
        )

        add_production_limits(
            n, investment_year, constraints["limits_production_min"], "minimum"
        )

        add_production_limits(
            n, investment_year, constraints["limits_production_max"], "maximum"
        )

        add_power_limits(n, investment_year, constraints["limits_power_max"])

        if snakemake.wildcards.clusters != "1":
            h2_import_limits(n, investment_year, constraints["limits_volume_max"])

            electricity_import_limits(
                n, investment_year, constraints["limits_volume_max"]
            )

        add_h2_derivate_limit(n, investment_year, constraints["limits_volume_max"])

        # force_boiler_profiles_existing_per_load(n)
        force_boiler_profiles_existing_per_boiler(n, investment_year)

        if isinstance(constraints["co2_budget_national"], dict):
            add_national_co2_budgets(
                n,
                snakemake,
                constraints["co2_budget_national"],
                investment_year,
            )
        else:
            logger.warning("No national CO2 budget specified!")

        if isinstance(constraints.get("decentral_heat_budgets"), dict):
            add_decentral_heat_budgets(
                n,
                constraints["decentral_heat_budgets"],
                investment_year,
            )

        if investment_year == 2020:
            adapt_nuclear_output(n, investment_year)
