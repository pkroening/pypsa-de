<!--
SPDX-FileCopyrightText: Peter Kröning

SPDX-License-Identifier: CC-BY-4.0
-->

This is the main repository for my master's thesis with the title "Informing Decision Makers about Near-Cost-Optimal Transition Pathways of the German Energy System".

Your main task here is to aid me with coding.

## Repositories and branches

The thesis lives in two checkouts side by side:

- `../pypsa-eur`, a fork of PyPSA-Eur, where the thesis features are developed on its
  `thesis` branch and `master` tracks upstream,
- this one, a fork of PyPSA-de, which builds the German model on top of PyPSA-Eur.
  `main` and `eur-master-to-scenarios-2026` track `upstream`, github.com/PyPSA/pypsa-de;
  `thesis` merges `pypsa-eur/thesis`, the sibling fork as a remote here, into
  `eur-master-to-scenarios-2026`, first on 2026-09-04.

We will not merge `thesis` into `main`.

A fix to what the two share belongs on `thesis` in `../pypsa-eur` and reaches this
repository through the next merge, so that the file stays identical in both and the
merge stays clean. It belongs here only when what it addresses is pypsa-de's own: its
scenario management, its rules and scripts, or a name only this repository uses.

## Repository context

The perfect foresight run of PyPSA-Eur, unmaintained there, was made to work and lives
on `thesis` as of 2026-09-03; the thesis features are being moved over to it one at a
time, the regionalisation and the national CO2 budgets first.

Changes to upstream Python scripts small and localized.
Adapting existing rules of postprocessing and collection to the mga run is desired.
Make changes in atomic steps and cycle back with the person.
Check that an instruction makes sense and verify the intent behind it before acting on
it. A question or a tentative thought ("I think we can probably reformulate this
into ...?") asks for an assessment of the idea, not for the change: answer it, name
what speaks against it, and implement only once the person has decided. Never start
a large change straight after a question.

Perfect foresight is not maintained: be cautious about the implementation.


The thesis adds a `{mga}` wildcard (empty for the cost-optimal run,
`_{min,max}-{alternative_objective}_{slack}` otherwise) that is threaded through both
solves and all postprocessing. An objective says how it reads its feature in tags at
the end of the name: an inequality feature takes a denominator and a measure,
`inequality_wind_capita_quadratic`, or a range, `inequality_wind_capita_R0.01`; an
import feature a netting, `imports_PE_fossil_net_carrier`; a capacity feature may take
a horizon, `capac_wind_2035`, the expansion of every period up to that horizon rather
than of the whole pathway, the last horizon spelled without one. One spelling names one
run, so a name leaving a tag out is refused rather than read as a default. The measured
side reports every feature under every reading, named the same way, so a run reads
back under the name it was searched along. `scripts/mga/naming.py` parses the feature,
the measure, the range and the horizon; a family parses what is its own.

New, thesis-only files:

- MGA library, `scripts/mga/`:
  one module per feature family under `scripts/mga/features/`
  (`cost.py`, `carbon.py`, `imports.py`, `capex.py`,
  `weighted.py` and the `inequality/` subpackage), the machinery around them beside it
  (`labels.py`, `naming.py`, `weights.py`, `periods.py`, `registry.py`,
  `objective.py`, `nearoptimal.py`, `sufficiency.py`, `foreign.py`, `population.py`,
  `study.py`, `plot.py`, `units.py`, `hull.py`, `flexibility.py`),
- MGA configuration and entry points:
  `config/config.mga.yaml`,
  `config/test/config.mga.yaml`,
  `scripts/prepare_mga.py`,
- Regionalisation of EU-wide buses, `scripts/regional/`:
  `buses.py`, `components.py`, `split.py`, `co2.py`, and the entry point
  `scripts/prepare_sector_network_regional.py`,
- Feature evaluation:
  `scripts/evaluate_features.py`,
  `scripts/evaluate_constraints.py`,
  `scripts/make_pathway_summary.py`,
- Perfect foresight:
  `scripts/split_perfect_foresight.py`,
- Pathway plots:
  `scripts/plot_pathways.py`,
  `scripts/plot_features.py`,
  `scripts/plot_projections.py`,
  `scripts/plot_flexibility.py`,
- Cluster runs:
  `profiles/claix/`, whose `README.md` says how to run and resume a workflow on CLAIX

A feature belongs to a family module if it changes when that feature's definition
changes; it belongs beside them if it changes when the optimisation machinery does.
The layering runs `scripts/regional/` -> `labels`/`naming`/`weights` ->
`features/*` -> `registry` -> `objective`, so a family may reach down but the
machinery reaches a family only through `registry`. Nothing under
`scripts/regional/` may import from `scripts/mga/`; upstream scripts depend on it
too. `scripts/mga/features/__init__.py` stays empty to keep that
acyclic. `prepare_mga.py` keeps its name because `solve_network` loads it by path
and calls the function named after the file.

A feature of `config/config.mga.yaml` is defined by flat carrier-to-weight mappings:
`weights` per component attribute for a capacity or a flow, `capex` per carrier for
what a fleet costs, and for an import `imports` per commodity crossing the border and
`bought_outside` per carrier the model buys outside. The parts are defined first and a
whole merges their anchors with `<<`,
so a number is written down once. A number restating the model's own config, a land
density or a conversion efficiency, is written as a number rather than derived, with
the pypsa-de override noted beside it; keep the two in step.

Upstream files carrying thesis modifications:

- Workflow:
  `Snakefile` (`{mga}` wildcard, `dump_config`),
  `rules/collect.smk` (`scenario_wildcards`, `solve_sector_networks_perfect`),
  `rules/common.smk`,
  `rules/build_sector.smk` (`prepare_sector_network_regional`),
  `rules/solve_myopic.smk` (`solve_sector_network_myopic_mga`),
  `rules/solve_perfect.smk` (`solve_sector_network_perfect_mga`,
  `split_perfect_foresight`),
  `rules/postprocess.smk` (`evaluate_features`, `evaluate_constraints`,
  `make_pathway_summary`, `plot_pathways`, `plot_features`, `plot_projections`,
  `plot_flexibility`),
- Network preparation and solving:
  `scripts/prepare_sector_network.py`,
  `scripts/add_existing_baseyear.py`,
  `scripts/add_brownfield.py`,
  `scripts/prepare_perfect_foresight.py`,
  `scripts/solve_network.py`,
- Summaries and plots:
  `scripts/make_summary.py`,
  `scripts/make_global_summary.py`,
  `scripts/make_cumulative_costs.py`,
  `scripts/plot_summary.py`,
  `scripts/plot_balance_timeseries.py`,
  `scripts/plot_heatmap_timeseries.py`,
- Configuration:
  `config/config.default.yaml`,
  `scripts/lib/validation/config/solving.py`

A perfect foresight run solves all planning horizons at once and its result is split
back into one network per horizon, see `split_perfect_foresight`, so that the
postprocessing reads a pathway the same way for either foresight, and the `{mga}`
wildcard rides along on the split rather than on the solve. The networks a perfect
foresight run is built from carry no `{mga}`: no run feeds the brownfield of the next
horizon, so every run of the study solves the same all-years network. The study's
`run.default_target_rule` is `solve_sector_networks_perfect`, so the cluster stops at
the solves, and the split and everything after it run locally off a sync of
`resources` and `results`.

The two sides of the optimisation are not on one scale under perfect foresight: a
statistic is discounted per period already and an expression is not, see
`scripts/mga/periods.py`, which is what every quantity of the study is brought onto the
scale of the pathway through. Money is summed under the discount factor and a physical
quantity under the years a period stands for; a capacity is a decision taken once and is
summed as it stands. An inequality is read per horizon rather than over the pathway.

A country may be held to the share of the energy it uses that it produces itself, the
self-sufficiency of van Greevenbroek et al. (2025), see `scripts/mga/sufficiency.py`:
one row per country and horizon, on every run alike, wherever the `self_sufficiency`
block of the config names a level for that horizon. What enters is counted by the
import feature the block names, so a commodity generator is an import and never a
production; the production is the country's own resources and what a conversion named
under `converted` delivers, nuclear electricity rather than the uranium behind it.


## What pypsa-de adds

pypsa-de calibrates the German part of the model to the Ariadne leitmodelle and carries
its own scenario management, both of which the thesis run inherits:

- `run.scenarios.enable` is on, so `run.name` is a list of scenario names, `RDIR`
  carries a `{run}` wildcard and `config_provider` resolves a lookup against the
  scenario's overrides. `build_scenarios` writes those overrides to
  `config/scenarios.automated.yaml` from the Ariadne database, so the file is rebuilt
  whenever the config changes and every name of `run.name` has to appear in it.
- The overrides are the German demand trajectories and the national CO2 budget; without
  them the model falls back to generic PyPSA-Eur assumptions.
- Since `{run}` rides in `RDIR`, the output, log and benchmark of a rule have to carry
  the same wildcards. `shared_resources.policy: base` decides per filename in
  `get_run_path` what is shared across scenarios and therefore not under `{run}`. The logs
  of every rule go through `logs` and `benchmarks`, so a log carrying no wildcard of its
  own is taken for shared while the outputs of its rule keep `{run}`; a rule that writes
  under `RESULTS` and logs without a wildcard is therefore listed in
  `shared_resources.exclude` of `config/config.de.yaml`.
- pypsa-de's own files sit in `config/config.de.yaml`, `rules/pypsa-de/` and
  `scripts/pypsa-de/`.
- The German modifications are split by what they need. `modify_prenetwork` runs on the
  prepared network, before the existing capacities are added, so every foresight and
  every mga run inherits it; `modify_brownfield` runs between the brownfield step and
  the solve and carries what is defined against the existing fleet: the coal and nuclear
  bans, the must-run, the old boiler profiles, the retrofit, the NEP offshore forcing,
  `scale_capacity` and the transmission hand-over of the previous horizon.
  `modify_prenetwork.py` keeps every function so that the file stays close to upstream,
  `modify_brownfield.py` imports the ones it runs, and `prepared_network` in
  `rules/common.smk` is where the variants come together, `..._modified.nc`.
- The perfect chain enters `prepare_perfect_foresight` from the brownfield of its base
  year alone, and `modify_perfect` writes the fleet half against the periods of the
  pathway it returns, `..._brownfield_all_years_final.nc`: the coal and nuclear bans
  as lifetimes, which `get_active_assets` reads per period, from the same
  `coal_generation_ban` and `nuclear_generation_ban` as the myopic chain. The shared
  `existing_capacities.phase_outs` of `prepare_perfect_foresight` does the same and
  stays empty here, so that a ban year is written once. The rest of the fleet half does
  not reach the pathway yet: the must-run wants a time series over the period it
  belongs to, and the old boiler profiles, the retrofit, the NEP offshore forcing,
  `scale_capacity` and the transmission hand-over are myopic-only.
- `unravel_carbonaceous_fuels` and `unravel_gasbus` stand down under
  `sector.regionalise_eu_buses`, since the regionalisation gives every country the
  commodity chain they build for Germany. The split of renewable off fossil oil and gas
  they add on top is then absent, so the efuel export ban, the efuel term of pypsa-de's
  national CO2 budget and the h2 derivate import ceiling have nothing to read.
- Germany carries one CO2 budget. Under `co2_constraint: regional` the thesis writes
  one row per country, `co2_limit-{country}`, with `-{year}` per period under perfect
  foresight, see `add_national_co2_limits`, and pypsa-de's `add_national_co2_budgets`
  moves the right-hand side of Germany's to the KSG path rather than adding a row of
  its own. It refuses a run without that row. The row-building code after its `raise`
  is kept on purpose, for a low diff to upstream and as a fallback.

## Environment

Run Python scripts and test Snakemake workflows through the pixi environment:
`pixi run --frozen -e dev python ...`
`pixi run --frozen -e dev snakemake ...`
Never use `--forceall` or `-F` on snakemake runs.

## Running the workflow

`snakemake -n` and unit tests are fine to run on your own.
Before running small `config/test/*.yaml` cases, make sure to reduce the number of networks to a necessary minimum.

## Style

Keep comments and docstrings minimal; prefer readable, self-explanatory code. 
Match the surrounding PyPSA-Eur conventions.
Use ruff for formatting.

Prefer the highest-level API that does the job: look for existing helpers in
PyPSA-Eur first, then PyPSA, then linopy; drop to xarray only as a last resort
(allowed, just not the default).
Consult the docs of these libraries when working on an issue.

## Commits

You shall not commit.

After atomic edits cycle back to the person for the commit.
Remind them that they are taking [full responsibility for the contribution](https://docs.kernel.org/process/coding-assistants.html#signed-off-by-and-developer-certificate-of-origin).
Then, suggest a short commit message in the style of [conventional commits](https://www.conventionalcommits.org).
End the message with an attribution trailer in the [kernel format](https://docs.kernel.org/process/coding-assistants.html#attribution):
`Assisted-by: Claude:<model-version>`, e.g. `Assisted-by: Claude:claude-sonnet-5`.
Use whichever model generated the changes; do not use `Co-Authored-By`.
