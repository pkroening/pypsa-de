<!--
SPDX-FileCopyrightText: Peter Kröning

SPDX-License-Identifier: CC-BY-4.0
-->

This is the main repository for my master's thesis with the title "Informing Decision Makers about Near-Cost-Optimal Transition Pathways of the German Energy System".

Your main task here is to aid me with coding.

## Repository context

This is a fork of PyPSA-Eur.
I work on the `thesis` branch; `master` tracks upstream and is merged in periodically.
We will not merge `thesis` into `master`.

Keep changes to upstream Python scripts small and localized.
Adapting existing rules of postprocessing and collection to the mga run is desired.


The thesis adds a `{mga}` wildcard (empty for the cost-optimal run,
`_{min,max}-{alternative_objective}_{slack}` otherwise) that is threaded through the
myopic solve and all postprocessing.

New, thesis-only files:

- MGA:
  `config/myopic-mga/config.default.yaml`,
  `config/myopic-mga/config.obj.*.yaml`,
  `config/myopic-mga/config.test.yaml`,
  `scripts/_mga.py`,
  `scripts/prepare_mga.py`,
  `scripts/prepare_mga_regional.py`,
- Regionalisation of EU-wide buses:
  `scripts/_regional.py`,
  `scripts/prepare_sector_network_regional.py`,
- Feature evaluation:
  `scripts/evaluate_features.py`,
  `scripts/evaluate_constraints.py`,
  `scripts/evaluate_cost_recovery.py`,
  `scripts/make_feature_summary.py`,
- Emission accounting:
  `scripts/_carbon_flow.py`,
- Pathway plots:
  `scripts/_plot_mga.py`,
  `scripts/plot_pathways.py`,
  `scripts/plot_features.py`,
- Cluster runs:
  `profiles/claix/`

Upstream files carrying thesis modifications:

- Workflow:
  `Snakefile` (`{mga}` wildcard, `dump_config`),
  `rules/collect.smk` (`scenario_wildcards`),
  `rules/common.smk`,
  `rules/build_sector.smk` (`prepare_sector_network_regional`),
  `rules/solve_myopic.smk` (`solve_sector_network_myopic_mga`),
  `rules/postprocess.smk` (`evaluate_features`, `evaluate_constraints`,
  `evaluate_cost_recovery`, `make_feature_summary`, `plot_pathways`,
  `plot_features`),
- Network preparation and solving:
  `scripts/prepare_sector_network.py`,
  `scripts/add_existing_baseyear.py`,
  `scripts/add_brownfield.py`,
  `scripts/solve_network.py`,
- Summaries and plots:
  `scripts/make_summary.py`,
  `scripts/make_global_summary.py`,
  `scripts/make_cumulative_costs.py`,
  `scripts/plot_summary.py`,
- Configuration:
  `config/config.default.yaml`,
  `scripts/lib/validation/config/solving.py`

Everything connected with perfect foresight is not of interest for now.

## Environment

Run Python scripts and test Snakemake workflows through the pixi environment:
`pixi run --frozen -e dev python ...`
`pixi run --frozen -e dev snakemake ...`
Never use `--forceall` or `-F` on snakemake runs.

## Running the workflow

`snakemake -n` and unit tests are fine to run on your own.
Before running small `config/test/*.yaml` cases, make sure to reduce the number of networks to a necessary minimum.

## Style

Keep comments minimal; prefer readable, self-explanatory code. 
Match the surrounding PyPSA-Eur conventions.
Avoid globals at the top of the script, if possible.
Use ruff for formatting.

Prefer the highest-level API that does the job: look for existing helpers in
PyPSA-Eur first, then PyPSA, then linopy; drop to xarray only as a last resort
(allowed, just not the default).
Consult the docs of these libraries when working on an issue.

## Commits

Do not commit.
After edits, remind the person that they are taking [full responsibility for the contribution](https://docs.kernel.org/process/coding-assistants.html#signed-off-by-and-developer-certificate-of-origin).
Then, suggest a short commit message in the style of [conventional commits](https://www.conventionalcommits.org).
End the message with an attribution trailer in the [kernel format](https://docs.kernel.org/process/coding-assistants.html#attribution):
`Assisted-by: Claude:<model-version>`, e.g. `Assisted-by: Claude:claude-sonnet-5`.
Use whichever model generated the changes; do not use `Co-Authored-By`.
