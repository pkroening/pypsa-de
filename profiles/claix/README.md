<!--
SPDX-FileCopyrightText: Peter Kröning

SPDX-License-Identifier: CC-BY-4.0
-->
# Running looong workflow on CLAIX

The profile submits every rule as a Slurm job through the
[Slurm executor plugin](https://snakemake.github.io/snakemake-plugin-catalog/plugins/executor/slurm.html).
Snakemake itself, the process that submits and watches those jobs, has to live for
the whole run, which for a study of many solves means days.

## Where Snakemake runs

Run it on a login node inside `tmux`, so that it survives the SSH session:

```sh
tmux new -s study
cd $WORK/<checkout>
pixi run --frozen -e dev snakemake all --profile profiles/claix
```

Detach with `Ctrl-b d`. The session lives on the login node it was started on, so
note its hostname and reattach there with `tmux attach -t study`.

The [login-node limits](https://help.itc.rwth-aachen.de/en/service/rhr4fjjutttf/article/0a23d513f31b4cf1849986aaed475789/)
are 4 cores per user, a kill for processes with significant CPU use over 20 minutes,
and 25 % of the node's memory. Snakemake polls Slurm every ten seconds under this
profile and stays far below all three.

Snakemake as a Slurm job of its own is not the better home: the plugin warns against
it, the partition walltime caps the job at a day or less
(`r_wlm_usage -q` shows the project's limits), and the plugin has no immediate submit
that would hand the whole DAG to Slurm with dependencies.

## When Snakemake dies

All login nodes reboot on Mondays at 06:00. The reboot sends SIGTERM, on which
Snakemake stops submitting and waits for the running jobs, and then kills it. The
jobs keep running on the compute nodes and write their outputs, but Snakemake never
records them as finished, so their markers under `.snakemake/incomplete` remain and
the profile's `rerun-incomplete` would solve them again.

To pick the run up again:

```sh
squeue --me   # wait until the orphaned jobs have finished on their own
pixi run --frozen -e dev snakemake all --profile profiles/claix --ignore-incomplete
```

Restart only once no orphan runs any more, since Snakemake would otherwise submit
the same job a second time and both would write the same file. Check that each
orphan's Slurm log under `logs/slurm` ends normally. The `--ignore-incomplete` is
for that one restart.

`Ctrl-C` is different from the reboot: it cancels the running jobs.

## Slurm on CLAIX

- Only your own jobs are visible: `squeue --me`, `scontrol show job <id>`,
  `squeue --me --start` for the estimated start, `sinfo -p <partition> -N` for the
  state of the nodes.
- A new account/partition pair has to be associated once before Snakemake can
  submit to it, e.g. `sbatch -A <account> -p <partition> -t 1 --wrap hostname`.
- [Accounting](https://help.itc.rwth-aachen.de/en/service/rhr4fjjutttf/article/f37ad962ddce4790925ffc45d8a5a90f/)
  charges the larger of cores and memory as a fraction of the node, times the
  walltime actually used. `get_memory` in `rules/common.smk` rounds a request to
  whole cores of the partition, see `partitions.yaml` for the memory per core. The
  runtime requested costs nothing, but a shorter one backfills sooner.
- [Partitions](https://help.itc.rwth-aachen.de/en/service/rhr4fjjutttf/article/9108f4a6f43c40a3a168919afd36839d/):
  c23ml has two nodes, so a job there can wait a day; a full c23mm node bills the
  same per hour at half the memory and starts far sooner.
