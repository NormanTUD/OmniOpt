# <img class='emoji_nav' src='emojis/tree.svg' /> Multi-run optimizer: let OmniOpt tune OmniOpt

<!-- Run many OmniOpt runs, compare their settings and nest the same idea again -->

<!-- Category: Models -->

<div id="toc"></div>

The multi-run optimizer is the general feature where one OmniOpt run starts other OmniOpt runs and optimizes their settings. It is separate from AUTO, but the two features work together.

- AUTO is a single-run decision. One OmniOpt run measures its problem and picks the next optimizer model.
- A multi-run experiment starts many OmniOpt runs. It can compare AUTO settings, compare other models, or optimize any OmniOpt flag that you expose as a parameter.
- AUTO can be one of the decisions inside a multi-run experiment. A multi-run experiment can also tune AUTO itself.

Do not mix the two commands in your head. Use AUTO when you want one run to adapt itself. Use multi-run when you want evidence across many runs or want to optimize the settings of OmniOpt.

## Wrap a normal job as a GUI meta-job

The GUI has a separate **Wrap as meta-job** button. It does not use the problem catalog and it is independent of `.tools/create_meta_optimizer`.

1. Define the normal inner job in the GUI exactly as usual.
2. Press **Wrap as meta-job**.
3. Change the inner-job values you care about. The meta-job table only lists parameters that differ from their defaults. Choice fields become multi-select boxes so you can tune over a subset. The inner seed stays fixed, and install-only fields are not tunable.
4. Copy the generated command. It is the normal install-and-run command (`curl .../install_omniax.sh ... | bash -l -s -- "<base64>" --installation_method=...`), not a local Python snippet. The command is compact because it fetches the runner from `meta_job_runner.php` or uses the installed `.tools/omniopt_param_meta`; it does not embed the whole runner source. You can still download the JSON for inspection.

The outer OmniOpt run searches over the selected changed OmniOpt parameters. Every outer trial starts one normal inner OmniOpt run with those values, reads the inner result, and returns one `SCORE` to the outer run. The inner trials use the same fixed seed by default, so they share the first Sobol / random points. If **Live share** is enabled, the outer meta-job gets `--live_share` and the inner trials are stripped of share flags.

The inner job stays visible and editable inside the blue frame. The outer frame only adds the meta parameters that control how OmniOpt runs the normal job.

If **Live share** is enabled, only the outer meta-job starts a share. The inner
trials never start their own shares. The outer run is a normal OmniOpt run, so
all normal result tabs, plots and live updates keep working. In addition, the
share page gets a **Meta optimizer** group with:

- **Meta optimizer**: best inner trial, outer seed runs, parameters and scores.
- **Meta trials**: the complete trial table as CSV with tuned OmniOpt
  parameters, inner best results and runtimes.

The runner writes `meta_optimizer_meta.json`, `meta_job_summary.json`,
`meta_trials.csv` and incremental `meta_trials/trial_*.json` files into the
outer run folder. These are normal share files, so live-share and the normal
export/download workflow include them automatically.

## Generate a safe multi-run from the catalog

The catalog at `.tools/meta_optimizer_catalog.json` maps problem groups to the AUTO groups they exercise, their synthetic and real dataset options, their run programs and their safe size tiers. The generator reads that catalog and writes everything into `runs/meta_optimizer/<name>` by default, so the repository root stays clean.

List the catalog first:

```bash
.tools/create_meta_optimizer --list
```

Generate a tiny local experiment for two problem groups:

```bash
.tools/create_meta_optimizer \
    --name first_multi_run \
    --problems math,math_max,multi_objective \
    --size tiny
```

The generator uses five PRNG seeds by default. Use `--seeds 1,2,3` for exact seeds, `--seed-count 8` for a different PRNG count, or `--seed-prng 42` for reproducible generated seeds. Use `--seed-count 1` for a quick smoke test. It starts the run immediately after writing the files. Add `--no-run` when you only want to inspect them. The generated folder contains:

- `meta_optimizer_config.json` with the selected problems, meta parameters, safe budget, detected hardware and warnings.
- `auto_training_meta.json` with one explicit benchmark setting per auto-selectable optimizer class and the selected min, max and multi-objective cases.
- `run.sh` with the exact commands for this machine.
- `manifest.json` with the generated file list and warnings.

Inspect the plan without writing anything:

```bash
.tools/create_meta_optimizer \
    --name first_multi_run \
    --problems math,neural_network \
    --size tiny \
    --dry-run
```

The generator detects CPU count, RAM, GPUs and Slurm. It warns when a size asks for more parallel jobs or memory than the machine should give, but it does not silently start a dangerous run. Use `--size tiny` or `--size small` on an old laptop. Use `--size medium`, `--size large` or `--hpc` only when you have the matching hardware or Slurm.

The problem groups have a synthetic variant that works offline. The catalog also lists free real datasets for later runs, for example `mnist`, `fashion_mnist`, `cifar10`, `iris`, `wine` and small language model text. Real datasets are opt-in; the first synthetic run must stay cheap.

The generated training phase measures all auto-selectable models on every selected case and seed. Its measured scores are written to `.tools/auto_optimizer_learning.json`, together with the best model per AUTO group and the source meta run. AUTO loads this file next to `.tools/auto_optimizer_defaults.json`, so later single runs use measured evidence instead of only hand-written defaults.

Training uses exact shared SOBOL points by default: every optimizer gets the same seed and the same SOBOL phase, so all runs start from identical points without loading fragile Ax continuation state. `FACTORIAL` and `RANDOMFOREST` are kept out of automatic model selection; explicit use is still possible. `--profile quick` uses one seed per case, `--profile full` uses five; both remain overridable with `--seeds`. `--score-mode final` compares the best final result, `--score-mode best_so_far` compares convergence speed, and `--score-mode both` combines them. Incompatible model/case combinations are skipped and logged instead of aborting the run.

## Compare OmniOpt settings across cases and seeds

`omniopt_auto_meta` is the first available multi-run entry point. It runs a matrix of cases, settings and seeds, then writes paired statistics.

Start with the shipped example:

```bash
./omniopt_auto_meta \
    --config .tools/auto_optimizer_meta_example.json \
    --seeds 1,2,3 \
    --output-dir runs/multi_run_demo
```

The config has three layers:

- `cases` describe the problem, its parameters and its run program.
- `settings` describe the OmniOpt variants that should be compared.
- `base_args` contain flags that every run needs, such as `--run_mode local` or a short `--time`.

Inspect the generated commands without running them:

```bash
./omniopt_auto_meta \
    --config .tools/auto_optimizer_meta_example.json \
    --seeds 1,2 \
    --dry-run
```

The result files are written into the output folder and into the shared index:

- `.tools/meta_runs.jsonl` is the shared index of all multi-runs.
- `.tools/meta_run_stats.json` has the statistics used by the GUI.
- `.tools/auto_optimizer_learning.json` has the measured curves, problem features, difficulty classes, stage scores and model rankings that AUTO uses.
- Every run folder has its own manifest and normal OmniOpt results.

Open **AUTO learning** in the GUI to see the class cards, difficulty table, stage winners, locally rendered MathJax formulas, best-so-far sparklines and example images, texts, datasets or model summaries. The selection-score formula appears once at the top; each problem formula describes the actual objective, data and model family. Real AUTO runs append their measurements to the same learning file automatically; runs with fixed non-AUTO models are not changed.

The important statistics are `mean`, `median`, `std`, `ci95`, `best`, `success_rate` and the paired improvement against `baseline_setting`. A single best value is not evidence. Use several seeds and compare the confidence interval.

## Tune AUTO itself as one multi-run case

AUTO self tuning is the special case where the multi-run optimizer searches AUTO parameters. The nested wrapper builds an outer OmniOpt run whose worker starts one inner OmniOpt run per candidate.

Run the fast self-check first:

```bash
python3 .tests/test_auto_optimizer_hpc_metrics --self-check
```

Then start a small local experiment:

```bash
python3 .tests/test_auto_optimizer_hpc_metrics \
    --run-mode local \
    --max-eval 6 \
    --num-random-steps 2 \
    --inner-max-eval 6 \
    --inner-random-steps 2 \
    --num-parallel-jobs 1 \
    --output-dir runs/multi_run_auto_demo \
    --verbose
```

Use `--dry-run` to print the outer command. Use `--keep-inner-runs` to keep the inner run folders. The wrapper writes a summary, a parameter table and one sidecar file per inner run.

This wrapper is the first multi-run layer. Its parameter set is deliberately small so it stays easy to test. The general multi-run catalog and generator will extend the same pattern to all problem groups and all exposed OmniOpt flags.

## Run the same multi-run on Slurm

Never assume one fixed site. Set your site values with flags or environment variables. Use `--run-mode auto` to pick Slurm only when `sbatch` exists, or select it explicitly.

```bash
export OMNIOPT_HPC_PARTITION="your_partition"
export OMNIOPT_HPC_GPUS="1"
export OMNIOPT_HPC_MEM_GB="16"
export OMNIOPT_HPC_TIME="02:00:00"
export OMNIOPT_HPC_PARALLEL_JOBS="4"
export OMNIOPT_HPC_WORKER_TIMEOUT="7200"

python3 .tests/test_auto_optimizer_hpc_metrics \
    --run-mode slurm \
    --max-eval 16 \
    --inner-max-eval 8 \
    --output-dir runs/multi_run_slurm_demo \
    --outer-extra-arg=--account=your_account
```

Add site flags with `--outer-extra-arg` or `--inner-extra-arg`. Typical examples are `--account`, `--qos`, `--constraint` and `--reservation`. If no `sbatch` exists, the wrapper reports a clear error instead of quietly starting a local run.

## Use a custom Python or sympy rule

A multi-run worker is just a program that prints a score. You can write your own program and use `sympy` or any Python rule to derive inner settings.

```bash
cat > /tmp/multi_run_rule.py <<'PY'
#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path

import sympy as sp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-observations", type=int, required=True)
    parser.add_argument("--performance-bonus", type=float, required=True)
    parser.add_argument("--hysteresis-margin", type=float, required=True)
    parser.add_argument("--exploration-jitter", type=float, required=True)
    args = parser.parse_args()

    repo = Path.cwd()
    inner_max_eval = max(2, int(sp.ceiling(2 + sp.sqrt(args.min_observations))))
    inner_random_steps = max(1, int(sp.ceiling(inner_max_eval / 3)))
    command = [
        sys.executable,
        str(repo / ".tests" / "auto_optimizer_hpc_score"),
        "--min-observations", str(args.min_observations),
        "--performance-bonus", str(args.performance_bonus),
        "--hysteresis-margin", str(args.hysteresis_margin),
        "--exploration-jitter", str(args.exploration_jitter),
        "--inner-max-eval", str(inner_max_eval),
        "--inner-random-steps", str(inner_random_steps),
        "--inner-timeout", "600",
        "--inner-run-root", str(repo / "runs" / "rule_inner"),
        "--metrics-dir", str(repo / "runs" / "rule_metrics"),
    ]
    process = subprocess.run(command, cwd=repo, capture_output=True, text=True, check=False)
    sys.stdout.write(process.stdout)
    sys.stderr.write(process.stderr)
    return process.returncode


if __name__ == "__main__":
    sys.exit(main())
PY
```

Then use the rule as a normal outer run program:

```bash
./omniopt \
    --experiment_name=multi_run_rule_demo \
    --run_mode=local \
    --model=AUTO \
    --max_eval=8 \
    --num_random_steps=2 \
    --num_parallel_jobs=1 \
    --mem_gb=2 \
    --time=00:20:00 \
    --worker_timeout=1200 \
    --no_sleep \
    --result_names SCORE=min \
    --run_program="python3 /tmp/multi_run_rule.py --min-observations %(min_observations) --performance-bonus %(performance_bonus) --hysteresis-margin %(hysteresis_margin) --exploration-jitter %(exploration_jitter)" \
    --parameter min_observations range 1 8 int \
    --parameter performance_bonus range 0 1 float \
    --parameter hysteresis_margin range 0 0.2 float \
    --parameter exploration_jitter range 0 0.2 float
```

Keep the final `SCORE: <number>` line on stdout. That is the value the outer multi-run minimizes.

## Inspect multi-run results in the GUI

The AUTO page in the GUI shows the shared multi-run statistics and the individual runs. It also reloads when a live snapshot changes. The share page has an AUTO tab for runs that contain `auto_optimizer_meta.json`. That tab now shows the model class, the full model ranking, the measurements, the decision history, the measured learning source and the plain English reasons, so a colleague can reconstruct why AUTO changed its model.

The next layer adds a dedicated multi-run view with problem groups, rankings, parameter influence, quality versus cost, convergence and heat maps. The data for it already comes from the same JSON and CSV files, so no separate result format is needed.

## Check before you scale

Start small and only then add more seeds, cases or cluster workers:

1. Run `python3 .tests/test_auto_optimizer_hpc_metrics --self-check`.
2. Run `./omniopt_auto_meta --dry-run` for one case and one seed.
3. Run locally with one worker.
4. Add seeds before you add parallel workers.
5. Add Slurm only after the local run is clean.

Warnings about memory or time are not decoration. A multi-run starts many child runs. If the parent, the children and their result files all compete for memory, the machine can stall. Keep `--num_parallel_jobs` below the number of cores you can spare, and keep the child run memory lower than the parent memory.

## Keep it reproducible

Store the config, the seed list, the generated command and the OmniOpt version with the results. Both multi-run entry points write the command and a manifest into the run folder. Use relative paths in configuration files so the same experiment works in another checkout or on a cluster.
