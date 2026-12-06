# <img class='emoji_nav' src='emojis/robot.svg' /> AUTO optimizer and meta runs: a practical walkthrough

<!-- Use OmniOpt2 to tune its own optimizer settings, compare runs and share the evidence -->

<!-- Category: Models -->

<div id="toc"></div>

This tutorial is for users who want to stop guessing which optimizer settings fit a problem. You will start with one normal AUTO run, read its decision files, compare many settings with a meta run, tune AUTO itself on local machines or HPC, and turn your own Python or `sympy` rule into the thing that is optimized.

Run every command from the root of your OmniOpt checkout. All paths in the examples are relative on purpose. Nothing here depends on one user name, one home folder or one cluster.

## Start with one small AUTO run

Use `--model AUTO` for the first run. AUTO starts with the fixed SOBOL phase, measures the search space from the completed trials, and then selects the next algorithm. The following command is small enough for a laptop.

```bash
./omniopt \
    --experiment_name=auto_demo \
    --run_mode=local \
    --model=AUTO \
    --max_eval=24 \
    --num_random_steps=4 \
    --num_parallel_jobs=1 \
    --mem_gb=2 \
    --time=00:10:00 \
    --worker_timeout=300 \
    --no_sleep \
    --result_names RESULT=min \
    --run_program="python3 .tests/optimization_example --int_param=%(int_param) --float_param=%(float_param) --choice_param=%(choice_param) --int_param_two=%(int_param_two) --nr_results=1" \
    --parameter int_param range -100 100 int \
    --parameter float_param range -100 100 float \
    --parameter choice_param choice 1,2,4,8,16 \
    --parameter int_param_two range -100 100 int
```

If `AUTO` is not available in your checkout, update the checkout first. Every other OmniOpt model keeps working exactly as before.

## Read what AUTO decided

Open the newest run folder and the shared tools folder. The run folder contains the normal OmniOpt outputs. The `.tools` folder contains the explanation of the optimizer choices.

```bash
latest=$(ls -dt runs/auto_demo/* | head -1)
printf 'run: %s\n' "$latest"
printf 'decisions: %s\n' ".tools/decision.csv"
printf 'metrics:   %s\n' ".tools/metrics.jsonl"
printf 'manifest:  %s\n' "$latest/auto_optimizer_meta.json"
```

Use the files like this:

- `results.csv` shows every trial, its parameters, its result and its status.
- `.tools/decision.csv` shows which model AUTO selected for a batch and why.
- `.tools/metrics.jsonl` contains the measured features, for example dimension, noise, roughness, coverage and runtime.
- `auto_optimizer_meta.json` contains the portable summary that the GUI and the share page can display.

Read the latest decision in a compact form with Python:

```bash
python3 - <<'PY'
import csv
from pathlib import Path
rows = list(csv.DictReader(Path(".tools/decision.csv").open()))
for row in rows[-3:]:
    print(row.get("batch_index"), row.get("selected_model"), row.get("explanation"))
PY
```

If the explanation does not match your intuition, change the thresholds in `.tools/auto_optimizer_defaults.json` or override the matching `--auto_optimizer_*` flag. The GUI exposes the same settings in its advanced options.

## Compare many AUTO settings with a meta run

A meta run executes many normal AUTO runs with different settings and seeds. It then writes paired statistics, so you can see whether a setting is better than the baseline instead of trusting one lucky run.

Start from the shipped example config:

```bash
./omniopt_auto_meta \
    --config .tools/auto_optimizer_meta_example.json \
    --seeds 1,2,3 \
    --output-dir runs/auto_meta_demo
```

The config has three parts:

- `cases` describe the problem and its run program.
- `settings` describe the AUTO variants that should be compared.
- `base_args` contain flags that every run needs, such as `--run_mode local` or a short `--time`.

Make your own minimal config by copying this file, then edit only the run program and the parameter list:

```bash
cat > /tmp/my_auto_meta.json <<'JSON'
{
  "meta_run_name": "my_first_meta_run",
  "model": "AUTO",
  "seeds": [1, 2],
  "max_eval": 12,
  "num_random_steps": 3,
  "num_parallel_jobs": 1,
  "baseline_setting": "default",
  "base_args": ["--run_mode", "local", "--mem_gb", "2", "--time", "00:10:00", "--no_sleep"],
  "cases": [
    {
      "id": "my_case",
      "parameters": [
        ["x", "range", "-5", "5", "float"],
        ["y", "range", "-5", "5", "float"]
      ],
      "run_program": "python3 -c 'import math,sys; x=float(sys.argv[1]); y=float(sys.argv[2]); print(\"RESULT: \" + str(math.sin(x) + math.cos(y)))' %(x) %(y)",
      "result_names": ["RESULT=min"]
    }
  ],
  "settings": [
    {"id": "default", "extra_args": []},
    {"id": "early_switch", "extra_args": ["--auto_optimizer_min_observations", "1", "--auto_optimizer_hysteresis_margin", "0"]},
    {"id": "explore_more", "extra_args": ["--auto_optimizer_exploration_jitter", "0.1"]}
  ]
}
JSON

./omniopt_auto_meta --config /tmp/my_auto_meta.json --output-dir runs/my_first_meta_run
```

Open `.tools/meta_run_stats.json` for the full statistics. The important fields are `mean`, `median`, `std`, `ci95`, `best`, `success_rate` and the paired improvement against `baseline_setting`. Use `--dry-run` if you only want to inspect the generated commands.

## Tune AUTO itself with the nested metrics wrapper

The nested wrapper puts one OmniOpt run around the normal AUTO run. The outer run samples AUTO parameters, calls a worker for every candidate, and minimizes the measured inner score. This is the practical way to tune AUTO on a local machine or a cluster.

Run the fast self-check first:

```bash
python3 .tests/test_auto_optimizer_hpc_metrics --self-check
```

Then run a small local experiment:

```bash
python3 .tests/test_auto_optimizer_hpc_metrics \
    --run-mode local \
    --max-eval 6 \
    --num-random-steps 2 \
    --inner-max-eval 6 \
    --inner-random-steps 2 \
    --num-parallel-jobs 1 \
    --output-dir runs/auto_hpc_demo \
    --verbose
```

Use `--dry-run` to print the outer command without starting it. Use `--keep-inner-runs` when you want to inspect every inner run folder after the experiment.

The wrapper writes three useful outputs:

- `summary.json` for the outer run and the selected parameters.
- `parameter_table.csv` for a quick comparison of all candidates.
- `metrics/` with one sidecar file per inner run, including the inner score and the tails of the inner output.

## Run the same experiment on Slurm

The wrapper never assumes a partition name. Set the values for your site with flags or environment variables. When `sbatch` is available, `--run-mode auto` selects Slurm. You can also select it explicitly.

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
    --output-dir runs/auto_slurm_demo \
    --outer-extra-arg=--account=your_account
```

Add your site flags with `--outer-extra-arg` or `--inner-extra-arg`. Typical examples are `--account`, `--qos`, `--constraint` and `--reservation`. If no `sbatch` exists, the wrapper reports a clear error instead of silently starting a local run.

Use the same environment variables in a batch script. Keep `OMNIOPT_CALL` if your cluster needs a different command to start OmniOpt.

## Turn a Python or sympy rule into the optimized program

You are not limited to the shipped worker. Any program that prints a result can be the outer run program. The following script uses `sympy` to derive inner settings from the sampled meta parameters, then calls the worker and forwards its score.

Create the rule script:

```bash
cat > /tmp/omniopt_meta_rule.py <<'PY'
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

Now use the script as a normal outer run program:

```bash
./omniopt \
    --experiment_name=auto_rule_demo \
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
    --run_program="python3 /tmp/omniopt_meta_rule.py --min-observations %(min_observations) --performance-bonus %(performance_bonus) --hysteresis-margin %(hysteresis_margin) --exploration-jitter %(exploration_jitter)" \
    --parameter min_observations range 1 8 int \
    --parameter performance_bonus range 0 1 float \
    --parameter hysteresis_margin range 0 0.2 float \
    --parameter exploration_jitter range 0 0.2 float
```

This pattern is intentionally simple. Replace the `sympy` lines with your own rule, read a CSV or a database, or call a different worker. Keep the final `SCORE: <number>` line on stdout, because that is what the outer OmniOpt run minimizes.

The GUI formula field does the same kind of rule work for mathematical objectives. Use `--formula` when your objective is an equation, and use a small Python script when the rule must generate commands or read files.

## Inspect AUTO runs in the GUI

Start the GUI in the usual way, then open the AUTO entry in the navigation. The page shows:

- the central defaults file and the decision log,
- meta-run statistics for all cases and settings,
- the individual AUTO runs with their model, problem group, trial count and explanation,
- live statistics that refresh while a meta run or the HPC wrapper is active.

The page prints repository-relative paths only. It must work in every checkout and on every cluster account. If you see an absolute path in the AUTO page, treat it as a bug and report it.

The share page has an AUTO tab. It reads `auto_optimizer_meta.json` from a run and shows the suspected data type, the selected model and the reasons. Use it when you send a run to a colleague.

## Share an AUTO run

Create a share from a normal run folder:

```bash
./omniopt_share runs/auto_demo/0 --update --force --username=your_name --no_color
```

The share bundle keeps the AUTO manifest. The receiver can open the AUTO tab and see why a model was selected without re-running anything.

## Fix the usual problems

Use these checks in order:

1. Run `./omniopt --help` and confirm that `--model AUTO` exists.
2. Set `OMNIOPT_IMPORT_TRACEBACK=1` when an import fails. The full traceback is better than a short message.
3. Run `CI=1 python3 .tests/main --only=auto_optimizer_runtime` on the machine where the real dependencies are installed.
4. Run `python3 .tests/test_auto_optimizer_hpc_metrics --self-check` before debugging a cluster run.
5. Run with `--run-mode local` first. A local failure is easier to read than a failed batch job.
6. Check `--result_names` and your program output. OmniOpt reads results from stdout, so print a line such as `RESULT: 1.23` or `SCORE: 4.5`.
7. Remove `--partition` or the partition environment variable when your site has no partition. The wrapper omits the flag when it is empty.

If the virtual environment message appears, do not delete the environment immediately. Set `OMNIOPT_IMPORT_TRACEBACK=1` and read the real error first. A missing module and a loader problem look similar in the short message but need different fixes.

## Keep the experiment reproducible

Store the config file, the seed list, the OmniOpt version and the generated command with the results. The meta runner already writes the command and the manifest into every run folder. Add your own notes to the config description field.

For a portable setup, prefer flags and environment variables over site-specific defaults:

- `OMNIOPT_CALL` selects the OmniOpt command.
- `OMNIOPT_META_WORKER_PYTHON` and `OMNIOPT_META_INNER_PYTHON` select Python interpreters.
- `OMNIOPT_HPC_PARTITION` or `SLURM_PARTITION` select the partition.
- `OMNIOPT_HPC_GPUS`, `OMNIOPT_HPC_MEM_GB`, `OMNIOPT_HPC_TIME` and `OMNIOPT_HPC_WORKER_TIMEOUT` set resources.
- `OMNIOPT_HPC_PARALLEL_JOBS` sets the outer parallelism.

The same experiment should run on a laptop and on a cluster after those values change. If it does not, the remaining difference is a bug, not a requirement.
