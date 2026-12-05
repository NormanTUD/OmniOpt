# OmniOpt AUTO optimizer and meta runs

This document explains the new AUTO optimizer, the meta-run runner, the
publication statistics, the GUI page and the local and HPC activation steps.

## What is new

- `--model AUTO` measures finished trials, classifies the problem and chooses
  the next optimizer model for each batch. Every choice is written to
  `.tools/decision.csv`, `.tools/decision.jsonl` and `.tools/metrics.jsonl`.
- `.tools/auto_optimizer_defaults.json` is the central place for thresholds,
  model preferences and selection defaults. The command line and the GUI read
  the same file.
- Every AUTO run writes `auto_optimizer_meta.json` into its run folder and adds
  one line to `.tools/meta_runs.jsonl`.
- `omniopt_auto_meta` starts a meta run. A meta run executes many normal
  OmniOpt runs, for example several AUTO settings across several seeds, and
  collects the results in one index.
- Meta runs write `meta_run_stats.json` and `meta_run_stats.csv` with count,
  mean, median, standard deviation, standard error, 95 percent confidence
  interval, minimum, maximum, best value, success rate and paired improvement
  against a baseline setting.
- The GUI page `.gui/auto_optimizer.php` shows the meta runs, their statistics,
  the individual runs, the selected model and the explanation for every choice.

## Files you will use

| File | Purpose |
| --- | --- |
| `omniopt` | Main OmniOpt script. Use it for normal runs and for `--model AUTO`. |
| `omniopt_auto_meta` | Main meta-run script. Start here for configuration comparisons. |
| `.auto_meta.py` | Implementation of the meta-run runner and statistics. |
| `.auto_optimizer.py` | AUTO metrics, classification, model ranking and manifests. |
| `.tools/auto_optimizer_defaults.json` | Editable AUTO defaults and thresholds. |
| `.tools/meta_runs.jsonl` | Shared index of normal AUTO runs and meta-run instances. |
| `.tools/meta_run_stats.json` | Shared statistics that the GUI reads. |
| `.gui/auto_optimizer.php` | GUI page for AUTO runs and meta-run statistics. |
| `.tests/test_auto_optimizer_meta_stats` | Fast statistics and index tests. |
| `.tests/test_auto_optimizer_meta_fake` | Full orchestration test with a small fake optimizer. |
| `.tests/test_auto_optimizer_meta_ci` | Minimal CI test with two real OmniOpt instances. |

## Activate locally

Start with a normal AUTO run:

```bash
./omniopt \
  --experiment_name auto_local \
  --run_mode local \
  --model AUTO \
  --max_eval 20 \
  --num_random_steps 4 \
  --num_parallel_jobs 1 \
  --mem_gb 2 \
  --time 10 \
  --parameter x range -2 2 float \
  --parameter y range -2 2 float \
  --run_program "$(printf 'python3 -c "print(\\"RESULT:\\", %(x) ** 2 + %(y) ** 2)"' | base64 -w0)" \
  --result_names RESULT=min
```

The separate AUTO files appear under `.tools/`. The run folder contains
`auto_optimizer_meta.json`. Open the GUI page and check that the run is listed:

```bash
./.gui/start_apache_if_needed
```

Then open `auto_optimizer.php` in the GUI.

If you want to edit the AUTO behaviour, change
`.tools/auto_optimizer_defaults.json` before the run. The most important keys
are `selection.min_observations_for_dynamic`,
`selection.hysteresis_margin`, `selection.performance_bonus` and the
`thresholds` section. The GUI and the command line both use this file.

## Activate on HPC

Use the same script and add the Slurm flags. The meta runner forwards these
flags to each individual OmniOpt run:

```bash
./omniopt_auto_meta \
  --config .tools/auto_optimizer_meta_example.json \
  --run-mode slurm \
  --partition alpha \
  --gpus 1 \
  --mem-gb 16 \
  --time 02:00:00 \
  --worker-timeout 7200 \
  --seeds 1,2,3
```

A normal HPC AUTO run uses the same pattern:

```bash
./omniopt \
  --experiment_name auto_hpc \
  --run_mode slurm \
  --partition alpha \
  --gpus 1 \
  --mem_gb 16 \
  --time 02:00:00 \
  --model AUTO \
  --max_eval 100 \
  --num_random_steps 10 \
  --num_parallel_jobs 4 \
  --parameter x range 0 1 float \
  --run_program BASE64_PROGRAM \
  --result_names RESULT=min
```

All individual meta runs are listed in `.tools/meta_runs.jsonl`, so the GUI
page can show the complete comparison after the HPC job finished.

## Run a meta run

The shortest local form uses command line arguments only. The next example runs
one case and two settings across two seeds, so four individual OmniOpt runs:

```bash
./omniopt_auto_meta \
  --meta-run-name local_compare \
  --run-mode local \
  --seeds 1,2 \
  --max-eval 8 \
  --num-random-steps 2 \
  --num-parallel-jobs 1 \
  --model AUTO \
  --parameter x range -2 2 float \
  --parameter y range -2 2 float \
  --run-program BASE64_PROGRAM \
  --result-name RESULT=min \
  --extra-arg --auto_optimizer_min_observations=1
```

For a real comparison, use a JSON config. The config supports many cases, many
settings and many seeds:

```json
{
  "meta_run_name": "auto_setting_search",
  "model": "AUTO",
  "seeds": [1, 2, 3],
  "max_eval": 20,
  "num_random_steps": 4,
  "num_parallel_jobs": 2,
  "baseline_setting": "default",
  "base_args": ["--run_mode", "local", "--mem_gb", "2", "--time", "10", "--no_sleep"],
  "cases": [
    {
      "id": "sphere",
      "description": "Simple convex problem",
      "parameters": [["x", "range", "-2", "2", "float"], ["y", "range", "-2", "2", "float"]],
      "run_program": "python3 my_problem.py --x %(x) --y %(y)",
      "result_names": ["RESULT=min"]
    },
    {
      "id": "noisy",
      "description": "Noisy one dimensional problem",
      "parameters": [["x", "range", "-5", "5", "float"]],
      "run_program": "python3 my_noisy_problem.py --x %(x)",
      "result_names": ["RESULT=min"]
    }
  ],
  "settings": [
    {
      "id": "default",
      "description": "Central defaults",
      "extra_args": []
    },
    {
      "id": "fast_switch",
      "description": "Switch earlier to the measured best model",
      "extra_args": ["--auto_optimizer_min_observations", "1", "--auto_optimizer_hysteresis_margin", "0"]
    },
    {
      "id": "explore_more",
      "description": "Prefer exploration for longer",
      "extra_args": ["--auto_optimizer_exploration_jitter", "0.1"]
    }
  ]
}
```

The `run_program` in the config is a plain shell command. The meta runner
encodes it for OmniOpt automatically. Use `run_program_b64` if you already have
the encoded form.

Start it with:

```bash
./omniopt_auto_meta --config .tools/auto_optimizer_meta_example.json
```

The meta runner prints every individual command, its run folder and a final
success count. It returns zero only when every individual run succeeded.

## Publication statistics

Each meta run creates:

- `manifest.json` with every command, seed, run folder, exit code and best
  value.
- `meta_run_stats.json` with per case and per setting statistics.
- `meta_run_stats.csv` for spreadsheets, R, Python or LaTeX.
- `.tools/meta_run_stats.json`, the shared copy for the GUI.

The statistics contain:

- `count`: successful seeds with a finite result.
- `mean`, `median`, `std`, `stderr` and `ci95`.
- `min`, `max` and `best`, respecting `min` or `max` for each result.
- `success_count`, `total` and `success_rate`.
- `baseline_mean`, `improvement`, `improvement_ci95` and
  `relative_improvement_pct` against the baseline setting, paired by seed.

A positive `improvement` means the setting is better than the baseline. The
value is already flipped for `min` results, so positive is always better.

The GUI page shows the same values. It uses only the safe tools path helper,
escapes every text value, validates the JSON and limits the number of rendered
rows and the file size.

## Tests

Run the new fast tests locally:

```bash
python3 .tests/main --only=auto_optimizer_meta_stats,auto_optimizer_meta_fake
```

Run the minimal CI test with two real OmniOpt instances:

```bash
python3 .tests/main --only=auto_optimizer_meta_ci
```

That test is tagged `env:ci`, so it is skipped outside CI. It runs two seeds,
one fixed SOBOL step and one AUTO driven step per run. The worker only prints a
deterministic pseudo random value. The test reads the recorded values, recomputes
the expected value from the used `x` parameter and compares both values.

Run the complete AUTO group:

```bash
python3 .tests/main --only=suite:auto_optimizer
```

## Requirements and troubleshooting

`.tests/main` installs the requirements from `requirements.txt` into the managed
virtual environment. If the installation is skipped on purpose, use
`DONT_INSTALL_MODULES=1` after installing the test tools manually.

If the meta runner cannot find OmniOpt, pass an explicit path:

```bash
./omniopt_auto_meta --omniopt-cmd /path/to/omniopt --config my_meta.json
```

If the GUI shows no statistics, check that `.tools/meta_run_stats.json` exists
and that the web server user can read it. The page also shows a hint when no
meta run has been started yet.

The Ax based runtime tests need a platform with an available `torch` wheel. On
Alpine with musl, PyPI currently has no compatible wheel, so the full AUTO
runtime test cannot start there. Use a glibc CI or HPC host for that check.

## Minimal CI behaviour

The CI test is deliberately small:

1. It starts `omniopt_auto_meta` with two seeds and one setting.
2. Each of the two OmniOpt runs uses one fixed SOBOL step and one AUTO step.
3. The worker prints one deterministic random value for the sampled `x`.
4. The test compares every recorded best value with the expected value.
5. It checks the shared index, the statistics JSON and the GUI statistics file.

That keeps CI fast while still testing the real command line, the AUTO decision
path, the meta index and the publication statistics.
