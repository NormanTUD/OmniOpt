# <img class='emoji_nav' src='emojis/robot.svg' /> AUTO optimizer: choose the next optimizer automatically

<!-- One normal OmniOpt run where AUTO measures the problem and selects the next algorithm -->

<!-- Category: Models -->

<div id="toc"></div>

AUTO is the single-run feature that chooses the next optimizer for you. It starts with the normal fixed SOBOL phase, reads the completed trials, measures the search space and the loss surface, and then selects the next OmniOpt model for the following batch. Every choice is written down with a plain English reason.

AUTO is not the same thing as running many OmniOpt runs. Comparing many runs and tuning OmniOpt itself is the separate multi-run feature. The two features work together: a multi-run experiment can compare AUTO settings, and AUTO can be one of the decisions inside such an experiment.

## Run AUTO on a small problem

Run this from the root of the checkout. The paths are relative on purpose, so the command works in every checkout.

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

The fixed SOBOL phase is not optional. AUTO needs those first measured points before it can classify the problem. A value of `--num_random_steps=4` is a good start for a small run.

## Read the AUTO decision

A normal AUTO run writes its explanation into the run folder. Sharing that run therefore sends the decision, the measurements and the manifest automatically.

```bash
latest=$(ls -dt runs/auto_demo/* | head -1)
printf 'run: %s\n' "$latest"
printf 'decisions: %s\n' "$latest/decision.csv"
printf 'metrics:   %s\n' "$latest/metrics.jsonl"
printf 'manifest:  %s\n' "$latest/auto_optimizer_meta.json"
```

Read the last decisions with Python:

```bash
latest=$(ls -dt runs/auto_demo/* | head -1)
python3 - "$latest" <<'PY'
import csv
import sys
from pathlib import Path
rows = list(csv.DictReader((Path(sys.argv[1]) / "decision.csv").open()))
for row in rows[-3:]:
    print(row.get("batch_index"), row.get("selected_model"), row.get("explanation"))
PY
```

The important files are:

- `results.csv` for every trial and its result.
- `decision.csv` in the run folder for the selected model and the reason.
- `metrics.jsonl` in the run folder for the measured features, such as dimension, noise, roughness, coverage and runtime.
- `auto_optimizer_meta.json` for the portable summary used by the GUI and the share page.
- `.tools/auto_optimizer_learning.json` for measured model scores from developer-controlled synthetic benchmarks and training runs. Normal user runs do not modify it.

The terminal only prints a short panel when AUTO really changes the model. Every decision is still stored in the run folder, including the model class, the full ranking, the measurements, the explanation steps and the decision history. The share tab shows all of that, so a colleague can reconstruct exactly how AUTO reached its decision.

Developer runs with an explicit `--auto_optimizer_defaults_file` are different: AUTO writes `decision.csv`, `metrics.jsonl`, the aggregate `meta_runs.jsonl` and the learning data next to that configuration. This keeps benchmark runs reproducible without touching the run folder layout.

Every decision must be explainable in plain English. If the explanation does not match your intuition, adjust the matching threshold or the model score in `.tools/auto_optimizer_defaults.json`. Measured scores from `.tools/auto_optimizer_learning.json` are overlaid on top of those hand-written defaults.

## Tune the AUTO defaults safely

The central file is `.tools/auto_optimizer_defaults.json`. It has three useful parts:

- `groups` maps problem groups to model scores.
- `models` describes what each model is good at.
- `thresholds` and `selection` control when AUTO changes its mind.

All scalar defaults have a matching `--auto_optimizer_*` flag. The GUI shows the same values in its advanced options. A few useful examples:

```bash
--auto_optimizer_min_observations=4
--auto_optimizer_performance_bonus=0.25
--auto_optimizer_hysteresis_margin=0.03
--auto_optimizer_exploration_jitter=0.03
--auto_optimizer_fallback_model=BOTORCH_MODULAR
```

Change one thing at a time. If you change a threshold and the selected group changes, compare the old and new decision log before changing another value.

## Inspect AUTO in the GUI

Open the AUTO entry in the GUI navigation. The page shows the central defaults, the developer meta-run statistics and the indexed AUTO runs. Each run row shows the selected model, the problem group, the trial count and the explanation. For a normal run, open its run folder or share page to see the per-run decision files.

The **AUTO learning lab** is linked from that page. It reads `.tools/auto_optimizer_learning.json` and renders the measured problem classes, difficulty classes, stage winners, score formulas with Temml, best-so-far curves and available example images, texts or model summaries. The selection score and the test-problem formula are shown next to each class so the result is reproducible instead of being a black box.

The learning lab is split into six tabs: **Overview**, **Problem classes**, **Test protocols**, **Algorithms**, **Model comparison**, and **Single experiments**. The **Test protocols** tab defines the shared best-so-far, AUC, normalization and scoring formulas once, then documents every catalog case with its exact parameter bounds, data and model construction, evaluator objective, symbol definitions, result names and run command. The comparison tab replaces the old per-class spider charts with one model-by-class colour matrix. A cell of `1` means the best measured model in that class, `0` means the worst measured model, and `0.5` means the middle of the measured field; an empty cell means “not measured”. “Best so far” is the running best objective after each trial (running minimum for a loss, running maximum for a reward), not only the final value. The worked example in the comparison tab makes this explicit.

The **Single experiments** tab lists each run from the meta index, learning provenance and recorded real AUTO runs. Each row links a case, model, seed, setting, recorded result, runtime, status and run folder. Expanding a row loads that run's `results.csv` as a parameter/result table with the best row highlighted. If the run folder is not present on the host serving the GUI, the page says so instead of inventing results. The CSV endpoint only serves run folders that are already listed in the trusted AUTO indexes.

The page prints repository-relative paths only. It must work in every checkout and on every cluster account. If you see an absolute path or a user name in the AUTO page, report it as a bug.

The share page has an AUTO tab. It reads `auto_optimizer_meta.json` and shows the suspected data type, the selected model, its optimizer class, the full ranking, the measurements, the decision history and the reasons. Use it when you send a run to a colleague.

## Train the measured AUTO knowledge

The learning file is produced by controlled runs and grows with real AUTO usage:

```bash
# Fast smoke test: one seed per problem
./omniopt_auto_meta --profile quick --config my_cases.json

# Publication run: five seeds by default
./omniopt_auto_meta --profile full --config my_cases.json

# Compare final result or convergence speed
./omniopt_auto_meta --config my_cases.json --score-mode best_so_far
```

Every optimizer run forks the same initial SOBOL points: the runner first creates one shared Sobol run per case and seed, then continues it with each optimizer. Use `--no-fork-sobol` only when you explicitly want independent runs.

The synthetic suite in `.tools/meta_problem.py` includes math, tabular, neural-network, image classification, image generation, language-model, language-model fine-tuning, LLM serving, retrieval/embedding, data-pipeline, reinforcement-learning, speech, graph-learning, simulation, text-classification and model-summary families. Each family reports its formula and example text/image/model summary metadata. The learning lab uses those entries directly. The held-out class-transfer test renames the parameters and changes the command shape to verify that AUTO still recognizes the learned group across every learning stage.

## Check AUTO with tests

The small metric and classifier checks run without the full optimizer stack:

```bash
python3 .tests/test_auto_optimizer_metrics
```

The real runtime check needs the installed Ax and PyTorch environment:

```bash
CI=1 python3 .tests/main --only=auto_optimizer_runtime
```

The problem suite uses synthetic cases for several problem families. It is the cheapest way to see whether the measurement and grouping still make sense:

```bash
python3 .tests/test_auto_optimizer_problem_suite --scale quick
python3 .tests/test_auto_optimizer_problem_suite --list
```

## Fix the usual AUTO problems

1. Run `./omniopt --help` and confirm that `--model AUTO` exists.
2. Set `OMNIOPT_IMPORT_TRACEBACK=1` when an import fails.
3. Check that your program prints a result on stdout, for example `RESULT: 1.23`.
4. Run with `--run_mode local` before trying a cluster.
5. Remove `--partition` when your site has no partition. OmniOpt omits an empty partition flag.
6. If the short virtual environment message appears, read the real error with `OMNIOPT_IMPORT_TRACEBACK=1` before deleting anything.

## Keep AUTO experiments reproducible

Store the run folder, the seed and the OmniOpt version with your notes. The run manifest already contains the selected model, the problem group and the reasons. When you compare configurations, use the multi-run feature instead of changing AUTO defaults in the middle of a run.
