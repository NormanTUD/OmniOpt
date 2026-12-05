# Runs outside the sandbox

This file lists the commands I cannot finish inside the current sandbox. Use it
on a normal Linux host with a working Python virtual environment, `torch` and
Ax, and optionally `sbatch`. Send back the commands, the exit codes and the
result files named below.

## Why the sandbox is not enough

The sandbox is Alpine with `musl`. It has no compatible `torch` wheel, so
`ax-platform` and `botorch` cannot be installed. It also lacks `stdbuf`,
`uuidgen`, `tput` and `php`. Pure Python checks pass there, but the real AUTO
runtime and the nested HPC checks need the host below.

## First checks

Run these first and keep the output:

```bash
python3 --version
command -v stdbuf
command -v uuidgen
command -v tput
command -v sbatch
command -v php
python3 -c "import torch; print('torch', torch.__version__)"
python3 -c "import ax; print('ax', ax.__version__)"
```

If `torch` or `ax` is missing, run the normal OmniOpt bootstrap or install the
requirements first:

```bash
python3 -m pip install -r requirements.txt
```

## Other systems

The details below are one example host, not a requirement. On a different HPC
system load the required modules or activate the required environment first.
Use `--partition`, `--gpus`, `--mem-gb`, `--time` and `--num-parallel-jobs` for
the local policy. Use `--worker-python`, `--inner-python` and `--omniopt-cmd`
when the worker or inner environment differs from the shell. Use
`--outer-extra-arg` and `--inner-extra-arg` for account, reservation, `qos` or
constraint flags. If the system requires a container, start the command inside
the container.

Environment overrides are also accepted:

```bash
export OMNIOPT_HPC_PARTITION=your_partition
export OMNIOPT_HPC_GPUS=1
export OMNIOPT_HPC_MEM_GB=16
export OMNIOPT_HPC_TIME=02:00:00
export OMNIOPT_HPC_PARALLEL_JOBS=4
export OMNIOPT_META_WORKER_PYTHON=python3
export OMNIOPT_META_INNER_PYTHON=python3
export OMNIOPT_CALL=./omniopt
```

## First host result

The first run on one example host used Python 3.13.5, `torch` 2.14.1+cu130
and `ax` 1.3.1. These are not required versions. `stdbuf`, `uuidgen`, `tput` and `php` were present. `sbatch` was not
present, so that host can only run the local part until Slurm is available.

The runtime test ended with exit code 7. In OmniOpt exit code 7 means an
`AttributeError` was caught while loading the ML modules. The message "virtual
environment is outdated" is only a hint; the real error was hidden. After the
reinstall, run this to show the real traceback:

```bash
OMNIOPT_IMPORT_TRACEBACK=1 CI=1 python3 .tests/main --only=auto_optimizer_runtime
```

Send the last part of that output. The traceback identifies whether the cause
is Ax, torch or an OmniOpt import.

## Local `glibc` checks

```bash
CI=1 python3 .tests/main --only=auto_optimizer_runtime
CI=1 python3 .tests/main --only=auto_optimizer_meta_ci
CI=1 python3 .tests/main --only=auto_optimizer_hpc_metrics_ci
CI=1 python3 .tests/main --only=suite:auto_optimizer
```

`auto_optimizer_meta_ci` runs two real OmniOpt instances with fixed seeds.
`auto_optimizer_hpc_metrics_ci` runs the nested self-tuning job with two outer
trials and two inner trials per worker.

## Local real meta run

This runs one case and three AUTO settings across one seed:

```bash
./omniopt_auto_meta \
  --config .tools/auto_optimizer_meta_example.json \
  --output-dir runs/auto_meta_local \
  --tools-dir .tools \
  --seeds 1 \
  --max-eval 4 \
  --num-random-steps 1
```

Check the result:

```bash
cat .tools/meta_run_stats.json
cat runs/auto_meta_local/meta_run_stats.json
head -20 runs/auto_meta_local/parameter_table.csv
```

Open the GUI page `auto_optimizer.php` while the job runs to see the live
statistics. The page uses `auto_optimizer_live.php` and reloads when a new
snapshot arrives.

## Local nested self-tuning run

```bash
.tests/test_auto_optimizer_hpc_metrics \
  --run-mode local \
  --output-dir runs/hpc_metrics_local \
  --max-eval 4 \
  --num-random-steps 2 \
  --num-parallel-jobs 2 \
  --inner-max-eval 4 \
  --inner-random-steps 2 \
  --inner-parallel-jobs 1
```

Check the result:

```bash
cat runs/hpc_metrics_local/hpc_metrics_summary.json
cat runs/hpc_metrics_local/parameter_table.csv
wc -l runs/hpc_metrics_local/metrics.jsonl
```

## HPC run with Slurm

Use the automatic sane defaults:

```bash
.tests/test_auto_optimizer_hpc_metrics \
  --run-mode slurm \
  --partition alpha \
  --gpus 1 \
  --mem-gb 16 \
  --time 02:00:00 \
  --max-eval 16 \
  --num-random-steps 4 \
  --num-parallel-jobs 4 \
  --inner-max-eval 10 \
  --inner-random-steps 3 \
  --output-dir runs/hpc_metrics_hpc
```

Use `--run-mode auto` if the default choice should be made from `sbatch`
automatically. Every value can be set by flag, including the parameter ranges:

```bash
.tests/test_auto_optimizer_hpc_metrics --help
```

A meta run can also use Slurm directly:

```bash
./omniopt_auto_meta \
  --config .tools/auto_optimizer_meta_example.json \
  --output-dir runs/auto_meta_hpc \
  --run-mode slurm \
  --partition alpha \
  --gpus 1 \
  --mem-gb 16 \
  --time 02:00:00 \
  --worker-timeout 7200 \
  --seeds 1,2,3
```

## What to send back

Run the commands in a folder and collect the files without secrets:

```bash
mkdir -p auto_report
cp .tools/meta_runs.jsonl auto_report/
cp .tools/meta_run_stats.json auto_report/
cp .tools/auto_optimizer_defaults.json auto_report/
cp -r runs/auto_meta_local auto_report/ 2>/dev/null || true
cp -r runs/hpc_metrics_local auto_report/ 2>/dev/null || true
cp -r failed_tests auto_report/ 2>/dev/null || true
tar -czf auto_optimizer_report.tgz auto_report
```

Also send:

- the exact command you ran,
- the exit code,
- the last 100 lines of the command output,
- `runs/*/hpc_metrics_summary.json` for nested runs,
- `runs/*/auto_optimizer_meta.json` and `runs/*/results.csv` for one good run,
- `runs/*/.tools/decision.jsonl` and `runs/*/.tools/metrics.jsonl` for one run.

Remove user names, host names and passwords from files before sending.

## What I need to see

- Does `import torch` and `import ax` work?
- Does `auto_optimizer_runtime` pass?
- Does the meta CI test create two entries and finite statistics?
- Does the nested HPC wrapper create one summary, one parameter table and at
  least one sidecar metric per outer trial?
- Does the GUI page show live statistics and the new share AUTO tab?
- On HPC, did `sbatch` use the expected partition, GPUs and parallel workers?

## Current code status

- Pure Python statistics, meta orchestration, fake optimizer, share data and
  GUI security checks pass in the sandbox.
- The real host proved that torch and Ax import correctly. The runtime failure
  was an OmniOpt loader bug: `.auto_optimizer.py` was executed through
  importlib without first being registered in `sys.modules`, so the dataclass
  decorator raised `"'NoneType' object has no attribute '__dict__'"`. The fix is
  in OmniOpt; the virtual environment was not outdated and `CI=1` was not the
  cause.
- The loader fix is in OmniOpt and a regression check is in
  `.tests/test_auto_optimizer_metrics`. Rerun `auto_optimizer_runtime` and then
  the full AUTO group.
- Still open: full host test suite, dynamic PHP checks, visual live/share
  checks, and a real `sbatch` run with the site partition and account.
