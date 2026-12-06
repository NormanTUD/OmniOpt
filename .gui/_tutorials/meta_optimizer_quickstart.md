# <img class='emoji_nav' src='emojis/spiral_notepad.svg' /> Multi-run quickstart: see every problem class and run it

<!-- Create the multi-run files, inspect the problem classes, run one class locally or on HPC -->

<!-- Category: Models -->

<div id="toc"></div>

This is the short version. Use it when you want to see which problem classes exist, how they are measured, and how to run one of them without reading the long multi-run tutorial.

The generated files go to `runs/meta_optimizer/<name>`. Nothing is written into the repository root.

## See all classes in one command

```bash
.tools/create_meta_optimizer --list
```

The output lists every class, its AUTO group, its supported hardware and the real dataset names that belong to it. Show only the problem runner metadata with:

```bash
python3 .tools/meta_problem.py --list | python3 -m json.tool
```

## Know what each class represents

<table>
    <thead>
        <tr class="invert_in_dark_mode">
            <th>Class</th>
            <th>Real problem it models</th>
            <th>Real dataset options</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><code>math</code></td>
            <td>Analytic loss surface</td>
            <td>none, generated</td>
        </tr>
        <tr>
            <td><code>tabular</code></td>
            <td>Tabular regression</td>
            <td>iris, wine, california_housing</td>
        </tr>
        <tr>
            <td><code>neural_network</code></td>
            <td>Small neural network training</td>
            <td>iris, wine</td>
        </tr>
        <tr>
            <td><code>image_classification</code></td>
            <td>Image recognition</td>
            <td>mnist, fashion_mnist, cifar10</td>
        </tr>
        <tr>
            <td><code>image_generation</code></td>
            <td>Image reconstruction and generation</td>
            <td>mnist, fashion_mnist</td>
        </tr>
        <tr>
            <td><code>llm</code></td>
            <td>Language model hyperparameter tuning</td>
            <td>tiny_shakespeare, tinystories_tiny</td>
        </tr>
        <tr>
            <td><code>simulation_3d</code></td>
            <td>Three dimensional heat simulation</td>
            <td>none, generated</td>
        </tr>
        <tr>
            <td><code>simulation_high_dim</code></td>
            <td>Sparse high dimensional simulation</td>
            <td>none, generated</td>
        </tr>
    </tbody>
</table>

The first generated run uses the synthetic run programs from `.tools/meta_problem.py`. That keeps laptops and CI safe. The real dataset names are catalog entries for the opt-in real-data step. They are not downloaded automatically.

## Create one class and run it locally

Use `llm` as the example. Replace `llm` with any class name from the table.

```bash
.tools/create_meta_optimizer \
    --name llm_tiny \
    --problems llm \
    --size tiny \
    --seeds 1,2
```

The generator now starts the run immediately after writing the files. The same pattern works for every class:

```bash
for problem in math tabular neural_network image_classification image_generation llm simulation_3d simulation_high_dim; do
    .tools/create_meta_optimizer --name "$problem" --problems "$problem" --size tiny --seeds 1,2
done
```

If you only want the files and not the run, add `--no-run`. Inspect them with:

```bash
find runs/meta_optimizer/llm_tiny -maxdepth 1 -type f -printf '%f\n'
```

## Create all classes in one experiment

```bash
.tools/create_meta_optimizer \
    --name all_classes \
    --problems math,tabular,neural_network,image_classification,image_generation,llm,simulation_3d,simulation_high_dim \
    --size tiny \
    --seeds 1,2
```

Use this when you want the shared comparison. Add `--no-run` if you only want the files. Use one class per run when you want to inspect that class alone.

## Inspect before you run

```bash
.tools/create_meta_optimizer \
    --name llm_preview \
    --problems llm \
    --size small \
    --dry-run
```

`--dry-run` prints the plan and writes nothing. The generated `manifest.json` lists every generated file and every hardware warning.

## Run the same class on HPC

Set your site values first. The generator does not assume a partition or account.

```bash
export OMNIOPT_HPC_PARTITION="your_partition"
export OMNIOPT_HPC_GPUS="1"
export OMNIOPT_HPC_MEM_GB="16"
export OMNIOPT_HPC_TIME="02:00:00"
export OMNIOPT_HPC_PARALLEL_JOBS="4"
export OMNIOPT_HPC_WORKER_TIMEOUT="7200"

.tools/create_meta_optimizer \
    --name llm_hpc \
    --problems llm \
    --size hpc \
    --run-mode slurm \
    --gpus 1
```

This starts the HPC run immediately. Add `--no-run` first if you want to inspect the generated `run.sh` before submitting it. Add site flags such as `--account` or `--qos` in the generated `run.sh`. The generated script already calls the nested wrapper with `--run-mode slurm` and the selected resources.

Without `sbatch`, keep `--run-mode local` and use `--size tiny` or `--size small`. The generator warns when the selected size is too large for the machine, but it does not silently change your hardware settings.

## Understand the two phases in the generated run

`run.sh` starts two related things:

1. `auto_training_runs` compares AUTO settings on the selected classes.
2. `auto_self_tuning` tunes the AUTO parameters with the nested worker.

That is the multi-run feature. AUTO itself is still the single-run optimizer that picks the next model inside each run.

## Read the results

```bash
find runs/meta_optimizer/llm_tiny -maxdepth 2 -type d | sort
```

The important files are `meta_optimizer_config.json`, `auto_training_meta.json`, `manifest.json` and the run folders below `auto_training_runs` and `auto_self_tuning`. The shared AUTO index and statistics remain in `.tools/meta_runs.jsonl` and `.tools/meta_run_stats.json`.
