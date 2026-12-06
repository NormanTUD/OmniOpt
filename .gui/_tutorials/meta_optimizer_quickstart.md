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
            <td>Small image recognition surrogate</td>
            <td>synthetic 8x8 patches</td>
        </tr>
        <tr>
            <td><code>mnist_cnn</code></td>
            <td>Real MNIST CNN classification</td>
            <td>mnist (download/cache)</td>
        </tr>
        <tr>
            <td><code>fashion_mnist_cnn</code></td>
            <td>Real Fashion-MNIST CNN classification</td>
            <td>fashion_mnist (download/cache)</td>
        </tr>
        <tr>
            <td><code>cifar10_cnn</code></td>
            <td>Real CIFAR-10 CNN classification</td>
            <td>cifar10 (download/cache)</td>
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
            <td><code>llm_finetuning</code></td>
            <td>Adapter/LoRA fine-tuning of a language model</td>
            <td>synthetic instruction pairs; optional small text corpus</td>
        </tr>
        <tr>
            <td><code>llm_serving</code></td>
            <td>LLM serving throughput, KV cache and latency</td>
            <td>synthetic request stream</td>
        </tr>
        <tr>
            <td><code>retrieval_embedding</code></td>
            <td>Embedding, ANN index and reranker tuning</td>
            <td>synthetic passages and queries</td>
        </tr>
        <tr>
            <td><code>data_pipeline</code></td>
            <td>Input pipeline, prefetch, cache and compression</td>
            <td>synthetic sharded records</td>
        </tr>
        <tr>
            <td><code>reinforcement_learning</code></td>
            <td>Policy-gradient hyperparameters</td>
            <td>synthetic episodic environment</td>
        </tr>
        <tr>
            <td><code>speech_recognition</code></td>
            <td>Acoustic model and CTC training</td>
            <td>synthetic spectrograms and phoneme labels</td>
        </tr>
        <tr>
            <td><code>graph_learning</code></td>
            <td>Message-passing graph neural network</td>
            <td>synthetic attributed graph</td>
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
        <tr>
            <td><code>yolo_detection</code></td>
            <td>YOLO object detection and classification</td>
            <td>license-free synthetic shapes; optional real Ultralytics training</td>
        </tr>
        <tr>
            <td><code>math_max</code></td>
            <td>Maximization instead of minimization</td>
            <td>none, generated</td>
        </tr>
        <tr>
            <td><code>multi_objective</code></td>
            <td>Two objective tradeoff</td>
            <td>none, generated</td>
        </tr>
        <tr>
            <td><code>many_objective</code></td>
            <td>Three objective tradeoff</td>
            <td>none, generated</td>
        </tr>
        <tr>
            <td><code>noisy</code></td>
            <td>Noisy objective</td>
            <td>none, generated</td>
        </tr>
        <tr>
            <td><code>plateau</code></td>
            <td>Flat regions and stagnation</td>
            <td>none, generated</td>
        </tr>
        <tr>
            <td><code>discrete</code></td>
            <td>Discrete configuration choices</td>
            <td>none, generated</td>
        </tr>
    </tbody>
</table>

The first generated run uses the synthetic run programs from `.tools/meta_problem.py`. That keeps laptops and CI safe. The real dataset names are catalog entries for the opt-in real-data step. They are not downloaded automatically.

The generated `auto_training_meta.json` benchmarks every auto-selectable optimizer class, including BoTorch, BO_MIXED, Optuna variants, TPE, RandomForest and SAASBO. It covers minimization, maximization, multi-objective and many-objective cases. The measured result is written to `.tools/auto_optimizer_learning.json`, and AUTO reads that file as measured group/model knowledge.

## Create one class and run it locally

Use `llm` as the example. Replace `llm` with any class name from the table.

```bash
.tools/create_meta_optimizer \
    --name llm_tiny \
    --problems llm \
    --size tiny
```

Five PRNG seeds are generated by default. Set them explicitly with `--seeds 1,2,3` or generate a different count with `--seed-count 8`. Use `--seed-prng 42` when you want reproducible generated seeds. For a quick smoke test use `--seed-count 1`. The generator now starts the run immediately after writing the files. The same pattern works for every class:

```bash
for problem in math math_max multi_objective many_objective noisy plateau discrete tabular neural_network image_classification mnist_cnn fashion_mnist_cnn cifar10_cnn image_generation llm llm_finetuning llm_serving retrieval_embedding data_pipeline reinforcement_learning speech_recognition graph_learning simulation_3d simulation_high_dim; do
    .tools/create_meta_optimizer --name "$problem" --problems "$problem" --size tiny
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
    --problems math,math_max,smooth_quadratic_5d,smooth_quadratic_10d,smooth_quadratic_20d,multi_objective,many_objective,noisy,plateau,discrete,tabular,neural_network,image_classification,mnist_cnn,fashion_mnist_cnn,cifar10_cnn,image_generation,llm,llm_finetuning,llm_serving,retrieval_embedding,data_pipeline,reinforcement_learning,speech_recognition,graph_learning,simulation_3d,simulation_high_dim,yolo_detection \
    --all \
    --seeds 1,5,3 \
    --no-run
```

`--all` creates a bundle with `tiny`, `small`, `medium` and `large` subfolders and one master `run.sh`. The really large `hpc` preset is opt-in: use `--hpc` or `--size hpc`. You can also select several sizes directly with `--size tiny,small,large`.

Add `--no-run` if you only want the files. Use one class per run when you want to inspect that class alone.

## Start several runs in parallel without overwriting

An existing output folder is normally protected. Use `--append` (alias `--parallel`) to claim the normal folder when it is still free, or create a new, uniquely named sibling folder when it already exists. The existing run is never touched, so you can start several short runs from the same shell:

```bash
.tools/create_meta_optimizer --name all_classes --problems yolo_detection --size tiny --seeds 1,5,3 --append
.tools/create_meta_optimizer --name all_classes --problems yolo_detection --size tiny --seeds 2,4,6 --append
```

This creates folders such as `all_classes__20261206T154209..._1234` next to `all_classes`.

## Random execution order

`--random-order` (alias `--random`) generates the complete case/setting/seed matrix, then shuffles the execution order. Nothing is skipped because of the shuffle, so a YOLO job can appear early and fill the learning cache while other classes are still running:

```bash
.tools/create_meta_optimizer --name all_classes --problems yolo_detection --size tiny --seeds 1,5,3 --random --append
```

The setting is stored as `randomize_order` in `auto_training_meta.json`, so `omniopt_auto_meta` also honors it when you start the generated `run.sh` later.

## Real image datasets

`mnist_cnn`, `fashion_mnist_cnn` and `cifar10_cnn` train a configurable CNN on the real datasets. The data is downloaded once and cached in `~/.cache/omniopt_datasets` (override with `OMNIOPT_DATASET_CACHE`). If a download is unavailable, the family prints a warning and falls back to the synthetic image classifier so a run still finishes.

Use `OMNIOPT_DATASET_MODE=synthetic` to force the fast synthetic fallback, for example in CI. The `--all` example above includes all three real families.

## YOLO object detection

`yolo_detection` uses a license-free synthetic YOLO dataset generated locally (circle, square, triangle). Tiny, small and medium sizes use a fast surrogate for CI and laptops. For `large` and `hpc`, OmniOpt trains a real Ultralytics YOLO detector when `ultralytics` and CUDA are available; otherwise it falls back to the surrogate with a warning. Set `OMNIOPT_YOLO_MODE=real` to force the real path or `OMNIOPT_YOLO_MODE=synthetic` to force the surrogate.

```bash
.tools/create_meta_optimizer \
    --name yolo_large \
    --problems yolo_detection \
    --size large \
    --seeds 1,2,3 \
    --no-run
```

The learning page shows the synthetic training sample with its YOLO bounding boxes, the parameter bounds and the best observed parameter values per model.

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

Without `sbatch`, keep `--run-mode local` and use `--size tiny`, `--size small` or `--size medium`. The generator warns when the selected size is too large for the machine, but it does not silently change your hardware settings.

## Understand the two phases in the generated run

`run.sh` starts two related things:

1. `auto_training_runs` runs every auto-selectable optimizer class on the selected problem classes and seeds.
2. `auto_self_tuning` tunes the AUTO parameters with the nested worker.

The first phase writes `.tools/auto_optimizer_learning.json`. That file contains measured group/model scores and the best measured model per problem group. The second phase still writes the normal multi-run statistics. AUTO itself is still the single-run optimizer that picks the next model inside each run, but it now uses the measured learning file as evidence.

## Read the results

```bash
find runs/meta_optimizer/llm_tiny -maxdepth 2 -type d | sort
```

The important files are `meta_optimizer_config.json`, `auto_training_meta.json`, `manifest.json` and the run folders below `auto_training_runs` and `auto_self_tuning`. The shared AUTO index and statistics remain in `.tools/meta_runs.jsonl` and `.tools/meta_run_stats.json`. The measured model knowledge is `.tools/auto_optimizer_learning.json`.
