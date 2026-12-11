# OmniOpt AUTO / learning lab TODO

## Done
- [x] `opencode.sh`: Alpine packages needed by OmniOpt (`stdbuf`, `uuidgen`, `tput`, build/lib deps) and image version bump.
- [x] Learning page: remove duplicate case details across overlapping AUTO groups (`cheap_local` / `smooth_low_dimensional`).
- [x] Learning page: parameter table transposed so parameters are columns and models are rows.
- [x] Learning page: model structure beside the parameter table, top-to-bottom `model.summary()`-style table.
- [x] Fix dark-on-dark parameter-table headers (`learning_rate`, bounds, kind are now readable).
- [x] YOLO: compact model summary; `η/E/B/S/λ/M` glossary above the formula.
- [x] Remove the extra visual boxes; keep examples/datasets visible.
- [x] Image generation: real 4×4 generated target pattern.
- [x] 3D simulation: replaced with a Lorenz time-series task; GIF shows a 10,000-step trajectory.
- [x] Lorenz NN training uses 100,000 consecutive (x,y,z) points and predicts the next state; last 20% held out.
- [x] Plotly line charts: individual runs, mean, median, right-side legend and checkbox toggles.
- [x] Wider page/cards for the wide parameter tables.
- [x] Real `mnist_cnn`, `fashion_mnist_cnn`, `cifar10_cnn` families with cached downloads, `conv_layers` and synthetic fallback.
- [x] Smooth cases `smooth_quadratic_5d/10d/20d`.
- [x] `--append`/`--parallel`: unique sibling run folders, never overwrite.
- [x] `--random-order`/`--random`: full matrix generated, execution shuffled.
- [x] Catalog/generator/tests for smooth cases and parallel/random flags.
- [x] Clickable Problem-class bars with per-model score breakdown: best-so-far, final, used score, tie-aware rank, run count and explanation.
- [x] Spider/radar charts for model strengths/weaknesses: best-so-far, final, early, late and evidence. Groups without case-level scores are skipped.
- [x] Example images open in a lightbox; animated Lorenz trajectory can be enlarged.
- [x] Selection-score formula is explained with definitions for g, m, i, N, AUC, norm and best-so-far.
- [x] Spider-chart axes are explained with meaning, data source and direction.
- [x] Learning page has two tabs: “By problem class” (current index) and “By algorithm” (algorithm index with data-backed use-when reasons).
- [x] Best-observed tables are full width and stacked under model summaries; aggregate-only classes show score/evidence instead of all-dash tables.
- [x] Audited AUTO next-batch selection: stage-specific learned scores now merge with base group scores instead of replacing them, so groups missing from a stage keep their measured/default data.
- [x] Added `test_auto_optimizer_stage_fallback` for stage merge fallback and hysteresis.
- [x] Added `test_auto_optimizer_selection_plausibility`: checks representative real problem classes, viability filtering, hysteresis boundaries, safety fallback, and 250 randomized ranking scenarios.
- [x] Added `test_auto_optimizer_pipeline_plausibility`: small synthetic problems are classified, selected through the real pipeline, and compared with an independent defaults-file reference implementation; explanations are checked for groups, evidence, reasons, switches and runners-up.
- [x] Registered the new AUTO checks in the normal `smoke_tests` list, so they run automatically with the complete smoke suite.
- [x] Normal AUTO runs now write `decision.csv`, `decision.jsonl`, `metrics.jsonl` and `auto_optimizer_meta.json` into the run folder; developer runs with explicit AUTO config write next to that config and only they update `.tools` indexes/learning.
- [x] GUI text, tutorial and storage regression test updated for the run-folder/developer split.
- [x] Share whitelist now includes `.jsonl`, so `decision.jsonl` and `metrics.jsonl` travel with the run; the AUTO share test checks all four per-run files.
- [x] The AUTO model-switch panel is now written above the live progress bar with a leading blank line, instead of gluing onto the progress-bar line.

## Current work
- [x] GUI command compatibility: AUTO flags are emitted only for AUTO runs, base64 arguments are no longer wrapped in shell quotes, and the installer now lets `bash` interpret quoted arguments. This fixes the literal `'base64='` formula value that older launchers passed to `omniopt`.
- [x] Learning lab split into five tabs: `Overview`, `Problem classes`, `Algorithms`, `Model comparison`, `Single experiments`; duplicated blocks removed.
- [x] Replaced the separate `Model strengths · <class>` radar cards with one combined model-by-class heatmap (hover includes best-so-far/final/early/late/runs).
- [x] Score explanation now states per case 0 = worst measured model, 1 = best measured model, 0.5 = middle; `best so far` is the running best objective after each trial, with a numeric worked example.
- [x] Single experiments: every meta/provenance/real run is listed with case, model, seed, setting, result, runtime, status and run folder; lazy `results.csv` tables load per run and explain missing folders instead of inventing data.
- [x] Removed `auto_optimizer` from the top navigation while keeping `auto_optimizer_learning` reachable.
- [x] Sheaf-style consistency audit: learning file, `meta_runs.jsonl`, `meta_run_stats.json`, run folders and GUI labels are cross-checked for score bounds, declared best models, group/case score agreement, evidence counts, duplicate runs, retired-model orphans and GUI/data mismatches.
- [x] Added `test_auto_optimizer_data_consistency` and registered it in `suite:auto_optimizer` and smoke tests.
- [x] Smoke-suite repair: fixed the missing return-type lint by using a module-level empty-string default, removed false f-string matches in LaTeX formula text, renamed JS default-value variables, updated the `--large` tutorial example to `--size large`, whitelisted technical Plotly/LaTeX terms, and made the local PHP wrapper load `tokenizer.so` so the PHP syntax helper can run.
- [x] Installed and ran `mypy`; fixed the 10 `.auto_meta.py` typing errors. `mypy --check-untyped-defs --ignore-missing-imports --disallow-untyped-defs` now passes all 25 source files.
- [x] Added new training programs: `llm_finetuning`, `llm_serving`, `retrieval_embedding`, `data_pipeline`, `reinforcement_learning`, `speech_recognition` and `graph_learning` with parameters, evaluators, catalog entries, formulas and AUTO default score tables.
- [x] Extended AUTO classification for LLM serving, retrieval/embedding, data-pipeline, reinforcement-learning, speech/audio and graph-learning parameter names and evidence.
- [x] Expanded the problem catalog from 30 to 61 families and from 22 to 37 AUTO groups, including time series, segmentation, generative modeling, recommenders, anomaly detection, causal inference, constraints, scheduling, molecular design, bioinformatics, climate/energy, federated learning, feature selection, multi-fidelity and uncertainty quantification; every class now has text, dataset, model-summary and visual examples plus generated SVG previews.
- [x] Added the AUTO learning-lab **Test protocols** tab with the shared scoring formulas and a generated protocol for every catalog case: parameter bounds, choices, defaults, data/model construction, evaluator objective, symbol definitions, result names and run command.
- [x] Added `test_auto_optimizer_class_transfer`: executes all new training families, then runs held-out commands with renamed parameters and checks the expected groups at all four learning stages `0-10`, `10-30`, `30-60` and `60-100`; registered it in `suite:auto_optimizer` and the smoke list.
- [x] Docker build: copy `.auto_meta.py` before `RUN ./omniopt --install`; the post-install re-exec loads the AUTO meta module and previously failed with `FileNotFoundError: /var/opt/omniopt/.auto_meta.py`. Extended `test_omniopt_install` to guard the Dockerfile ordering.
- [x] Fixed `.tests/multi_results_different_models` for the new `AUTO` model: AUTO runs produce `SOBOL` and `BOTORCH_MODULAR` generation nodes, so validation now checks the effective `BOTORCH_MODULAR` model instead of the literal `AUTO`.
- [x] Fixed unstable AUTO multimodal detection: `_ao_knn` now excludes each row explicitly instead of assuming `argsort` puts self first, so duplicate parameter rows no longer distort local-minima counts and `multi_modal` scores.
- [x] Fixed `.auto_meta.py` result parsing for CI: best values now follow Ax's `trial_status=COMPLETED` decision instead of re-filtering on the CSV `exit_code`, which can be `0`, `0.0`, blank, or missing after the job-info merge. Completed rows with `exit_code=0.0` are also accepted for measurements, preventing `recorded best value is not the expected value` / missing-result failures.
- [x] Hardened `.tests/test_auto_optimizer_meta_ci` expected-value check: it now compares recorded best to the CSV RESULT source of truth, which is what the meta runner records. The old recompute-only check was brittle because the worker's command-line x formatting can differ from the CSV x column at float-representation boundaries.
- [x] Fixed `.tests/test_auto_optimizer_hpc_metrics` in local mode: forward `--time` and `--worker_timeout` to the outer OmniOpt command. OmniOpt requires `--time` even for local runs, so `test_auto_optimizer_hpc_metrics_ci` previously failed with `Missing --time parameter`.
- [x] Fixed the nested HPC metrics worker: forward `--time` and `--mem_gb` into every inner OmniOpt command. Without them the inner runs exited before creating `results.csv`, so the CI summary had `with_metrics` but `inner_best_result` was `null`. Added wrapper self-check assertions and verified the worker end-to-end with a fake inner OmniOpt.
- [ ] Run the exact full test command until the suite completes. It is still blocked before tests by the environment's missing musl-compatible `torch`/botorch/Ax stack; see Blocked.

## Blocked / environment
- [ ] Full `.tests/main` completion. Exact command stops at dependency installation because this Alpine sandbox has no musl-compatible `torch`/botorch/Ax stack. The full smoke suite is now 54/57: only `share_end_to_end`, `test_omniopt_install`, and `test_lmod_modules_and_venv` fail, all from the same unavailable musl torch/botorch/Ax stack. `js_syntax` still needs node.
- [ ] Real AUTO multi-result verification. The validator change passes a synthetic `results.csv` check, but the full test still needs a working Ax runtime. GitHub Actions logs/artifacts also require authentication; only run/job metadata and annotations are available.
- [ ] Installed `omniopt` command can be older than the repo (observed missing `--auto_optimizer_*` flags). The GUI generator is current; the executed binary/install source must be verified before treating this as a parser bug.
- [ ] Get a working Python 3.12/3.13 OmniOpt venv. Current blocker: `scikit-learn` has no musllinux wheel and fails to build on Alpine/Python 3.12.

## Next
- [ ] Reproduce and fix `transition_to OPTUNA_BruteForce does not correspond to any node in this GenerationStrategy` in exact-SOBOL/AUTO mode; requires a working Ax runtime.
- [ ] Investigate/fix repeated new tqdm lines after updates; not reproducible without a live long-running Ax job.
- [x] AUTO selection explanations are explicit in English with the matched class, evidence and reasons; pipeline plausibility checks cover groups, evidence, switches and runners-up.
- [x] Abstract problem groups cover cheap/expensive runtime, dimensionality, sparsity, smoothness, simulation, multi-objective, noise, modality and discrete structure.
- [ ] Add known-optimum distance for problems where the true optimum is known.
- [ ] Add more real test classes for local and HPC comparison.

## Verification notes
- PHP page verified with a local PHP 8.3 built-in server and `php -l`.
- `php .gui/tests_coverage_extra.php` passes (expected warning/error-path output only).
- Exact `.tests/main --exit_on_first_error --num_parallel_jobs=1 --num_random_steps=1 --max_eval=2` was run after the smoke fixes; it still stops before tests at the missing musl `torch`/botorch stack (`ResolutionImpossible`), not at an application assertion.
- `python3 .tests/smoke_tests --jobs=4` with `DONT_INSTALL_MODULES=1` and `/tmp/php-bin` on `PATH`: 54/57 pass. The only failures are torch-dependent real-run tests; all lint, PHP, JS-skip, AUTO, meta, formula, unit and coverage-path smoke tests pass. After the final `.auto_meta.py` mypy fix, `mypy` itself passes and the affected AUTO/meta tests were re-run successfully.
- Installed the missing pure-Python smoke tools (`rich`, `emoji`, `beautifulsoup4`, `pyspellchecker`, `flake8`, `bandit`, `lizard`) and verified `flake8`, `bandit`, `lizard`, `find_typos`, `find_missing_f_strings`, `find_functions_with_missing_types`, `doc_has_outdated_params`, `php_files`, `unit_tests*`, `js_gui_unit_tests` and the AUTO suite.
- With `DONT_INSTALL_MODULES=1`, `.tests/main --tags=suite:meta` passes.
- `.tests/main --tags=suite:meta_optimizer` passes after fixing a comma in the catalog test name.
- `.tests/main --tags=suite:share` passes PHP coverage and share-UUID routing; only `Share end-to-end` is blocked by the same torch dependency.
- `PATH=/tmp/php-bin:$PATH DONT_INSTALL_MODULES=1 .tests/main --only=auto_optimizer_metrics,auto_optimizer_stage_fallback,auto_optimizer_selection_plausibility,auto_optimizer_pipeline_plausibility,auto_optimizer_storage,auto_optimizer_data_consistency,auto_optimizer_gui_security,auto_optimizer_share,php_coverage_extra` passes all 9 selected tests.
- `auto_optimizer_data_consistency` also checks `meta_run_stats.json`, retired-model orphans, merged group/case scores, evidence counts, duplicate runs and GUI/source wiring. It is run repeatedly during the audit.
- `php_gui_localhost` passes all 9 GUI pages. `test_eval_working_directory --case=installer` passes after the installer quoting fix. `test_formulas` passes after installing `sympy` for the local verification.
- The combined heatmap payload was rendered through a local PHP 8.3 server: 10 models × 3 measured classes, with `SAASBO`, `BOTORCH_MODULAR` and `BO_MIXED` visible; 246 single-experiment rows were rendered.
- A temporary run was served through `auto_optimizer_results.php`; the endpoint returned parameter columns, result modes, all rows, highlighted best row and the explanation.
- `auto_optimizer_stage_fallback` passes and verifies that missing stage groups fall back to base measured scores, while measured stage scores still override them.
- `auto_optimizer_selection_plausibility` passes: no filtered model is selected, rankings are finite/sorted, near ties keep the current model, and far-below-best models are never chosen.
- `auto_optimizer_pipeline_plausibility` passes: cheap-local, sparse high-dimensional, expensive HPC, multi-objective and discrete toy problems match an independent selection implementation and produce evidence/reason explanations.
- `auto_optimizer_class_transfer` passes: all seven new families are executed, and renamed held-out variants for LLM fine-tuning, LLM serving, retrieval, data pipelines, reinforcement learning, speech and graph learning are recognized at every learning stage.
- `test_meta_optimizer_catalog` passes with the seven new catalog groups and their exact parameter lists; `meta_problem.py --self-check` passes for every family.
- `auto_optimizer_storage` passes: normal runs write only into the run folder, developer runs write next to the explicit config, and normal runs do not update `.tools` indexes or learning.
- `python3 .tools/meta_problem.py --self-check` passes.
- Docker CI failure was caused by the missing `.auto_meta.py` in the pre-install layer, not by a full disk; the Dockerfile now copies it before `--install`. Docker is not available in this sandbox, so the image build could not be rerun locally.
- `deadcode` passes on the source tree after excluding generated artifacts (`runs`, `logs`, `.git`, `.mypy_cache`, `coverage`, `.tests/mnist`, `_plot_example_runs`); the exact full linter is only slow locally because those generated trees are huge.
- `test_omniopt_install`: both Dockerfile ordering checks (`.auto_optimizer.py` and `.auto_meta.py`) pass.
- `.tests/multi_results_different_models` validator: synthetic results with one `SOBOL` and three `BOTORCH_MODULAR` rows now pass for both `AUTO` and `BOTORCH_MODULAR`; an `AUTO` result without `BOTORCH_MODULAR` still fails.
- `.tests/test_auto_optimizer_metrics` passes all checks, including the previously failing multimodal/noisy classification. `test_auto_optimizer_stage_fallback`, `_selection_plausibility`, `_pipeline_plausibility`, `_class_transfer`, `_storage` and `_data_consistency` also pass.
- Lorenz example is `meta_example_lorenz_attractor.gif` (10,000 steps, 42 frames).

## Notes
- Alpine root filesystem is read-only; packages must be installed in the Docker image, not live.
- Prefer Python 3.12/3.13 for OmniOpt; Python 3.14 has no usable botorch/ax stack.
- Do not overwrite real measurement files while an HPC/local run is active.
