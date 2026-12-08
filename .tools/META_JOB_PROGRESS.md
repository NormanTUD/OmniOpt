# GUI meta-job progress

Updated: 2026-12-07 (AUTO multi-result test fix)

## Goal

A normal OmniOpt job from the GUI can be wrapped as an **inner job** inside a
meta-job. The outer OmniOpt run tunes selected OmniOpt parameters ("meta
parameters") and starts the normal inner job for every outer trial. The
meta-job stays a normal OmniOpt run with extra information; it does not get a
separate `auto_optimizer.php` page.

Live-share requirement: when live-share is active, meta-jobs write their data
into the **normal share**. The share page keeps all normal visualizations and
adds tabs for the extra meta-optimizer data. Meta-jobs should look like
relatively normal jobs, just with extra information.

## Open work

- [x] GUI button "Wrap as meta-job" and blue frame around the inner job.
- [x] Separate runner `.tools/omniopt_param_meta` (not `create_meta_optimizer`).
- [x] JSON download and copyable command in the GUI.
- [x] The copy action emits a normal install command:
      `curl .../install_omniax.sh ... | bash -l -s -- "<base64>" --installation_method=...`.
- [x] The start command installs OmniOpt like a normal GUI job and launches the
      outer meta-optimizer, which starts the inner OmniOpt trials.
- [x] The copy command is compact: it uses the installed
      `.tools/omniopt_param_meta` when available and falls back to
      `.gui/meta_job_runner.php` instead of embedding the whole runner source.
- [x] The meta-job table only lists parameters that differ from their GUI
      defaults; choice parameters are multi-select boxes.
- [x] Every GUI-tunable parameter is offered as a meta parameter. The table is
      generated from `tableData` and `hiddenTableData` (`number`, `select`,
      `checkbox`), excluding the fixed inner seed and install-only fields.
- [x] The inner seed is fixed (default `1`) so trials share the first Sobol /
      random points. Continued commands in `inner_raw_command` still work.
- [x] Seeds: default 5 PRNG seeds, comma list, seed count and seed PRNG.
- [x] Runner self-check and `.tests/test_omniopt_param_meta`.
- [x] Normal live-share for meta-jobs.
  - [x] Start the outer OmniOpt run with `--live_share` when the normal
        live-share switch is enabled.
  - [x] Prevent inner trials from starting their own live-share; only the outer
        meta-job is shared.
  - [x] Write meta-trial data into the normal run folder while the run is
        active.
  - [x] At the end write `meta_optimizer_meta.json`,
        `meta_job_summary.json` and `meta_trials.csv` into the run folder.
- [x] Share integration without a separate AUTO/meta page.
  - [x] "Meta optimizer" tab with summary, best inner result and trial table.
  - [x] "Meta trials" tab through the existing CSV table support.
  - [x] Live version and upload include meta files and `meta_trials/*.json`.
  - [x] Group the meta tabs in the share navigation.
- [x] Tests for share integration and meta-trial files.
- [x] Docs for meta-job, live-share and share tabs.
- [x] Static checks and Python tests for the runner, GUI hooks and share
      integration where the sandbox allows them.
- [ ] Host validation: browser, PHP syntax, real Ax run, real live-share, and
      the generated install command with the real `install_omniax.sh`.

## Current state and decisions

- `meta_trials.csv` has fixed columns: timestamp, signature, score,
  inner-completed, inner runtime, `inner_best_*`, `param_*`, run folder, status
  and exit code. This works with the existing CSV table support. Normal outer
  results still use all existing visualizations (landscape, scatter, Pareto,
  statistics, and so on).
- Every worker also writes a small `meta_trials/trial_*.json`. This avoids write
  conflicts for parallel trials and is the complete source for the summary.
- The outer OmniOpt run keeps its normal `results.csv` data.
- `meta_optimizer_meta.json` and `meta_job_summary.json` live in the outer run
  folder and are therefore shared by the normal share workflow.
- The share integration only reads small JSON files with a size limit and
  escapes all output.

## Latest generated command (implementation note)

- The decoded start command is a single Python `-c` expression without spaces
  inside the expression:
  `python3 -c exec(__import__('base64').b64decode('<bootstrap>').decode())`.
  This survives `install_omniax.php`, which executes the decoded command through
  an unquoted shell variable and therefore does not re-parse shell quotes.
- The bootstrap writes the JSON config to `$HOME/.omniopt_meta_jobs`, copies
  the runner from the installed `.tools/omniopt_param_meta` when possible, and
  otherwise downloads it from `meta_job_runner.php`. It sets `OMNIOPT_BIN` /
  `OMNIOPT_SHARE_BIN`, sets `OMNIOPT_META_BASE_DIR`, and starts the runner.
- Outer runs are written below `runs/meta_jobs/<name>/` in the original working
  directory. If live-share is enabled, only this outer run is shared.

## AUTO learning follow-up

This file started as the GUI meta-job tracker. The AUTO learning work now lives
next to it and uses the same measurement-first style.

- [x] Exact SOBOL comparison: every optimizer uses the same seed and SOBOL
      phase, so all runs start from identical points without Ax continuation.
- [x] `--profile quick` (1 seed) and `--profile full` (5 seeds), still
      overridable with `--seeds`.
- [x] `--score-mode final`, `best_so_far` or `both`.
- [x] Incompatible model/case combinations are skipped and logged; model names
      are canonicalized case-insensitively.
- [x] Learning JSON stores positional objective modes, curves, features,
      difficulty classes, stage scores and model rankings; result names are not
      learning features.
- [x] Real AUTO runs append/replace their measurement record automatically.
      Fixed-model runs keep their previous behavior.
- [x] New AUTO learning lab page:
      `.gui/auto_optimizer_learning.php`, linked from
      `.gui/auto_optimizer.php`.
- [x] Formula rendering through the locally shipped MathJax (`tex-mml-chtml.js`)
      for selection-score and test-problem formulas. The selection score is
      shown once at the top; test formulas include data and model-family notes.
- [x] Real MNIST, Fashion-MNIST and CIFAR-10 CNN families (`mnist_cnn`,
      `fashion_mnist_cnn`, `cifar10_cnn`) with cached downloads, a configurable
      `conv_layers` hyperparameter and a synthetic fallback when data or torch
      is unavailable.
- [x] Lorenz attractor example: the GIF shows a 10,000-step trajectory; the
      NN training task uses 100,000 consecutive points and predicts the next
      state.
- [x] Generated 4x4 image-generation target pattern on the learning page.
- [x] Problem-class bars are clickable and show a per-model score breakdown:
      best-so-far, final, used score, rank per case and measured run count.
- [x] Spider charts compare top models on best-so-far, final, early, late and
      evidence. Groups without case-level scores are skipped.
- [x] Example images open in a lightbox; the animated Lorenz trajectory can be
      enlarged to full size.
- [x] Selection-score formula now has plain-English definitions for g, m, i,
      N, AUC, norm and best-so-far.
- [x] Spider-chart axes now explain meaning, data source and direction.
- [x] Two page tabs: by problem class and by algorithm. The algorithm tab
      shows measured group score, rank, early/late stage and run evidence.
- [x] Best-observed tables are full width, stacked, and aggregate-only classes
      show score/evidence instead of empty dash tables.
- [x] AUTO next-batch selection audited. Stage-specific scores are merged over
      the base group map, so a stage that lacks a group no longer hides that
      group's measured/default scores.
- [x] Added a regression test for stage-score fallback, base-score preservation
      and hysteresis.
- [x] Added selection-plausibility tests for representative problem classes,
      multi-objective viability, hysteresis boundaries, safety fallback, and
      250 randomized ranking scenarios.
- [x] Added pipeline-plausibility tests for cheap-local, sparse, expensive,
      multi-objective and discrete toy problems. The expected optimizer is
      computed by an independent implementation from the defaults JSON, and the
      emitted explanation is checked for groups, evidence, choice reasons,
      model switches and runners-up.
- [x] Registered the new AUTO test scripts in the normal smoke-test list.
- [x] Normal AUTO runs keep decision/metrics/manifest files inside the run
      folder so the share includes them. Developer runs with an explicit AUTO
      config write next to that config, and only those runs update `.tools`
      indexes and measured learning.
- [x] Updated the GUI help, tutorial and storage regression test for this split.
- [x] The share whitelist now includes `.jsonl` entries, so decision and
      metrics records are included with the run. The HPC benchmark reader
      accepts both run-folder files and the legacy developer `.tools` layout.
- [x] The AUTO switch panel is emitted through the progress-bar-safe writer
      with a leading newline, so it no longer starts on the progress-bar line.
- [x] Fixed GUI-generated argument quoting: AUTO flags are emitted only for
      AUTO runs, base64 arguments are not shell-quoted, and `install_omniax.php`
      executes the generated command through `bash -c`. This prevents names such
      as `--formula='base64='` from arriving as literal quoted strings.
- [x] Split the learning lab into five non-duplicated tabs: Overview, Problem
      classes, Algorithms, Model comparison, Single experiments.
- [x] Replaced the per-class strength radar cards with one combined
      model-by-class heatmap. Hover exposes best-so-far, final, early, late and
      run count.
- [x] Made the score explanation concrete: per case 0 is the worst measured
      model, 1 is the best, 0.5 is the middle. `best so far` is the running
      best value after each trial, with a numeric worked example.
- [x] Added a Single experiments view with case, model, seed, setting, result,
      runtime, status and run folder. Each row lazily loads its
      parameter/results CSV table; missing folders are reported instead of
      invented.
- [x] Removed the `auto_optimizer` entry from the top navigation list while
      keeping `auto_optimizer_learning` reachable.
- [x] Audited the data as local presheaves glued into one global sheaf:
      learning, meta index, meta statistics, run provenance, defaults and GUI
      labels must not contradict each other or lose records. Added
      `test_auto_optimizer_data_consistency` for score bounds, best-model
      declarations, group/case score agreement, evidence counts, duplicate
      runs, retired-model orphans, meta statistics and GUI/source wiring.
- [ ] Run the exact full test command and fix failures one at a time. The exact
      command is still blocked before tests by the environment's missing
      musl-compatible `torch`/botorch/Ax stack; see the verification notes.
- [x] Example media/text/model-summary/dataset support for problem classes,
      including three MNIST-like sample images per image classification case.
- [x] `.tools/meta_problem.py` gained text-classification and model-summary
      families, formulas and examples.
- [x] `FACTORIAL` and `RANDOMFOREST` are no longer auto-selectable; explicit
      use still works. `FACTORIAL` range cases are skipped with a reason.
- [x] RANDOMFOREST now skips the failing Ax state/checkpoint/JSON-snapshot
      writes, so its normal CSV results still work even though continuation and
      experiment-state snapshots are unavailable.
- [x] Removed fragile Ax continuation from AUTO benchmark runs; shared SOBOL
      points now come from the same seed and SOBOL phase.
- [x] Fixed imported-job counting in continuations (`TrialStatus.__repr__()`),
      which had made `transition_to` validation fail.
- [x] Learning page derives difficulty, stage winners and training case rows
      when older learning files lack the newer aggregate fields.
- [x] Regenerated `runs/meta_optimizer/all_classes` so `FACTORIAL` and
      `RANDOMFOREST` are no longer scheduled.
- [x] Added `large` size presets and multi-size bundles: `--all`,
      `--tiny/--small/--medium/--large`, `--hpc`, and
      `--size tiny,small,medium,large`. `--all` excludes `hpc`; the really large
      preset requires `--hpc` or `--size hpc`.
- [x] Added `yolo_detection` with a license-free synthetic YOLO dataset and
      optional real Ultralytics training on large/HPC GPU runs.
- [x] Learning page shows training sample images, parameter bounds, best
      observed parameter values and a `model.summary()`-style table. Case
      details are shown only once across overlapping AUTO groups; parameters are
      columns and models are rows. Curves use real Plotly charts with a
      right-side legend, individual runs, mean and median traces plus
      checkboxes for each trace kind. Examples stay visible; page width and
      card width were increased for the wide parameter tables.
- [x] Added `smooth_quadratic_5d`, `smooth_quadratic_10d` and
      `smooth_quadratic_20d` for smoother dimensionality coverage.
- [x] Added `--append`/`--parallel` for non-overwriting parallel runs and
      `--random-order`/`--random` for a shuffled but complete job schedule.
- [x] Smoke-suite repair: fixed the missing return-type lint in
      `.auto_meta.py`, removed false f-string matches from the LaTeX formula
      text in `.tools/meta_problem.py`, renamed JS default-value variables,
      changed the `--large` tutorial example to `--size large`, whitelisted
      technical Plotly/LaTeX terms, and made the local PHP wrapper load
      `tokenizer.so` for the PHP syntax helper.
- [x] Installed `mypy` and fixed all 10 `.auto_meta.py` typing errors. The
      complete mypy target set now passes.
- [x] Added seven new synthetic training programs toward the LLM and systems
      side: `llm_finetuning`, `llm_serving`, `retrieval_embedding`,
      `data_pipeline`, `reinforcement_learning`, `speech_recognition` and
      `graph_learning`. Each has parameters, a cheap evaluator, a catalog entry,
      a formula/example block and AUTO default model scores.
- [x] Extended AUTO name-hint classification with separate groups for LLM
      serving, retrieval/embedding, data pipelines, reinforcement learning,
      speech/audio and graph learning.
- [x] Added `.tests/test_auto_optimizer_class_transfer`: it executes every new
      training family, then executes held-out tasks whose parameters are renamed
      and whose command shape differs. It checks that AUTO recovers the expected
      group at all four learning stages `0-10`, `10-30`, `30-60` and `60-100`.
- [x] Verification: class-transfer, catalog and meta-problem self-check pass;
      the new smoke entry `test_auto_optimizer_class_transfer` passes in 10s.
      Targeted AUTO/GUI/PHP suite passed 9/9 with
      `DONT_INSTALL_MODULES=1` and `/tmp/php-bin` on `PATH`; all PHP files lint;
      `php_gui_localhost` passed 9 pages; `test_eval_working_directory
      --case=installer` passed; `test_formulas` passed after local `sympy`
      install. The learning page rendered 322 experiment rows and one combined
      heatmap. A temporary run was served through
      `auto_optimizer_results.php` with parameter/result rows and a highlighted
      best row.
- [x] Full smoke suite: 54/57 pass. All linter, PHP, unit, coverage-path,
      formula, AUTO, meta and GUI-source smoke tests pass; the three remaining
      failures are real OmniOpt runs blocked by the missing musl
      torch/botorch/Ax stack.
- [x] Fixed the new `AUTO` failure in `.tests/multi_results_different_models`:
      AUTO produces `SOBOL` and `BOTORCH_MODULAR` generation nodes, so the
      validator now checks the effective `BOTORCH_MODULAR` model instead of the
      literal string `AUTO`. A synthetic results.csv check passes for `AUTO`
      and `BOTORCH_MODULAR` and still rejects an AUTO run without
      `BOTORCH_MODULAR` rows.
- [x] Fixed the flaky multimodal/noisy AUTO metric check: `_ao_knn` now masks
      the diagonal before sorting, so a row can never be selected as its own
      neighbor when duplicate parameter points exist. This stabilizes
      local-minima counts and the `multi_modal` score across NumPy orderings.
      `test_auto_optimizer_metrics` passes all checks, as do the selection,
      pipeline, stage, class-transfer, storage and consistency checks.
- [x] Fixed AUTO meta CI result parsing: `.auto_meta.py` now treats Ax's
      `trial_status=COMPLETED` as authoritative when reading best values,
      instead of re-filtering on a CSV `exit_code` that can arrive as `0`,
      `0.0`, blank, or missing after merging job info. Measurements also
      accept `exit_code=0.0` alongside `0`/empty. This addresses
      `test_auto_optimizer_meta_ci` failing with
      `the recorded best value is not the expected value`.
      Also hardened the CI test to compare the recorded best against the
      RESULT column, the same source of truth the meta runner uses. The old
      test recomputed from the CSV x column, which can differ from the
      worker's command-line x formatting at float-representation boundaries.
      `test_auto_optimizer_meta_stats` passes; the real two-OmniOpt CI test
      still needs an Ax-capable runtime.
- [x] Fixed the local-mode HPC metrics wrapper: `_outer_command` now forwards
      `--time` and `--worker_timeout` to OmniOpt for local runs as well. OmniOpt
      requires `--time` unconditionally, so
      `test_auto_optimizer_hpc_metrics_ci` previously exited with
      `Missing --time parameter` before creating the outer run folder. The
      wrapper self-check passes and shows the forwarded values.
- [x] Fixed the nested HPC score worker: inner OmniOpt commands now receive
      `--time` and `--mem_gb` from new `--inner-time` / `--inner-mem-gb`
      options. Both are required by OmniOpt even for local runs; without them
      the inner processes exited before writing `results.csv`, leaving
      `best_inner_metrics.inner_best_result` empty. The wrapper self-check now
      dry-runs the inner benchmark and asserts both flags. A fake inner
      OmniOpt run produced a valid sidecar with `inner_best_result=0.5`.
- [ ] Host validation: browser rendering, copied meta-job command, real
      `omniopt_auto_meta` run with Ax, exact shared-SOBOL comparison, and large
      HPC learning runs.
- [ ] Real CI verification of the AUTO multi-result fix. Local Ax execution is
      unavailable, and GitHub Actions logs/artifacts require authentication;
      only run/job metadata and annotations can be read anonymously.
