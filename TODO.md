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
- [x] 3D simulation: animated heat-field GIF with visible pulses, diffusion, cooling and rotating view.
- [x] Plotly line charts: individual runs, mean, median, right-side legend and checkbox toggles.
- [x] Wider page/cards for the wide parameter tables.
- [x] Real `mnist_cnn`, `fashion_mnist_cnn`, `cifar10_cnn` families with cached downloads, `conv_layers` and synthetic fallback.
- [x] Smooth cases `smooth_quadratic_5d/10d/20d`.
- [x] `--append`/`--parallel`: unique sibling run folders, never overwrite.
- [x] `--random-order`/`--random`: full matrix generated, execution shuffled.
- [x] Catalog/generator/tests for smooth cases and parallel/random flags.
- [x] Clickable Problem-class bars with per-model score breakdown: best-so-far, final, used score, tie-aware rank, run count and explanation.
- [x] Spider/radar charts for model strengths/weaknesses: best-so-far, final, early, late and evidence. Groups without case-level scores are skipped.
- [x] Example images open in a lightbox; animated 3D field can be enlarged.

## Blocked / environment
- [ ] Full `.tests/main` completion. It stops at `Basic tests` and `Share end-to-end` because this Alpine sandbox has no musl-compatible `torch`/botorch/Ax stack. This is an environment blocker, not a catalog/page failure.
- [ ] Get a working Python 3.12/3.13 OmniOpt venv. Current blocker: `scikit-learn` has no musllinux wheel and fails to build on Alpine/Python 3.12.

## Next
- [ ] Reproduce and fix `transition_to OPTUNA_BruteForce does not correspond to any node in this GenerationStrategy` in exact-SOBOL/AUTO mode.
- [ ] Investigate/fix repeated new tqdm lines after updates.
- [ ] Make AUTO selection explanations always explicit in English with the matched class and evidence.
- [ ] Expand abstract problem groups (`cheap_local`, low/high dimensional, expensive, etc.) using parameter structure, measured runtimes and curve behaviour.
- [ ] Add known-optimum distance for problems where the true optimum is known.
- [ ] Add more real test classes for local and HPC comparison.

## Verification notes
- PHP page verified with a local PHP 8.3 built-in server and `php -l`.
- `php .gui/tests_coverage_extra.php` passes (expected warning/error-path output only).
- `.tests/main --tags=suite:meta` passes.
- `test_meta_optimizer_catalog`, `test_auto_optimizer_meta_stats`, `test_auto_optimizer_problem_suite --scale quick` and `test_omniopt_param_meta` pass.
- `python3 .tools/meta_problem.py --self-check` passes.
- 3D example is `meta_example_simulation_3d_v2.gif`; the old file had almost no frame-to-frame difference.

## Notes
- Alpine root filesystem is read-only; packages must be installed in the Docker image, not live.
- Prefer Python 3.12/3.13 for OmniOpt; Python 3.14 has no usable botorch/ax stack.
- Do not overwrite real measurement files while an HPC/local run is active.
