# OmniOpt AUTO / learning lab TODO

## In progress now
- [x] opencode.sh: add Alpine packages needed by OmniOpt (`stdbuf`, `uuidgen`, `tput`, build/lib deps) and bump image version.
- [x] Learning page: remove duplicate case details across overlapping AUTO groups (`cheap_local` / `smooth_low_dimensional`).
- [x] Learning page: transpose parameter table so parameters are columns and models are rows.
- [x] Learning page: place model structure beside the parameter table and render layers top-to-bottom.
- [x] Add smooth cases with 5, 10 and 20 dimensions to `smooth_low_dimensional`.
- [x] Add `--append`/`--parallel` so repeated runs get a unique sibling folder and never overwrite.
- [x] Add `--random-order`/`--random` so all case/setting/seed jobs are generated but executed shuffled.
- [x] Catalog/generator/tests for the new smooth cases and parallel/random flags.
- [x] Verify the redesigned page with PHP 8.3 built-in server and rendered HTML.

## Next
- [ ] Get a working Python 3.12/3.13 OmniOpt venv. Current blocker: `scikit-learn` has no musllinux wheel and fails to build on Alpine/Python 3.12.
- [ ] Reproduce and fix `transition_to OPTUNA_BruteForce does not correspond to any node in this GenerationStrategy` in exact-SOBOL/AUTO mode.
- [x] Replace blue sparklines with real Plotly charts: legend right, labelled English axes, hover, clickable legend to show/hide models, multiple runs per model.
- [x] Add real MNIST, Fashion-MNIST and CIFAR-10 CNN families with `conv_layers` as a hyperparameter.
- [x] Replace model structure with a `model.summary()`-style HTML table.
- [x] Reduce page clutter: removed the extra boxes, kept examples visible, widened cards and tables.
- [ ] Investigate/fix repeated new tqdm lines after updates.
- [ ] Expand abstract problem groups (`cheap_local`, low/high dimensional, expensive, etc.) using parameter structure, measured runtimes and curve behaviour.
- [ ] Make AUTO selection explanations always explicit in English with the matched class and evidence.
- [ ] Add clickable per-model score breakdown on the Problem classes bars.
- [ ] Add spider/radar charts for model strengths and weaknesses from measured data.
- [ ] Make example images (especially the animated 3D heat field) click-to-enlarge.
- [ ] Add known-optimum distance for problems where the true optimum is known.
- [ ] Add more real test classes for local and HPC comparison.

## Notes
- Alpine root filesystem is read-only; packages must be installed in the Docker image, not live.
- Prefer Python 3.12/3.13 for OmniOpt; Python 3.14 has no usable botorch/ax stack.
- Do not overwrite real measurement files while an HPC/local run is active.
