# GUI meta-job progress

Updated: 2026-12-06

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
- [ ] Static checks: `flake8`, `ruff`, `bandit`, Python tests, PHP/JS where the
      sandbox allows it.
- [ ] Host validation: browser, PHP syntax, real Ax run, real live-share.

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
