# Atomic Pull Request Plan (`aimclub/FEDOT` + `aimclub/FEDOT.LLM`)

All 7 `aimclub/FEDOT` patches in this directory (`PR01`–`PR07`) have been verified to apply cleanly in sequence onto pure upstream `aimclub/FEDOT:master` (`8990f28b0664c99f7eb2fddcee3931151fe16e79`), reproducing our frozen champion **`FEDOT_evolve_v1_1`** (`SHA-256 b8b6603e6f898223...`) with **zero code diff**.

> **Cumulative blind `TabArena-Lite` (`51/51`, `3600s`, `8 CPU`, Fold 0) trajectory across these PRs:**
> - Upstream `master (8990f28)`: `#66 / 87`, Elo `1119.1`, `4` failures (`7.8%` imputed), improvability `24.24%`
> - After PR #1–#3 (`MVP v1`): `#64 / 87`, Elo `1124.7`, `0` failures (`0.0%`), improvability `22.22%`
> - After PR #1–#7 (`v1.1`): **`#50 / 87` (`+16` places), Elo `1226.8` (`+107.7 Elo`), `0` failures, improvability `19.49%`** (Valid-47: `#64 → #52`, **`+96.9 Elo`**; same-hw `51/51` vs MVP v1: `39W/8T/4L`, `+4.29%`, `95% CI [+2.40%, +6.61%]`; same-hw `31/31` vs stock-ctrl: `20W/1T/10L`, `+7.78%`, `95% CI [+1.55%, +15.71%]`).

---

## PR #1 — `fix/tabular-stability-and-deadlines`
- **Patch:** `PR01_tabular_stability_and_deadlines.patch` (`+137/-40` lines, 10 files)
- **Title:** `fix: tabular stability, n_jobs propagation, eval_deadline, and SQLite cache safety`
- **Problem & Solution:** Fixes 4 deterministic tabular failure modes (categorical/string column typing in `data_types.py`, preprocessing transformations, `n_jobs` propagation in boosting implementations, strict evaluation deadline in `GPComposer` / `DataObjectiveEvaluate`, and SQLite cache lock handling under concurrent workers).
- **Evidence:** Rescues all `4 / 4` deterministic crashes of stock FEDOT on blind `TabArena-Lite` (`HR_Analytics_Job_Change_of_Data_Scientists`, `QSAR-TID-11`, `anneal`, `hiva_agnostic`) → **`47/51 → 51/51` (`0` failures)**.

---

## PR #2 — `feat/catboost-hpo-search-space`
- **Patch:** `PR02_catboost_hpo_search_space.patch` (`112` lines, 1 file: `fedot/core/pipelines/tuning/search_space.py`)
- **Origin:** Autonomous `EvolveAgent` Round 7 (`r7:node-0006`)
- **Title:** `feat(tuning): canonicalize CatBoost/CatBoostReg HPO search space`
- **Problem & Solution:** Stock CatBoost HPO proposes incompatible parameter combinations (e.g., `bootstrap_type` / `subsample` / `max_bin` conflicts) that silently fail during tuning and waste trial budget. Canonicalizes the CatBoost/CatBoostReg parameter space so sampled trials are valid and productive.
- **Evidence:** Increases HPO valid-trial ratio on DEV-v2; combined with PR #3 (`MVP v1`) achieves `0` timeouts across all `51/51` TabArena-Lite tasks and `+8.06%` mean error reduction on Selectel same-hardware (`n=20`).

---

## PR #3 — `feat/validity-aware-tuner-and-deadline`
- **Patch:** `PR03_validity_aware_tuner_and_deadline.patch` (`229` lines, 4 files: `validity_tuner.py`, `tuner_builder.py`, `api_composer.py`, `main.py`)
- **Origin:** Autonomous `EvolveAgent` Round 8 (`r8:node-0001`)
- **Title:** `feat(tuning): add ValidityAwareSimultaneousTuner with monotonic evaluation deadline`
- **Problem & Solution:** Enforces a strict monotonic budget deadline during hyperparameter tuning and guards against invalid/stalled tuner trials, preventing post-timeout overruns while preserving the best verified pipeline.
- **Evidence:** Eliminates wall-clock timeout overruns (`0/16` timeouts on 1h DEV-v2, `0/51` on 1h TabArena-Lite); `MVP v1` (`PR #1–#3`) reduces TabArena-Lite improvability from `24.24% → 22.22%`.

---

## PR #4 — `feat/oof-greedy-archive-ensemble`
- **Patch:** `PR04_oof_greedy_archive_ensemble.patch` (`535` lines, 2 files: `fedot/core/composer/oof_ensemble.py`, `fedot/api/api_utils/api_composer.py`)
- **Origin:** Autonomous `EvolveAgent` Round 9 (`r9:node-0001`)
- **Title:** `feat(composer): add budget-reserved OOF greedy archive ensemble over OptHistory`
- **Problem & Solution:** Stock FEDOT discards all non-winning pipelines evaluated during evolution and deploys only a single final pipeline. Adds a strictly aligned, out-of-fold Caruana-style greedy ensemble over diverse historical pipelines from `OptHistory`, executing strictly inside a bounded budget reserve with monotonic deadline fallback (keeps the single best model whenever blending does not improve OOF score).
- **Evidence:**
  - **Isolated on 1h DEV-v2 (`16` Selectel pairs):** doubled mean gain over stock vs `MVP v1` (`+1.23% → +2.45%`, `W/T/L 6/7/3`, `0` errors).
  - **Production telemetry on blind `TabArena-Lite`:** assembled `2–4` members on **`38 / 51` (`74.5%`)** datasets and safely fell back to single-best on `13 / 51`; primary driver of the **`+102.1 Elo` jump** (`1124.7 → 1226.8`).

---

## PR #5 — `feat/sparse-history-canonical-supplement`
- **Patch:** `PR05_sparse_history_canonical_supplement.patch` (`184` lines, 1 file: `fedot/api/api_utils/api_composer.py`)
- **Origin:** Autonomous `EvolveAgent` Round 10 (`r10:node-0001`)
- **Title:** `feat(composer): rank OptHistory by fitness and supplement sparse histories with canonical learners`
- **Problem & Solution:** On wide/slow tabular datasets where evolution finishes with `gens=0` or a sparse `OptHistory`, the OOF ensemble receives fewer than 2 diverse candidates. Ranks archive candidates by fitness and, when history is sparse, supplements the OOF pool with canonical diverse preset learners within the reserved budget.
- **Evidence:** Unlocked `+15–17%` gains on wide multiclass DEV-v2 tasks (`volkert`, `fabert`, 5/5 across hosts/seeds) and triggered on `3 / 51` slow/wide blind TabArena-Lite datasets (e.g., `Bioresponse` error reduced by **`+7.31%`** vs `MVP v1`).

---

## PR #6 — `feat/oof-temperature-scaling`
- **Patch:** `PR06_oof_temperature_scaling.patch` (`231` lines, 2 files: `fedot/core/pipelines/calibration.py`, `fedot/core/composer/oof_ensemble.py`)
- **Origin:** Autonomous `EvolveAgent` Round 10 (`r10:node-0003`)
- **Title:** `feat(calibration): add zero-cost OOF scalar temperature scaling to OOFGreedyEnsemble`
- **Problem & Solution:** Fits a single positive scalar temperature `T > 0` minimizing out-of-fold log-loss on ensemble/model probabilities (negligible compute cost, strictly out-of-fold to prevent overfitting), applying it only when OOF log-loss strictly improves.
- **Evidence:** Activated on **`31 / 51` (`60.8%`)** blind TabArena-Lite tasks; contributed to multiclass `log_loss` jumping `+9.90%` (`6W/1T/1L`) vs `MVP v1` and `+38.88%` (`4W/0T/1L`) vs same-hardware stock.

---

## PR #7 — `perf/native-gbdt-thread-governance`
- **Patch:** `PR07_native_gbdt_thread_governance.patch` (`138` lines, 2 files: `fedot/core/pipelines/tuning/thread_governance.py`, `fedot/core/optimisers/objective/data_objective_eval.py`)
- **Origin:** Autonomous `EvolveAgent` Round 10 (`r10:node-0005`)
- **Title:** `perf(tuning): govern native GBDT thread pools to eliminate CPU oversubscription`
- **Problem & Solution:** Prevents CatBoost / LightGBM / XGBoost / OpenMP thread pools from oversubscribing available cores during nested CV/tuning evaluation.
- **Evidence:** Reduced mean 1-hour training wall-clock time across all `51 / 51` blind `TabArena-Lite` tasks by **`-198s` (`-3.3 min`: `3632.3s → 3434.3s`)** while leaving more effective search/fit budget within the 1-hour cap.

---

## PR #8 (in `aimclub/FEDOT.LLM`) — `feat/evolve-agent-mvp` (Fresh Start from `origin/main`)
- **Title:** `feat(evolve_agent): autonomous evolutionary agent MVP with wiring gate, L0 audit, AutoMLRadar, and continuous campaign controller`
- **Scope:** Clean fresh-start branch from `origin/main` containing only tested production modules (`fedotllm/evolve_agent/*`, `tools/evolve_campaign.py`, `tools/run_tabarena_fedot.py`, `fedotllm/evolve_bench/tabarena_system.py`, `dataset_registry.json`, `tests/` [`73 passed`], rewritten `README.md` with architecture diagram, and `docs/RESULTS_V1_1.md`), without legacy `dev` clutter.
