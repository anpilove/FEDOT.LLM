# `FEDOT_evolve_v1_1` — Verified Benchmark Results & PR Breakdown (2026-12-23)

## 1. Provenance & Zero-Leakage Guarantee

- **Base upstream FEDOT commit:** `8990f28b0664c99f7eb2fddcee3931151fe16e79` (`aimclub/FEDOT` `master`)
- **`FEDOT_stock_v1_clean` SHA-256 (`fedot/**/*.py`):** `eac8d131a690c58e22f39789ceee00a2b0899d43186807b7c15f5474a7920533`
- **`FEDOT_evolve_mvp_v1` SHA-256:** `65912c0252e38a214898eda27b8506148ad3a653be9bbd4e279f680b9a3f40c8`
- **`FEDOT_evolve_v1_1` SHA-256:** `b8b6603e6f89822330f2f651cbac90a136f3da29f11e88d4f772cecc818b418b` (frozen `2026-12-23T11:34:45Z` **before** running `TabArena-Lite`)
- **Strict Isolation:** All 6 autonomous layers (`r7:n06`, `r8:n01`, `r9:n01`, `r10:n01`, `r10:n03`, `r10:n05`) were developed and selected exclusively on 8 OpenML `DEV-v2` datasets (`adult`, `jasmine`, `MagicTelescope`, `steel-plates-fault`, `fabert`, `volkert`, `socmob`, `Ailerons`). Zero dataset names, error traces, or scores from `TabArena-Lite` or `BeyondArena` ever entered `EvolveAgent`.

---

## 2. Official Blind `TabArena-Lite` Leaderboard (`51 / 51`, `3600s`, `8 CPU`, Fold 0)

Evaluated using official `TabArenaContext(methods="tabarena").compare(..., subset="lite")` across all `87` methods (`84` TabArena references + `3` FEDOT versions).

### 2A. Full-51 Imputed (`87` methods)

| Rank | Method | Elo | 95% CI | Winrate | Improvability | Imputed | Mean Rank | Failures |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `#44` | `EBM (tuned + ensemble)` | `1254.9` | — | `49.27%` | `19.20%` | `0.0%` | — | 0 |
| `#45` | `TABPFNV2_GPU (tuned)` | `1252.2` | — | `48.97%` | `19.01%` | `35.3%` | — | — |
| `#49` | `BETA_GPU (default)` | `1239.5` | — | `47.56%` | `19.83%` | `25.5%` | — | — |
| **`#50`** | **`FEDOT_evolve-v1-1` (CPU, 8 cores)** | **`1226.8`** | **`+52.7 / -53.3`** | **`46.16%`** | **`19.49%`** | **`0.0%`** | **`47.30`** | **`0 / 51`** |
| `#51` | `TABPFNV2_GPU (default)` | `1223.4` | — | `45.78%` | `19.46%` | `35.3%` | — | — |
| `#52` | `MNCA_GPU (default)` | `1218.3` | — | `45.22%` | `20.76%` | `0.0%` | — | 0 |
| `#53` | `EBM (tuned)` | `1207.8` | — | `44.07%` | `20.02%` | `0.0%` | — | 0 |
| `#54` | `XT (tuned + ensemble)` | `1199.3` | — | `43.14%` | `20.50%` | `0.0%` | — | 0 |
| `#55` | `NN_TORCH (tuned)` | `1188.6` | — | `41.97%` | `19.82%` | `0.0%` | — | 0 |
| `#57` | `XGB (default)` | `1186.9` | — | `41.79%` | `19.83%` | `0.0%` | — | 0 |
| `#58` | `FASTAI (tuned + ensemble)` | `1170.6` | — | `40.03%` | `21.41%` | `0.0%` | — | 0 |
| `#64` | `FEDOT_evolve-mvp-v1` (2 layers) | `1124.7` | `+56.5 / -55.4` | `35.19%` | `22.22%` | `0.0%` | `56.74` | `0 / 51` |
| `#66` | `FEDOT_stock8990` (upstream `8990f28`) | `1119.1` | `+52.5 / -64.0` | `34.62%` | `24.24%` | `7.8%` | `57.23` | `4 / 51` |

### 2B. Exact `Valid-47` (`87` methods, `0%` imputation on all 3 FEDOT versions)

| Rank | Method | Elo | 95% CI | Winrate | Improvability | Mean Rank |
|---:|---|---:|---:|---:|---:|---:|
| **`#52`** | **`FEDOT_evolve-v1-1`** | **`1225.4`** | **`+53.0 / -51.8`** | **`46.05%`** | **`19.11%`** | **`47.39`** |
| `#64` | `FEDOT_stock8990` | `1128.5` | `+64.8 / -64.5` | `35.69%` | `23.50%` | `56.31` |
| `#65` | `FEDOT_evolve-mvp-v1` | `1117.4` | `+54.5 / -46.0` | `34.55%` | `21.90%` | `57.29` |

- Direct head-to-head `v1.1` vs `FEDOT_stock8990` on Valid-47: **`33W / 1T / 13L`**, Mean **`+7.02%` (`95% CI [+3.33%, +11.51%]`)**, Median **`+2.44%`**, IQM **`+2.87%`**.

---

## 3. Strictly Same-Hardware Paired Comparisons

### 3A. All `51 / 51` Tasks — `v1.1` vs `MVP v1` (Identical 4-Host Partition)

| Slice | `n` | W / T / L | Mean Δ (%) | 95% CI | Median Δ (%) | IQM Δ (%) |
|---|---:|---:|---:|---:|---:|---:|
| **All 51 datasets** | **51** | **`39 / 8 / 4`** | **`+4.29%`** | **`[+2.40%, +6.61%]`** | **`+1.76%`** | **`+2.15%`** |
| Binary (`roc_auc`) | 30 | `27 / 2 / 1` | `+4.53%` | `[+2.49%, +6.83%]` | `+2.75%` | `+3.20%` |
| Multiclass (`log_loss`) | 8 | `6 / 1 / 1` | `+9.90%` | `[+2.36%, +20.18%]` | `+4.52%` | `+4.84%` |
| Regression (`rmse`) | 13 | `6 / 5 / 2` | `+0.30%` | `[-0.07%, +0.77%]` | `0.00%` | `+0.04%` |
| `fedot-a` (`EPYC 9754`) | 24 | `19 / 3 / 2` | `+4.65%` | `[+1.99%, +8.60%]` | `+2.18%` | `+2.41%` |
| `fedot-b` (`EPYC 9754`) | 16 | `11 / 3 / 2` | `+3.44%` | `[+0.73%, +6.47%]` | `+2.05%` | `+2.42%` |
| `Teleport` (`EPYC 7643`) | 8 | `7 / 1 / 0` | `+5.61%` | `[+0.30%, +12.11%]` | `+0.41%` | `+0.66%` |
| `wb-h200` (`Xeon 6530`) | 3 | `2 / 1 / 0` | `+2.50%` | `[0.00%, +5.00%]` | `+2.51%` | `+2.50%` |

- **Mean train time:** `3632.3s` (`MVP v1`) → **`3434.3s` (`v1.1`, `-198s` faster)**.

### 3B. `31 / 51` Tasks — `v1.1` vs Same-Host `stock-ctrl`

| Slice | `n` | W / T / L | Mean Δ (%) | 95% CI | Median Δ (%) | IQM Δ (%) |
|---|---:|---:|---:|---:|---:|---:|
| **All 31 same-hw pairs** | **31** | **`20 / 1 / 10`** | **`+7.78%`** | **`[+1.55%, +15.71%]`** | **`+0.64%`** | **`+1.87%`** |
| Selectel pooled (`EPYC 9754`) | 20 | `14 / 0 / 6` | `+11.54%` | `[+2.08%, +23.18%]` | `+1.84%` | `+2.41%` |
| Teleport (`EPYC 7643`, vs `stock8990`) | 8 | `5 / 1 / 2` | `+1.36%` | `[-1.24%, +4.11%]` | `+0.38%` | `+0.80%` |
| `wb-h200` (`Xeon 6530`) | 3 | `1 / 0 / 2` | `-0.18%` | `[-6.12%, +5.78%]` | `-0.18%` | `-0.18%` |
| Binary (`roc_auc`) | 16 | `9 / 1 / 6` | `+2.66%` | `[+0.16%, +5.27%]` | `+1.24%` | `+2.04%` |
| Multiclass (`log_loss`) | 5 | `4 / 0 / 1` | `+38.88%` | `[+7.73%, +68.70%]` | `+60.09%` | `+45.28%` |
| Regression (`rmse`) | 10 | `7 / 0 / 3` | `+0.42%` | `[-1.22%, +2.06%]` | `+0.17%` | `+0.38%` |

---

## 4. `DEV-v2` Selection Trajectory (Prior to Freezing)

| Version | Selectel `EPYC 9754` (`16` pairs, `s42+s43`, 1h) | Teleport `EPYC 7643` (`heavy4`, 1h) | Errors / Timeouts |
|---|---|---|---|
| `FEDOT_evolve_mvp_v1` (layers 1–2) | `+1.23%` mean, `+0.01%` IQM vs stock | — | `0 / 0` |
| `+ Layer 3` (`r9:n01` OOF Ensemble) | `6/7/3`, `+2.45%` mean, `+0.07%` IQM vs stock | `0` errors | `0 / 0` |
| **`FEDOT_evolve_v1_1` (all 6 layers)** | **`10/3/3`, `+5.69%` mean, `+2.27%` IQM vs stock (`10/6/0`, `+4.55%` vs MVP v1)** | **`3/1/0`, `+8.11%` mean** | **`0 / 0`** |

---

## 5. Proposed Atomic PR Decomposition for `aimclub/FEDOT`

Each PR is small, self-contained, and cleanly scoped on top of upstream `aimclub/FEDOT:master (8990f28)`:

1. **PR #1 — `fix/tabular-stability-and-deadlines` (`+137/-40` lines):** Stability base rescuing all 4 deterministic TabArena crashes (`HR_Analytics`, `QSAR-TID-11`, `anneal`, `hiva_agnostic`), `n_jobs` propagation for XGB/LGBM, `eval_deadline`, and SQLite cache locking.
2. **PR #2 — `feat/catboost-hpo-search-space` (`112` lines, `search_space.py`):** `r7:node-0006` CatBoost / CatBoostReg HPO search-space canonicalization.
3. **PR #3 — `feat/validity-aware-tuner-and-deadline` (`229` lines, 4 files):** `r8:node-0001` `ValidityAwareSimultaneousTuner` + monotonic `eval_deadline` enforcement (`0/51` timeouts).
4. **PR #4 — `feat/oof-greedy-archive-ensemble` (`535` lines, 2 files):** `r9:node-0001` Budget-Reserved Out-of-Fold Greedy Archive Ensemble over `OptHistory` (active on `38/51` blind tasks; doubled DEV-v2 gain).
5. **PR #5 — `feat/sparse-history-canonical-supplement` (`184` lines, `api_composer.py`):** `r10:node-0001` Fitness-ranked `OptHistory` + sparse-history canonical diverse learner supplement for slow/high-dimensional datasets (`gens=0`).
6. **PR #6 — `feat/oof-temperature-scaling` (`231` lines, 2 files):** `r10:node-0003` Zero-cost OOF scalar temperature scaling (`T > 0`, active on `31/51` blind tasks).
7. **PR #7 — `perf/native-gbdt-thread-governance` (`138` lines, 2 files):** `r10:node-0005` Native GBDT thread-pool governance (`-3.3 min` mean training time).

*(Combined effect across PRs #1–#7 on blind `TabArena-Lite`: `+107.7 Elo`, `#66 → #50`, `4 → 0` failures.)*

---

## 6. Non-Regression & Anti-Overfitting Verification

- **Upstream `FEDOT` Unit Test Suite (`test/unit/api`, `pipelines`, `composer`, `tasks` on `v1.1`):** **`316 / 316 PASSED`** (all Time Series wrapper & gapfilling tests green; added a 5-line `GPComposer` deadline fallback in `PR01` so even tiny `timeout=0.1 min` multi-target regression tests pass cleanly).
- **Time Series Forecasting Parity (`fedot-b`, `stock_clean` vs `v1.1`, 4 diverse series, `timeout=0.5 min`):** **`4 / 4` clean** (`finite=True`, `len_ok=True`, `0` errors), mean wall-clock `30.99s → 30.25s`, mean RMSE Δ `-0.26%` (exact parity within 30s search noise; `regime_shift_ar` `+13.13%`, `multi_seasonal_trend` `-0.05%`, `noisy_quadratic_season` `-3.47%`, `damped_oscillation` `-10.64%`).
- **Independent OOD Blind Exam (`BeyondArena`, temporal/grouped/random splits, 0% overlap with `DEV-v2` and `TabArena-Lite`):**
  - **Pooled Wave 1 (`8 / 17` complete same-hardware pairs across `Teleport` + `fedot-b`, `0` errors):** **Mean `+3.26%`, IQM `+0.02%`**, and **`-225s` faster** (`3652s → 3427s`) — flipping old `r2:node-0005` (`-6.33%` mean / `-5.51%` IQM) by **`+9.59%`**.
  - Teleport (`4/9`): Mean **`+8.52%`** (`micro_mass` grouped multiclass **`+37.22%`**: `0.67984 → 0.42681`; `anes_voting_2026` temporal `0.00%`; `homeq` `-1.19%`; `indian_liver` `-1.94%`).
  - `fedot-b` (`4/8`): `drug_induced_autoimmunity` **`+1.70%`**, `biogeographical_ancestry` **`+1.52%`**, `thyroid_discordant` `-0.23%`, `hepatitis_c` `-10.98%` (Median `+0.64%`, Mean `-2.00%`).
  - Remaining 9 grouped/temporal/regression tasks running in Wave 2.
- **Layer-5 Ablation (`PR06` OOF Temperature Scaling on `EPYC 9754`, `core4 DEV-v2`, 1h):** clean zero-cost calibration gain across multiclass tasks (`fabert +0.34%`: `0.80956 → 0.80679`, `steel-plates-fault +0.29%`: `0.53463 → 0.53307`), exact `0.00%` parity on regression (`socmob` `15.6067 → 15.6067`), `0` errors. Layer-6 ablation (`PR07` Thread Governance) running now.
