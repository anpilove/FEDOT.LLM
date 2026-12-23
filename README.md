# FEDOT.LLM — EvolveAgent

**EvolveAgent** is an autonomous evolutionary research & engineering agent that profiles the [FEDOT](https://github.com/aimclub/FEDOT) AutoML framework, generates architectural and algorithmic improvements from literature and runtime diagnostics, filters them through deterministic runtime & dead-code gates plus an independent fail-closed LLM auditor, and verifies candidates on strictly isolated same-hardware DEV benchmarks before blind evaluation.

---

## Verified Headline Results (`FEDOT_evolve_v1_1`)

All 6 algorithmic layers of `FEDOT_evolve_v1_1` (frozen SHA-256 `b8b6603e6f898223...`) were discovered autonomously by `EvolveAgent` strictly on 8 OpenML DEV datasets — with **zero visibility** into `TabArena-Lite` datasets, names, metrics, or logs.

### Official Blind `TabArena-Lite` (`51 / 51` datasets, `3600s`, `8 CPU`, Fold 0; vs `84` official configs / `42` official model families)

| FEDOT Version | Family Rank (`43` families) | Full Config Rank (`85` configs) | Elo (95% CI) | Winrate | Improvability | Valid-47 Elo (`0%` imp.) | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FEDOT_stock8990` (upstream `8990f28`) | `#37 / 43` | `#64 / 85` | `1119.1` (`+52.5/-64.0`) | `34.62%` | `24.24%` | `1128.5` | `4 / 51` |
| `FEDOT_evolve-mvp-v1` (stability + tuner) | `#37 / 43` | `#63 / 85` | `1124.7` (`+56.5/-55.4`) | `35.19%` | `22.22%` | `1117.4` | `0 / 51` |
| **`FEDOT_evolve-v1-1` (full 6-layer stack)** | **`#32 / 43` (`+5`)** | **`#50 / 85` (`+14`)** | **`1226.8` (`+107.7`)** | **`46.16%`** | **`19.49%`** | **`1225.4` (`+96.9`)** | **`0 / 51`** |

- **Non-regression & OOD:** **`316 / 316`** upstream FEDOT unit tests green; **`4 / 4`** Time Series forecasting parity (`0` errors); **`8 / 17`** independent `BeyondArena` OOD Wave 1 Mean `+3.26%`, `0` errors (`-3.7 min` faster than stock).

- **Methods overtaken on official `TabArena-Lite` (8-core CPU, 1h):** `TABPFNV2_GPU (default)` (`#51`), `MNCA_GPU (default)` (`#52`), `EBM (tuned)` (`#53`), `XT (tuned + ensemble)` (`#54`), `NN_TORCH (tuned)` (`#55`), `XGB (default)` (`#57`), `FASTAI (tuned + ensemble)` (`#58`).
- **Strictly same-hardware `51 / 51` (`v1.1` vs `MVP v1`):** **`39W / 8T / 4L`**, Mean **`+4.29%`** (`95% CI [+2.40%, +6.61%]`), IQM **`+2.15%`**, positive across Binary (`27/2/1`, `+4.53%`), Multiclass (`6/1/1`, `+9.90%`), and Regression (`6/5/2`, `+0.30%`), and **`3.3 min` faster** on average (`3434s` vs `3632s`).
- **Strictly same-hardware `31 / 31` (`v1.1` vs `stock-ctrl`):** **`20W / 1T / 10L`**, Mean **`+7.78%`** (`95% CI [+1.55%, +15.71%]`), IQM **`+1.87%`**, positive across all 3 task types.

---

## System Architecture

```mermaid
flowchart TD
    A["Current Champion FEDOT"] --> B["DEV Profiler (X-ray: stage timings, gens, HPO valid/total)"]
    R["AutoMLRadar (arXiv + OpenAlex, zero-leakage filter)"] --> C
    M["Harness Memory + Anonymized DEV Feedback"] --> C
    B --> C["EvolveAgent Generator (DeepSeek v4.1 Flash)"]
    C --> D["Stage 0 Gate: Import, Unfit, NaN/Unseen, OOF-align, TS + sys.settrace Wiring Gate"]
    D -->|FAIL| M
    D -->|PASS| E["Fail-Closed L0 Audit (Independent Second Family: GPT-4.1-mini)"]
    E -->|BLOCK| M
    E -->|PASS| F["Orthogonal Auto-Stacker (compose non-overlapping patches)"]
    F --> G["Same-Hardware Cluster DEV Verification (1h x 16 pairs)"]
    G --> H{"Strict Promotion Gate (0 err, 0 TO, Mean >= +0.25%, IQM >= 0%)"}
    H -->|REJECT| M
    H -->|PROMOTE| I["Freeze New Champion (SHA-256) -> Next Round"]
    I -.->|"Frozen & Blind (never fed back!)"| J["Blind Evaluation: TabArena-Lite 51/51 + BeyondArena OOD + TS"]
```

### Key Safeguards Against Overfitting & Silent Failures
1. **Hard Data Isolation (`dataset_registry.json` + `assert_no_leakage`):** Blind benchmark tiers (`TabArena-Lite`, `sealed_mvp_1h` / `BeyondArena`) are strictly blocked from prompts, literature queries, and campaign feedback.
2. **Stage 0 Behavioral & `sys.settrace` Wiring Gate (`wiring_gate.py`):** Every generated patch must pass real `Fedot.fit()` / `predict_proba()` / `unfit()` / unseen-category+NaN / Time-Series smoke checks AND prove via `sys.settrace` that new modules and added executable lines actually execute on the production fit path (eliminating dead/unwired code).
3. **Dual-Family Fail-Closed L0 Audit (`auditor.py`):** An independent model family (`openai/gpt-4.1-mini`) audits every diff for data leakage, hardcoded dataset logic, timeout violations, and OOF row-alignment bugs.
4. **Same-Hardware Paired Promotion (`campaign.py`):** Candidates are evaluated strictly against the current champion on identical CPU hardware (`0` errors, `0` timeouts, positive Mean & IQM, bounded worst-case regression) before promotion.

---

## Autonomous Improvements Discovered in `FEDOT_evolve_v1_1`

| Layer | Patch | Target Files in FEDOT | Mechanism | Production Telemetry (`TabArena-Lite 51/51`) |
|---:|---|---|---|---|
| 0 | Stability Base | `data_types.py`, `boostings_implementations.py`, `gp_composer.py`, `data_objective_eval.py`, `base_cache_db.py`, `pipeline.py` | Fixes 4 deterministic TabArena crashes (`HR_Analytics`, `QSAR-TID-11`, `anneal`, `hiva_agnostic`), `n_jobs`, `eval_deadline`, SQLite locking | `47/51 → 51/51` (`0` failures) |
| 1 | `r7:node-0006` | `search_space.py` | CatBoost / CatBoostReg HPO search-space canonicalization | Eliminates invalid HPO parameter combinations |
| 2 | `r8:node-0001` | `validity_tuner.py`, `tuner_builder.py`, `api_composer.py`, `main.py` | `ValidityAwareSimultaneousTuner` + monotonic `eval_deadline` | `0 / 51` timeouts |
| 3 | `r9:node-0001` | `oof_ensemble.py`, `api_composer.py` | **Budget-Reserved OOF Greedy Archive Ensemble over `OptHistory`** | Assembled on **`38 / 51` (`74.5%`)** blind tasks |
| 4 | `r10:node-0001` | `api_composer.py` | Fitness-ranked `OptHistory` + sparse-history canonical diverse supplement (`gens=0`) | Activated on slow/wide tasks (`3 / 51`, e.g. `Bioresponse +7.31%`) |
| 5 | `r10:node-0003` | `calibration.py`, `oof_ensemble.py` | Zero-cost OOF Temperature Scaling (`T > 0`) | Applied on **`31 / 51` (`60.8%`)** blind tasks |
| 6 | `r10:node-0005` | `thread_governance.py`, `data_objective_eval.py` | Native GBDT thread-pool governance (prevents oversubscription) | `-3.3 min` mean train time (`3632s → 3434s`) |

---

## Quickstart

### Prerequisites
- Python `3.11+` (`uv` or `.venv`)
- `OPENROUTER_API_KEY` in `.env`
- Target `FEDOT` checkout (`--fedot-root`)

### Run a Single `EvolveAgent` Round (Local DEV Screening + L0 Audit)
```bash
python -u -m fedotllm.evolve_agent \
  --run runs/evolve_round_demo \
  --agent-type evolve \
  --mode general \
  --suite openml_v2 \
  --fedot-root .runtime/FEDOT_evolve_v1_1_frozen \
  --model deepseek/deepseek-v4.1-flash \
  --auditor-model openai/gpt-4.1-mini \
  --drafts 5 --waves 3 --fast-only-gate --cpus 4 --max-cost 2.0
```

### Run a Continuous Multi-Round Autonomous Campaign (with Parallel SSH Cluster Evaluation)
```bash
python -u tools/evolve_campaign.py \
  --campaign-dir runs/campaign_autonomous \
  --fedot-root .runtime/FEDOT_evolve_v1_1_frozen \
  --max-rounds 4 --max-cost 8.0 --max-stale-rounds 2 \
  --ssh-host fedot-b,fedot-a --ssh-config ~/.ssh/fedot-1223.conf \
  --baseline-results-dir path/to/s42_baseline,path/to/s43_baseline \
  --eval-budget 3600 --eval-seeds 42,43
```
Create `runs/campaign_autonomous/STOP` at any time for a graceful stop after the active round.

### Run Unit Tests
```bash
pytest -q
```
*(Current status: `77 passed, 4 skipped`.)*

---

## Repository Map

| Path | Purpose |
|---|---|
| `fedotllm/evolve_agent/agent.py` | Core evolutionary hypothesis generator, patch application, and archive loop |
| `fedotllm/evolve_agent/evaluator.py` | Stage 0 behavioral/TS/OOF smoke checks and fast DEV evaluation |
| `fedotllm/evolve_agent/wiring_gate.py` | `sys.settrace` Stage 0 dead-code & unwired-module execution detector |
| `fedotllm/evolve_agent/auditor.py` | Independent second-family fail-closed L0 LLM code auditor |
| `fedotllm/evolve_agent/campaign.py` | Continuous multi-round `AutonomousCampaign`, orthogonal Auto-Stacker, promotion gate, and leakage guard |
| `fedotllm/evolve_agent/radar.py` & `literature.py` | Zero-leakage `AutoMLRadar` (arXiv + OpenAlex API literature discovery) |
| `fedotllm/evolve_agent/harness_memory.py` | Structured persistent failure/success memory across rounds |
| `fedotllm/evolve_agent/profiler.py` | Runtime stage & HPO diagnostic profiler for FEDOT |
| `tools/evolve_campaign.py` | CLI driver for continuous local + remote SSH cluster campaigns |
| `tools/run_tabarena_fedot.py` & `fedotllm/evolve_bench/tabarena_system.py` | Official `TabArena-Lite` 1-hour runner and adapter |
| `dataset_registry.json` | Tiered dataset registry enforcing DEV vs Blind Exam isolation |
| `docs/RESULTS_V1_1.md` | Full TabArena-Lite v1.1 tables, same-hardware CIs, and PR breakdown |
| `tests/` | Unit & contract tests for EvolveAgent, wiring gate, campaign controller, and auditor |
