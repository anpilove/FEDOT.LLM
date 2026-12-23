# EvolveAgent (Autonomous AutoML Scientist for FEDOT)

**EvolveAgent** autonomously diagnoses and upgrades **FEDOT** (`fedot/`) in a closed research loop:

`Profile stock FEDOT -> Research & Hypothesize -> Patch -> Fail-Closed L0 CodeAuditor -> Scope-Routed Stage 0 (Tabular + TS) -> Same-Hardware 1h Multi-Seed Verification -> Feedback Memory`

## Core Architecture

| Module | Responsibility |
|---|---|
| `agent.py` | AIDE + MAP-Elites orchestrator (`draft`, `improve`, `combine`, `debug`), sprint-level API error isolation, anonymous feedback ingestion |
| `provider.py` | OpenRouter client with TabArena/sealed-benchmark prompt leakage firewall and automatic upstream-provider 403 failover (`provider.ignore`) |
| `auditor.py` | Independent second-model fail-closed L0 CodeAuditor (`openai/gpt-4.1-mini` default; `PASS` / `BLOCK` / `AUDIT_ERROR`; checks gaming, leakage, OOF alignment, lifecycle contracts, wall-clock overrun risk) |
| `wiring_gate.py` | `sys.settrace` Stage 0 dead-code & unwired-module execution detector on real `Fedot.fit()` |
| `campaign.py` | Checkpointed continuous multi-round `AutonomousCampaign` controller, orthogonal Auto-Stacker, strict same-hardware promotion gate, and `dataset_registry.json` leakage guard |
| `scope.py` | Repository-aware AST reverse-import impact analyzer (`ts_only`, `categorical_only`, `classification_only`, `regression_only`, `tabular_only`, `core_shared`) |
| `evaluator.py` | Stage 0 contract smoke (DataFrame unseen categories + NaNs, pure `np.ndarray`, `unfit()` lifecycle, OOF alignment, `ts_forecasting` non-regression smoke) + DEV evaluation |
| `dev_suite.py` | Clean `openml_v2` 8-dataset DEV suite (`adult`, `jasmine`, `MagicTelescope`, `steel-plates-fault`, `fabert`, `volkert`, `socmob`, `Ailerons`; 0% overlap with TabArena or `sealed_mvp_1h`) with verified dataset traits |
| `dev_worker.py` | Subprocess-isolated worker with telemetry instrumentation and default `use_operations_cache=False, use_predictions_cache=False` disk-exhaustion protection |
| `archive.py` | Solution archive, MAP-Elites niches, meta-scratchpad memory, fail-closed auditor filtering |
| `harness_memory.py` | Gated Harness Self-Improvement: verifier-grounded weakness mining, bounded skill cards (`max=8`), additive L0 auditor rules (`max=5`), versioned snapshots with rollback, and FEDOT/GOLEM custom `optimization_strategy` extension map |
| `literature.py` | Live `arXiv` + `OpenAlex` scientific literature search (`search_arxiv`, `read_arxiv_paper`, `search_scientific_web`) with strict TabArena/BeyondArena firewall |
| `radar.py` | Continuous AutoML Research & Ecosystem Radar (`AutoMLRadar`): deduplicated `arXiv` (`cs.LG/stat.ML/cs.AI`) + `OpenAlex` + ML library GitHub releases (`CatBoost`, `LightGBM`, `XGBoost`, `Optuna`, `AutoGluon`, `FLAML`, `scikit-learn`) |
| `profiler.py` | Stock FEDOT X-ray profiler (stage timings, GP generations, HPO valid/invalid ratio & error samples, final pipeline) |

## Empirically Calibrated Evaluation Protocol (MVP)

1. **Short local tests (`Stage 0` + fast DEV) are contract & activation gates ONLY** — 900s DEV does not reliably rank 3600s outcomes (`Spearman ρ = -0.49 .. +0.61` with sign flips), so short runs never decide final promotion.
2. **Real quality is measured at 1 hour (`3600s`, 8 vCPU) on `openml_v2` across multiple seeds on identical hardware:**
   - 1h stock A/A seed noise floor is `RMS = 5.9–10.0%`, so multi-seed same-hardware pairing (≥2 seeds) is mandatory.
   - Strict zero-error & zero-hook-error gates reject candidates that cause 5400s wall-clock timeouts.
   - Cross-host pooling is strictly forbidden; use `tools/mvp_verdict.py` to compute per-host verdicts (`PROMOTE_CANDIDATE`, `PROMISING_NEEDS_SEEDS`, `INCONCLUSIVE`, `REJECT`).
3. **Repository-aware scope routing (`scope.py`):**
   - Patches touching core/shared FEDOT modules automatically run Stage 0 `ts_forecasting` non-regression smoke in addition to tabular checks.
   - Targeted patches (e.g. `categorical_only` -> `adult`, `jasmine`, `socmob`; `ts_only` -> time-series smoke) avoid wasting compute on unaffected tasks.

## Quickstart

```bash
cd /Users/kirillanpilov/ITMO/Science/FEDOT.LLM

# Run EvolveAgent locally (light fast-only contract gate + fail-closed auditor)
.venv/bin/python -m fedotllm.evolve_agent \
  --mode general \
  --suite openml_v2 \
  --run runs/evolve-mvp-run \
  --model deepseek/deepseek-v4.1-flash \
  --auditor-model openai/gpt-4.1-mini \
  --cpus 2 \
  --fast-only-gate \
  --waves 1 --drafts 4 --max-iterations 5 --max-cost 2.0

# Pull & report same-hardware 1h cluster runs
python3 tools/selectel_sync.py pull
python3 tools/selectel_sync.py report
.venv/bin/python tools/h200_queue_helper.py pull
.venv/bin/python tools/h200_queue_helper.py report

# Generate consolidated strictly same-hardware MVP verdict
.venv/bin/python tools/mvp_verdict.py

# Distill verified archive & 1h verdict traces into versioned harness_state.json (offline, no LLM)
.venv/bin/python -m fedotllm.evolve_agent --distill-harness \
  --run runs/harness_evolved_mvp \
  --distill-archives runs/evolve_mvp_night_20261222/round*/archive.json \
  --distill-verdict runs/mvp_verdict_live.json
# Refresh the AutoML Research & Ecosystem Radar (arXiv + OpenAlex + GitHub releases, no LLM)
.venv/bin/python -m fedotllm.evolve_agent --update-radar --run runs/automl_radar --radar-days 90
```

## Safeguards & Isolation
- **Zero Contamination:** `sealed_mvp_1h` and TabArena names/results are blocked by `scan_messages_for_leakage()` and never exposed to `EvolveAgent`.
- **Immutable Stock:** `.runtime/FEDOT_stock_v1_clean` is read-only; all candidate edits run in isolated workspaces.
- **Calibration Separation:** Protocol controls (`Gold-1`, `Gold-2`, `Anti-Gold`) are isolated from `EvolveAgent` prompts/memory and excluded from agent results in `tools/mvp_verdict.py`.
