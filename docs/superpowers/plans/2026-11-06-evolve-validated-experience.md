# EvolveAgent validated experience implementation plan

> **For agentic workers:** Implement with TDD and independent final review. The user approved the written design and explicitly requested execution in this session: FINAL first, then procedural memory and tests.

**Goal:** Reuse verified Fixer procedures without exposing FINAL or changing Judge and server runs.

**Architecture:** Reuse the existing Fixer, controller, sandbox and journal. A strict content-addressed library admits verified procedures; offline Curator derives bounded instructions from technical recoveries. Each new campaign pins a compatible snapshot.

**Tech Stack:** Python 3.10+, stdlib dataclasses/JSON/hashlib/fcntl, existing Pydantic inference and pytest.

**Spec:** [Approved design](../specs/2026-11-06-evolve-validated-experience-design.md).

## Global constraints

- Work in the current checkout preserving existing uncommitted work. No server operations, FEDOT source changes, dependency additions or resource-profile changes.
- Immutable procedure objects; missing proof/approval denies use. At most two procedures and 4096 UTF-8 bytes, without cutting a procedure.
- FINAL is absent from model-facing historical projections and technical learning. Incomplete execution never proves usefulness.
- Source, contract and model hashes bind verification. Active snapshots remain stable; a new campaign checks current revocation even for an old snapshot.
- Curator: at most two calls and USD 0.25. Validation has an explicit shared call/cost budget. No paid evaluation is implied by offline tests.

## Review focus

- A FINAL row carrying fabricated technical fields must not change model-facing memory.
- Missing or forged validation status, wrong source/model identity or foreign evidence must deny approval.
- Concurrent writers and interrupted writes preserve immutable objects; revocation cannot be bypassed by an old snapshot.
- Text echo does not prove skill use; a constant observation does not prove causal probe relevance.
- Existing disabled-library execution must retain behavior; pre-existing dirty edits must survive integration.

## Task 1: FINAL firewall

**Files:** storage/replay.py; new test_evolve_final_firewall.py; legacy replay fixtures only if they assert now-invalid evidence.

**Interface:** Existing patch_feedback_from_findings and confirmed_hypotheses_from_findings keep their signatures.

- [x] Write adversarial finding/rejudge tests. At fixed source/protocol/patch, assert
  `feedback(before) == feedback(after_final_rows)` and the same confirmed-defect projection.
- [x] Run `.venv/bin/python -m pytest tests/unit/agents/test_evolve_final_firewall.py -q`; observe failures before changing production code.
- [x] Ignore rejudge/FINAL records in model projections; derive technical confirmation from actual reproduction and completed comparison evidence.
- [x] Run the new tests and existing replay/audit tests. Update legacy fixtures with real evidence, not relaxed acceptance.

## Task 2: Procedure library and technical projection

**Files:** new storage/procedures.py; new test_evolve_procedure_storage.py.

**Interfaces:** `ProcedureLibrary(root)` with put_proposal/get_proposal, record_validation, approve/revoke and snapshot; `render_procedures(snapshot,kind,signals=())`; `project_technical_events(rows)`; shared CONTRACT_HASH, content_hash and procedure_model_hash.

**Proposal:** schema_version, kind(probe/patch), up to six allowed steps, bounded enum conditions, source_hash, contract_hash, model_hash, evidence_ids, parent_id.

**Validation:** Bound proposal/source/contract/model identity and controller case results for trigger, regression and transfer; all must pass on first attempt.

- [x] Write tests for missing approval, identity mismatch, all case roles, source/metric injection, byte limits, symlinks, concurrent processes, duplicate writes and old-snapshot revocation.
- [x] Observe RED, implement create-if-absent content storage and one admission gate, then rerun the focused file.
- [x] Hold the library lock when loading lifecycle and pinning a new snapshot. Keep active snapshot values detached from later library updates.

## Task 3: Real Fixer instrumentation and use

**Files:** agents/fixer.py, agents/propose.py, controller/campaign.py; new test_evolve_procedure_runtime.py.

**Interfaces:** Optional `procedure_context` and `technical_identity` kwargs on fix_lead; optional tool-action observer on propose_patch. Campaign takes optional procedure_library/procedure_snapshot and records a pinned snapshot hash.

- [x] Write tests around real fix_lead with scripted inference: pre-call manifest is preserved, apply retries are individually visible, failed probe repair cannot count as first-pass, and procedures reach the real model context.
- [x] Observe RED. Record atomic technical proof objects and corresponding technical_events.jsonl rows; preserve private input manifests before repair feedback.
- [x] Record only observed read/symbol/docs/run actions. Automatic apply/preflight events remain distinct. Offered is not applied without observed matching actions.
- [x] Run runtime tests plus existing Fixer/campaign regression tests with library disabled.

## Task 4: Offline Curator and verification

**Files:** new controller/curator.py; new test_evolve_curator.py.

**Interfaces:** collect_experience, curate_procedures and validate_procedure; exact signatures documented by their implementations. Collection reads only a completed explicit local workspace and linked proof files. Validation runs real fix_lead on isolated copies of explicit controller cases.

- [x] Write tests rejecting active/corrupt workspaces, mismatched proof hashes, replay input after repair hints, and irrelevant/constant probe outputs.
- [x] Observe RED; implement strict technical projection, bounded structured synthesis of allowed action sequences and explicit budgets.
- [x] Require trigger + regression + transfer roles. Use controller-owned target invocation and observation/sensitivity checks; never accept supplied status flags.
- [x] Use existing sandbox/checkouts, retain source hash, record case hashes and actual outcomes, and store incomplete/error results without approval.
- [x] Run focused tests with a scripted inference transport and real local execution. Keep claims of measured efficacy separate from transport tests.

## Task 5: CLI, documentation and integration

**Files:** evolve/__main__.py, evolve/README.md; new test_evolve_procedure_cli.py.

- [x] Add local procedure commands collect/curate/validate/approve/revoke/snapshot and optional library/snapshot arguments for run/continue.
- [x] Write CLI parsing/dispatch tests before implementation. No command accepts arbitrary validated=true input.
- [x] Pass only a library-admitted frozen snapshot to normal campaigns. Validation candidate injection is confined to its explicit harness.
- [x] Document lifecycle, exact commands, private artifacts and observational limits. Report full extraction/verification/use costs independently from task-only usage.
- [x] Run all focused new files, existing Evolve agent tests, linter on changed files and repository tests. Report baseline/environment failures with names, rather than claiming a green suite.
- [x] Independent review of the full implementation; reproduce and fix substantive findings with failing tests, then rerun affected tests.

## Execution record

- Plan authored for the already approved implementation order. Work is delegated by disjoint files; root integrates interfaces and reviews changes.
- Existing checkout contains unrelated tracked and untracked work. New commits must contain only this task's changes; otherwise leave the final implementation uncommitted and provide exact paths.

## Verification record — 6 November 2026

- Tasks 1–5 implemented. The working tree contains the implementation; existing unrelated work was preserved. No implementation commit mixes these edits with the earlier user changes.
- FINAL: all model-facing findings projections exclude final/rejudge records, including Scout cooldown/history. Technical confirmation requires actual reproduction and completed comparable tests.
- Procedures: immutable objects, concurrent process/thread writes, same-library proof/approval, signed controller replay receipts, old-snapshot revocation checks, bounded and sealed runtime contexts.
- Fixer: real internal attempts, controller/model action distinction, private pre-repair manifests bound to run/revision/source/model, bounded offered/applied evidence. Resumed or repair-informed histories without faithful initial state are not evaluated.
- Curator: real Fixer plus independent target/observation/sensitivity oracle, distinct transfer targets, no admission from incomplete or infrastructure outcomes, fixed model contract and shared budgets.
- Final focused command: `.venv/bin/python -m pytest tests/unit/agents/test_evolve_procedure_runtime.py tests/unit/agents/test_evolve_procedure_cli.py tests/unit/agents/test_evolve_curator.py tests/unit/agents/test_evolve_procedure_storage.py tests/unit/agents/test_evolve_final_firewall.py -q --tb=short` → **161 passed**.
- Final repository command after all functional changes: `.venv/bin/python -m pytest -q --tb=short` → **1707 passed, 1 skipped in 294.06s**, exit 0. Captured output: `/tmp/evolve-procedures-release-tests.log`.
- Ruff check of the changed implementation and all new tests passed. Ruff format check of the new modules/tests passed. `git diff --check` passed. CLI `procedures --help` and `run --help` passed.
- Independent final review found proof forgery, duplicate transfer scenarios, foreign-run/repaired-input contamination, infrastructure misclassification, a second FINAL projection path, model-fallback and usage-observation issues. Each substantive fix was covered by a failing regression test before correction; the final suite includes the fixes.
- Earlier in-progress test runs had known failures while parallel implementation was incomplete; an overlapping broad run also exposed a lifecycle timing failure. The final single repository run passed that lifecycle test and the complete suite.

### Rulings and measurement limits

- Ruling: retain the implementation uncommitted in the existing checkout, preserving earlier user edits in `__main__.py`, `propose.py` and other files. Cost if wrong: the task diff requires selective staging before a later commit.
- Ruling: `procedures compare` is explicitly an experimental **candidate_comparison**, not proof of production-library efficacy. It uses the real local execution path with an explicit budget and retains incomplete outcomes; unknown setup costs stay unknown. Cost if wrong: misleading efficiency conclusions; therefore no token-saving or predictive-quality claim is made.
- API-model efficacy experiments, server rollout and RecRSI-style short-training ranking were not performed. Tests use scripted inference transport and actual local Fixer/snippet execution; the source and private oracle remain outside model feedback.
- Deferred minor findings: none from the independent review.
