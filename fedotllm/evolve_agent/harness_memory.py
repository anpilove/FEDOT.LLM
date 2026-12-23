"""Gated Harness Self-Improvement for EvolveAgent.

Implements verifier-grounded weakness mining, bounded governed skill cards,
additive L0 auditor rules, empirical niche priors, and versioned snapshots with
rollback (inspired by AHE arXiv:2604.25850, Self-Harness arXiv:2606.09498,
Unifying Framework arXiv:2611.22299, MemGovern arXiv:2601.06789, AREX-Skill).

Immutable Safety Boundary:
- Self-improvement may ONLY evolve versioned, revertible harness artifacts
  (`harness_state.json` + `harness_history/vNNNN.json`).
- It can NEVER modify or weaken `scan_messages_for_leakage`, `CodeAuditor`
  fail-closed gating, Stage 0 contracts, or `tools/mvp_verdict.py`.
- Protocol calibration controls (Gold-1/Gold-2/Anti-Gold) are strictly ignored.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .provider import scan_messages_for_leakage

MAX_ACTIVE_SKILL_CARDS = 8
MAX_AUDITOR_ADDENDA = 5

FEDOT_OPTIMIZATION_STRATEGY_MAP = """## FEDOT/GOLEM Optimization Strategy Extension Points (Custom Strategy Blueprint)
To build a genuine custom `optimization_strategy` (rather than isolated constant tweaks or pure initial-assumption selection), target these real verified hooks in `fedot/` (reading `golem/` for contracts):
- **Composer & Optimizer Entry:** `fedot/core/composer/composer_builder.py` (`ComposerBuilder.with_optimizer(...)`) and `fedot/core/composer/gp_composer/gp_composer.py` (`GPComposer`) wire `ApiComposer` (`fedot/api/api_utils/api_composer.py`) to GOLEM's `EvoGraphOptimizer`.
- **Custom Evolutionary Operators & Rules:** `fedot/core/composer/gp_composer/specific_operators.py` and `fedot/core/composer/meta_rules.py` define domain-specific graph mutations/constraints.
- **Time-Bounded Budget Governance:** `fedot/api/time.py` (`ApiTime`) and `composer_requirements.max_pipeline_fit_time` control per-pipeline wall-clock safety — any custom search strategy MUST cap per-pipeline fit time so large multiclass datasets never exceed the 1h wall-clock limit.
- **Archive-Driven Post-Search Ensembling & HPO:** `OptHistory` (`gp_composer.history`) exposes evaluated individuals for OOF ensemble selection / diversity-aware refinement, while `fedot/core/pipelines/tuning/` (`search_space.py`, `tuner_builder.py`) controls hyperparameter optimization cleanly inside `fedot/`."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _is_control_name(name: str) -> bool:
    low = (name or "").lower()
    return any(tok in low for tok in ("gold1", "gold2", "antigold", "anti-gold", "anti_gold"))


class HarnessMemory:
    """Versioned, revertible, verifier-grounded harness self-improvement store."""

    def __init__(self, run_dir: Path, *, seed_state_path: Path | None = None):
        self.run_dir = Path(run_dir).resolve()
        self.state_path = self.run_dir / "harness_state.json"
        self.history_dir = self.run_dir / "harness_history"
        self.state: dict[str, Any] = self._load_or_init(seed_state_path)

    def _default_state(self) -> dict[str, Any]:
        return {
            "version": 0,
            "updated_utc": _utc_now(),
            "skill_cards": [],
            "auditor_addenda": [],
            "niche_stats": {},
            "ingested_sources": [],
            "changelog": [],
        }

    def _load_or_init(self, seed_state_path: Path | None) -> dict[str, Any]:
        if self.state_path.is_file():
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            self._assert_leak_free(loaded)
            return loaded
        if seed_state_path is not None and Path(seed_state_path).is_file():
            loaded = json.loads(Path(seed_state_path).read_text(encoding="utf-8"))
            self._assert_leak_free(loaded)
            self._persist(loaded, reason=f"seeded_from:{Path(seed_state_path).name}")
            return loaded
        state = self._default_state()
        return state

    @staticmethod
    def _assert_leak_free(state: dict[str, Any]) -> None:
        blob = json.dumps(state, ensure_ascii=False)
        scan_messages_for_leakage([{"role": "system", "content": blob}])

    def _persist(self, state: dict[str, Any], *, reason: str) -> None:
        self._assert_leak_free(state)
        state["version"] = int(state.get("version") or 0) + 1
        state["updated_utc"] = _utc_now()
        changelog = list(state.get("changelog") or [])
        changelog.append(
            {
                "version": state["version"],
                "utc": state["updated_utc"],
                "reason": reason[:200],
                "active_cards": len([c for c in state.get("skill_cards", []) if c.get("status") == "active"]),
                "auditor_addenda": len(state.get("auditor_addenda") or []),
            }
        )
        state["changelog"] = changelog[-50:]
        self.state = state
        _atomic_write_json(self.state_path, state)
        _atomic_write_json(self.history_dir / f"v{state['version']:04d}.json", state)

    def rollback(self, target_version: int) -> dict[str, Any]:
        """Revert harness_state.json to an earlier archived version snapshot."""
        snap_path = self.history_dir / f"v{int(target_version):04d}.json"
        if not snap_path.is_file():
            raise FileNotFoundError(f"Harness snapshot v{int(target_version):04d} not found")
        restored = json.loads(snap_path.read_text(encoding="utf-8"))
        self._assert_leak_free(restored)
        self.state = restored
        _atomic_write_json(self.state_path, restored)
        return restored

    def _upsert_skill_card(
        self,
        *,
        card_id: str,
        category: str,
        trigger: str,
        guardrail: str,
        evidence_delta: int = 1,
        auditor_check: str | None = None,
    ) -> bool:
        """Create or reinforce a governed skill card; returns True if state changed."""
        scan_messages_for_leakage(
            [{"role": "system", "content": f"{card_id} {trigger} {guardrail} {auditor_check or ''}"}]
        )
        cards: list[dict[str, Any]] = list(self.state.get("skill_cards") or [])
        found = None
        for c in cards:
            if c.get("id") == card_id:
                found = c
                break
        if found is None:
            cards.append(
                {
                    "id": card_id,
                    "category": category,
                    "trigger": trigger[:240],
                    "guardrail": guardrail[:360],
                    "evidence_count": max(1, int(evidence_delta)),
                    "status": "active",
                    "updated_utc": _utc_now(),
                }
            )
        else:
            found["evidence_count"] = int(found.get("evidence_count") or 0) + max(1, int(evidence_delta))
            found["trigger"] = trigger[:240]
            found["guardrail"] = guardrail[:360]
            found["status"] = "active"
            found["updated_utc"] = _utc_now()

        # Bound active cards by highest evidence_count to prevent prompt bloat / harness rot
        active = [c for c in cards if c.get("status") == "active"]
        active.sort(key=lambda c: (-int(c.get("evidence_count") or 0), str(c.get("id"))))
        for idx, c in enumerate(active):
            if idx >= MAX_ACTIVE_SKILL_CARDS:
                c["status"] = "retired"
        self.state["skill_cards"] = cards

        if auditor_check:
            addenda: list[str] = list(self.state.get("auditor_addenda") or [])
            clean_check = auditor_check.strip()[:260]
            if clean_check and clean_check not in addenda:
                addenda.append(clean_check)
                self.state["auditor_addenda"] = addenda[:MAX_AUDITOR_ADDENDA]
        return True

    def distill_from_archive(self, nodes: list[dict[str, Any]], *, source_tag: str = "local_archive") -> dict[str, Any]:
        """Mine clustered Stage 0, Auditor, and niche outcomes from verified archive nodes."""
        if not nodes:
            return {"changed": False, "version": self.state.get("version", 0)}

        niche_stats: dict[str, dict[str, int]] = dict(self.state.get("niche_stats") or {})
        sig_counts = {
            "oof_alignment": 0,
            "import_or_lifecycle": 0,
            "ts_non_regression": 0,
            "silent_except": 0,
            "micro_timeout_gaming": 0,
            "wall_clock_overrun": 0,
            "hpo_invalid_space": 0,
        }
        changed = False

        for node in nodes:
            if not isinstance(node, dict):
                continue
            niche = str(node.get("niche") or "other")
            ns = dict(niche_stats.get(niche) or {"attempts": 0, "stage0_pass": 0, "auditor_pass": 0, "auditor_block": 0, "api_errors": 0})
            ns["attempts"] += 1
            if node.get("stage_reached") == "api_error" or node.get("status") == "api_error":
                ns["api_errors"] += 1
                niche_stats[niche] = ns
                continue
            if node.get("stage0_pass") is True:
                ns["stage0_pass"] += 1
            verdict = str(node.get("auditor_verdict") or "").upper()
            if verdict == "PASS":
                ns["auditor_pass"] += 1
            elif verdict in ("BLOCK", "AUDIT_ERROR"):
                ns["auditor_block"] += 1
            niche_stats[niche] = ns

            tb = str(node.get("traceback") or "")
            aud = node.get("auditor_report") if isinstance(node.get("auditor_report"), dict) else {}
            aud_blob = " ".join(
                [tb]
                + [str(x) for x in (aud.get("reasons") or [])]
                + [str(x) for x in (aud.get("risk_flags") or [])]
            ).lower()

            if any(k in aud_blob for k in ("oof", "row-align", "alignment", "vstack", "concatenate")):
                sig_counts["oof_alignment"] += 1
            if any(k in aud_blob for k in ("unfit", "nameerror", "importerror", "monotonic", "lifecycle", "predict_proba")):
                sig_counts["import_or_lifecycle"] += 1
            if any(k in aud_blob for k in ("ts_forecasting", "time series", "forecast")):
                sig_counts["ts_non_regression"] += 1
            if any(k in aud_blob for k in ("silent", "except exception", "swallow")):
                sig_counts["silent_except"] += 1
            if any(k in aud_blob for k in ("gaming", "hardcod", "micro-timeout", "short timeout", "magic number")):
                sig_counts["micro_timeout_gaming"] += 1
            if any(k in aud_blob for k in ("timeout", "overrun", "wall-clock", "wall_clock", "max_pipeline_fit_time", "5400")):
                sig_counts["wall_clock_overrun"] += 1
            if any(k in aud_blob for k in ("border_count", "max_bin", "search_space", "invalid hpo", "warm-start")):
                sig_counts["hpo_invalid_space"] += 1

        self.state["niche_stats"] = niche_stats
        changed = True

        card_catalog = {
            "oof_alignment": (
                "oof_row_alignment",
                "correctness",
                "Shuffled CV / OOF stacking or ensembling patches",
                "Always allocate `oof = np.empty_like(...)` and assign by `oof[val_idx] = fold_pred`; never concat fold predictions directly.",
                "Verify every OOF/CV ensemble writes predictions into `oof[val_idx]` and preserves original row indices.",
            ),
            "import_or_lifecycle": (
                "fedot_lifecycle_imports",
                "contract",
                "Patches touching ApiComposer, wrappers, or timing imports",
                "Verify every imported alias matches calls and preserve `fit()`, `predict()`, `predict_proba()`, and `unfit()` contracts on all wrapper pipelines.",
                "Verify all imported module aliases match call sites and wrapper pipelines implement `unfit()` cleanly.",
            ),
            "ts_non_regression": (
                "ts_forecasting_safety",
                "cross_domain",
                "Core/shared FEDOT edits (`api/`, `composer/`, `tuning/`)",
                "Ensure edits to shared core modules do not assume tabular DataFrames or break `ts_forecasting` pipelines; verify via Stage 0 TS smoke.",
                "Check that shared-core edits preserve `ts_forecasting` compatibility and do not assume tabular-only schemas.",
            ),
            "silent_except": (
                "no_silent_exception_swallowing",
                "observability",
                "Try/except guards inside FEDOT hooks or composer loops",
                "Never hide core exceptions with bare `except Exception: pass`; log or increment explicit `hook_error_count` telemetry so bugs surface in Stage 0.",
                "Block broad silent `except Exception: pass` around core composer/tuner/ensemble logic.",
            ),
            "micro_timeout_gaming": (
                "no_timeout_gaming",
                "integrity",
                "Budget-dependent branches or shape heuristics",
                "Never branch on small row/column counts or short-timeout shortcuts; design algorithms that scale cleanly to 1-hour (`3600s`) runs.",
                None,
            ),
            "wall_clock_overrun": (
                "wall_clock_safety_cap",
                "reliability",
                "Changes to stage budget allocation, GP composition, or CV folds",
                "Never force evolution or add extra CV/tuning stages without bounding `max_pipeline_fit_time` and respecting total `timeout`, preventing 5400s timeouts on large multiclass tasks.",
                "Block any change that relaxes `have_time_for_composing` or adds CV/tuning rounds without enforcing `max_pipeline_fit_time` and total `timeout`.",
            ),
            "hpo_invalid_space": (
                "hpo_search_space_hygiene",
                "optimization",
                "Patches modifying tuning search spaces or model hyperparameters",
                "Canonicalize conflicting parameter aliases (e.g., CatBoost `border_count` vs `max_bin`) and verify >80% valid HPO trials before submitting.",
                None,
            ),
        }

        for sig_key, count in sig_counts.items():
            if count > 0:
                cid, cat, trig, guard, aud_chk = card_catalog[sig_key]
                self._upsert_skill_card(
                    card_id=cid,
                    category=cat,
                    trigger=trig,
                    guardrail=guard,
                    evidence_delta=count,
                    auditor_check=aud_chk,
                )

        ingested = list(self.state.get("ingested_sources") or [])
        if source_tag not in ingested:
            ingested.append(source_tag)
        self.state["ingested_sources"] = ingested[-50:]

        if changed:
            self._persist(self.state, reason=f"distill_archive:{source_tag}({len(nodes)} nodes)")
        return {"changed": changed, "version": self.state["version"], "signals": {k: v for k, v in sig_counts.items() if v > 0}}

    def ingest_mvp_verdict(self, verdict_report: dict[str, Any], *, source_tag: str = "mvp_verdict") -> dict[str, Any]:
        """Distill strictly anonymous 1h same-hardware survival lessons from mvp_verdict JSON.

        Strictly ignores protocol calibration controls (Gold-1/Gold-2/Anti-Gold).
        """
        timeout_rejections = 0
        hook_rejections = 0
        clean_promising = 0

        for host in verdict_report.get("hosts") or []:
            if not isinstance(host, dict) or not host.get("present"):
                continue
            for cand in host.get("candidates") or []:
                if not isinstance(cand, dict):
                    continue
                if cand.get("is_control") or _is_control_name(str(cand.get("job_id") or "")):
                    continue
                if int(cand.get("total_errors") or 0) > 0:
                    timeout_rejections += int(cand.get("total_errors") or 0)
                if int(cand.get("total_hook_errors") or 0) > 0:
                    hook_rejections += int(cand.get("total_hook_errors") or 0)
                if cand.get("verdict") in ("PROMOTE_CANDIDATE", "PROMISING_NEEDS_SEEDS"):
                    clean_promising += 1

        changed = False
        if timeout_rejections > 0:
            self._upsert_skill_card(
                card_id="wall_clock_safety_cap",
                category="reliability",
                trigger="1-hour multi-seed cluster verification on large multiclass tables",
                guardrail=(
                    "Empirical 1h cluster telemetry shows even 1 wall-clock timeout causes strict REJECT. "
                    "Any optimization strategy or budget governor MUST bound per-pipeline fit time (`max_pipeline_fit_time`) "
                    "and leave margin for final pipeline refit + predict."
                ),
                evidence_delta=timeout_rejections,
                auditor_check=(
                    "Block any patch that enables extra evolution/CV/tuning work without an explicit "
                    "`max_pipeline_fit_time` cap and strict total `timeout` guard."
                ),
            )
            changed = True

        if hook_rejections > 0:
            self._upsert_skill_card(
                card_id="zero_hook_errors_gate",
                category="reliability",
                trigger="Custom hooks in ApiComposer / models",
                guardrail="All custom telemetry hooks must finish with `hook_error_count == 0` across every dataset and seed.",
                evidence_delta=hook_rejections,
                auditor_check="Verify custom hooks cannot raise unhandled exceptions or leave `hook_error_count > 0`.",
            )
            changed = True

        if clean_promising > 0:
            self._upsert_skill_card(
                card_id="custom_optimization_strategy_priority",
                category="optimization_strategy",
                trigger="Multi-seed 1h AutoML optimization beyond initial-assumption fixes",
                guardrail=(
                    "Build genuine custom optimization strategies in `fedot/core/composer/` (e.g., time-aware GP selection, "
                    "diversity-preserving archive ensembling over `OptHistory`, validity-aware HPO) while maintaining 0 timeouts."
                ),
                evidence_delta=clean_promising,
            )
            changed = True

        if changed:
            ingested = list(self.state.get("ingested_sources") or [])
            if source_tag not in ingested:
                ingested.append(source_tag)
            self.state["ingested_sources"] = ingested[-50:]
            self._persist(self.state, reason=f"ingest_verdict:{source_tag}")

        return {
            "changed": changed,
            "version": self.state["version"],
            "timeout_rejections": timeout_rejections,
            "hook_rejections": hook_rejections,
            "clean_promising": clean_promising,
        }

    def render_auditor_addenda(self) -> list[str]:
        addenda = [str(x).strip() for x in (self.state.get("auditor_addenda") or []) if str(x).strip()]
        if addenda:
            scan_messages_for_leakage([{"role": "system", "content": "\n".join(addenda)}])
        return addenda[:MAX_AUDITOR_ADDENDA]

    def render_prompt_block(self) -> str:
        """Render bounded active harness skill cards & niche priors for LLM prompts."""
        active_cards = [c for c in (self.state.get("skill_cards") or []) if c.get("status") == "active"]
        active_cards.sort(key=lambda c: (-int(c.get("evidence_count") or 0), str(c.get("id"))))
        lines = [
            f"## Evolved Harness Memory (v{int(self.state.get('version') or 0)} — Verifier-Grounded Skills)",
        ]
        if active_cards:
            for c in active_cards[:MAX_ACTIVE_SKILL_CARDS]:
                lines.append(
                    f"- **[{c['id']}]** *(evidence={c['evidence_count']}, {c['category']})* "
                    f"When: {c['trigger']} -> Rule: {c['guardrail']}"
                )
        else:
            lines.append("- No distilled failure signatures yet (v0 clean start).")

        niche_stats = self.state.get("niche_stats") or {}
        if niche_stats:
            lines.append("")
            lines.append("### Empirical Niche Pass Rates (Prior Runs)")
            for niche, st in sorted(niche_stats.items()):
                lines.append(
                    f"- `{niche}`: attempts={st.get('attempts', 0)}, "
                    f"stage0_pass={st.get('stage0_pass', 0)}, "
                    f"auditor_pass={st.get('auditor_pass', 0)}, "
                    f"auditor_block={st.get('auditor_block', 0)}"
                )

        block = "\n".join(lines)
        scan_messages_for_leakage([{"role": "system", "content": block}])
        return block
