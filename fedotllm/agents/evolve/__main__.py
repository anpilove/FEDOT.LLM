from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from fedotllm.agents.evolve.research.cli import DEFAULT_PRESETS

# Stage output budgets. max_tokens also pays for hidden reasoning on providers
# such as OpenRouter; an explicit preset budget always wins.
STAGE_MAX_TOKENS = {"scout": 3000, "verifier": 4000, "fixer": 8000}
EXIT_INFRASTRUCTURE = 3


def _bind_fedot(path: Path | None) -> None:
    if path is None:
        cache = Path(__file__).resolve().parents[3] / ".repo_cache" / "FEDOT"
        if cache.is_dir() and not os.environ.get("FEDOTLLM_REPO_PATH"):
            os.environ["FEDOTLLM_REPO_PATH"] = str(cache)
        return
    os.environ["FEDOTLLM_REPO_PATH"] = str(path.resolve())


def _stage_inferences(presets: str):
    """Build independent Scout, Verifier and Fixer clients from one preset.

    Returns ``(None, None, None)`` when no API key is available. The parent
    ``.env`` is loaded first so credentials kept there count as available.
    """
    from dotenv import load_dotenv

    load_dotenv()
    if not os.environ.get("FEDOTLLM_LLM_API_KEY"):
        return None, None, None
    from fedotllm.configs.loader import load_config
    from fedotllm.llm import AIInference

    config = load_config(presets=presets)
    model_names = {
        "scout": config.evolve.reader_model,
        "verifier": config.evolve.reader_model,
        "fixer": config.evolve.fixer_model,
    }
    clients = []
    for stage, max_tokens in STAGE_MAX_TOKENS.items():
        stage_config = config.llm.model_copy(deep=True)
        stage_config.model_name = model_names[stage] or config.llm.model_name
        # Evolve experiments are intentionally single-model. A preset-wide
        # fallback must not change the treatment halfway through a run.
        stage_config.fallback_models = ""
        stage_config.completion_params = dict(stage_config.completion_params)
        stage_config.completion_params.setdefault("max_tokens", max_tokens)
        clients.append(AIInference(stage_config))
    return tuple(clients)


def _csv(raw: str | None) -> tuple[str, ...]:
    """Split a comma-separated CLI value, dropping blanks and duplicates."""
    return tuple(
        dict.fromkeys(part.strip() for part in (raw or "").split(",") if part.strip())
    )


def _task_ids(raw: str) -> tuple[str, ...] | None:
    values = _csv(raw)
    if not values:
        return None
    from fedotllm.agents.evolve.evaluation.tasks import load_task

    unknown: list[str] = []
    for task_id in values:
        try:
            load_task(task_id)
        except KeyError:
            unknown.append(task_id)
    if unknown:
        raise ValueError(f"unknown Evolve task ids: {', '.join(unknown)}")
    return values


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str), flush=True)


def _bounded_fixer_reserve(max_queries: int | None, requested: int) -> int:
    """Keep repair/probe capacity while always leaving discovery one request."""

    if requested < 0:
        raise ValueError("--llm-reserve-fixer-queries must be non-negative")
    if max_queries is None:
        return requested
    return min(requested, max(0, max_queries - 1))


def _stage_clients(scout, verifier, fixer) -> dict[str, Any]:
    return {
        role: client
        for role, client in (("scout", scout), ("verifier", verifier), ("fixer", fixer))
        if client is not None
    }


# --------------------------------------------------------------------------
# argparse
# --------------------------------------------------------------------------


def _add_fedot(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--fedot", type=Path, default=None)


def _add_presets(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--presets", default=DEFAULT_PRESETS)


def _add_workspace(parser: argparse.ArgumentParser, default: str) -> None:
    parser.add_argument("--workspace", type=Path, default=Path(default))


def _add_llm_budget(parser: argparse.ArgumentParser, *, max_queries: int) -> None:
    parser.add_argument("--llm-max-queries", type=int, default=max_queries)
    parser.add_argument("--llm-max-cost-usd", type=float, default=0.25)
    parser.add_argument(
        "--unlimited-llm-budget",
        action="store_true",
        help=(
            "Record LLM usage without enforcing aggregate query or cost limits; "
            "per-request timeout and campaign action limits still apply"
        ),
    )
    parser.add_argument("--llm-reserve-fixer-queries", type=int, default=12)


def _build_parser() -> argparse.ArgumentParser:
    from fedotllm.agents.evolve.storage.findings import default_findings_path

    parser = argparse.ArgumentParser(
        description="Evolve: run controlled FEDOT research"
    )
    from fedotllm.agents.evolve.research.cli import register

    sub = parser.add_subparsers(dest="cmd", required=True)
    register(sub, default_presets=DEFAULT_PRESETS)

    p = sub.add_parser(
        "doctor", help="Validate frozen FEDOT, datasets, runner and evaluator"
    )
    _add_fedot(p)
    _add_workspace(p, "/tmp/evolve-agent-doctor")
    p.add_argument("--task", default="catboost")
    p.add_argument("--skip-evaluator", action="store_true")
    p.add_argument(
        "--quality",
        action="store_true",
        help="Check only the native quality profile without fitting",
    )

    p = sub.add_parser(
        "benchmark", help="Run a deterministic Evolve component benchmark"
    )
    p.add_argument(
        "--component",
        required=True,
        choices=(
            "micro-fast",
            "micro-agent",
            "micro-discovery",
            "judge",
            "localization",
            "configuration",
            "configuration-search",
            "affected",
            "verification",
            "contract-support",
            "fixer",
        ),
    )
    _add_fedot(p)
    _add_workspace(p, "/tmp/evolve-agent-benchmark")
    _add_presets(p)
    p.add_argument(
        "--architecture", choices=("monolith", "staged", "committee"), default="staged"
    )
    p.add_argument("--cases", default="", help="Comma-separated private micro case ids")
    p.add_argument("--committee-size", type=int, default=3)
    _add_llm_budget(p, max_queries=40)
    p.add_argument(
        "--allow-llm",
        action="store_true",
        help="Explicitly authorize paid LLM calls for this component",
    )

    p = sub.add_parser("leads", help="Walk FEDOT source via repo map. No tests.")
    _add_fedot(p)
    _add_presets(p)
    _add_workspace(p, "/tmp/evolve-agent-leads")
    p.add_argument("--max-picks", type=int, default=3)
    p.add_argument("--max-actions", type=int, default=8)
    _add_llm_budget(p, max_queries=8)

    p = sub.add_parser(
        "procedures", help="Collect, verify and explicitly admit local Fixer procedures"
    )
    p.add_argument(
        "action",
        choices=(
            "collect",
            "curate",
            "validate",
            "compare",
            "approve",
            "revoke",
            "snapshot",
        ),
    )
    p.add_argument("--library", type=Path)
    p.add_argument("--workspace", type=Path)
    p.add_argument("--proposal")
    p.add_argument("--validation")
    p.add_argument("--snapshot")
    p.add_argument("--reason")
    p.add_argument("--cases", type=Path)
    p.add_argument("--max-queries", type=int)
    p.add_argument("--max-cost-usd", type=float)
    _add_presets(p)

    p = sub.add_parser(
        "findings", help="Summarize or import the cross-run findings dataset"
    )
    p.add_argument("--dataset", type=Path, default=default_findings_path())
    p.add_argument(
        "--import-workspace",
        type=Path,
        action="append",
        default=[],
        help="Import a completed or interrupted campaign workspace (repeatable)",
    )

    p = sub.add_parser(
        "scoreboard", help="DEV getting_better vs FINAL getting_better_final"
    )
    _add_workspace(p, "/tmp/evolve-agent-run")

    p = sub.add_parser(
        "replay", help="Dump cmd/log_tail/diff from journal. Harness-only."
    )
    _add_workspace(p, "/tmp/evolve-agent-run")
    p.add_argument("--candidate", default=None)

    p = sub.add_parser("noise", help="Phase 0: stock vs stock on DEV tasks. No LLM.")
    _add_workspace(p, "/tmp/evolve-agent-noise")
    _add_fedot(p)
    p.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    p.add_argument("--tasks", default="catboost,lgbm,rf")

    p = sub.add_parser(
        "recall", help="Phase 1: offline file Recall@k. LLM pick optional."
    )
    _add_fedot(p)
    _add_presets(p)
    _add_workspace(p, "/tmp/evolve-agent-recall")
    p.add_argument("--no-llm", action="store_true")

    p = sub.add_parser("repair", help="Phase 2: oracle-location fixer.")
    _add_fedot(p)
    _add_presets(p)
    _add_workspace(p, "/tmp/evolve-agent-oracle")
    p.add_argument("--split", default="dev", choices=("dev", "test"))
    p.add_argument("--limit", type=int, default=5)
    p.add_argument(
        "--replay-tests",
        action="store_true",
        help="Gate saved patches with FEDOT unit tests",
    )
    p.add_argument(
        "--replay-holdout",
        action="store_true",
        help="DEV metric on saved patches. Not the e2e scoreboard.",
    )
    p.add_argument(
        "--files", default="", help="Comma-separated FEDOT paths; overrides split/limit"
    )
    return parser


# --------------------------------------------------------------------------
# command handlers
# --------------------------------------------------------------------------

Handler = Callable[[argparse.Namespace, argparse.ArgumentParser], int]


def _cmd_doctor(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.commands.doctor import run_doctor
    from fedotllm.agents.evolve.execution.checkout import resolve_fedot_src

    payload = run_doctor(
        resolve_fedot_src(),
        args.workspace,
        evaluator_task=args.task,
        evaluator=not args.skip_evaluator,
        quality=args.quality,
    )
    _print_json(payload)
    return 0 if payload["ok"] else EXIT_INFRASTRUCTURE


def _cmd_benchmark(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.benchmark.runner import run_component
    from fedotllm.agents.evolve.execution.checkout import resolve_fedot_src
    from fedotllm.agents.evolve.storage.run_budget import EvolveRunBudget

    if args.allow_llm:
        args.workspace.mkdir(parents=True, exist_ok=True)
        os.environ["EVOLVE_AGENT_LLM_AUDIT"] = str(
            (args.workspace / "llm_calls.jsonl").resolve()
        )
    scout, verifier, fixer = (
        _stage_inferences(args.presets) if args.allow_llm else (None, None, None)
    )
    clients = _stage_clients(scout, verifier, fixer)
    budget_context = nullcontext(None)
    if clients:
        unlimited = args.unlimited_llm_budget
        fixer_reserve = (
            0
            if unlimited
            else _bounded_fixer_reserve(
                args.llm_max_queries, args.llm_reserve_fixer_queries
            )
        )
        budget_context = EvolveRunBudget(
            clients,
            max_queries=None if unlimited else args.llm_max_queries,
            max_cost_usd=None if unlimited else args.llm_max_cost_usd,
            reserved_queries={"fixer": fixer_reserve} if fixer is not None else None,
        )
    with budget_context as budget:
        payload = run_component(
            args.component,
            resolve_fedot_src(),
            args.workspace,
            inference=fixer,
            scout_inference=scout,
            verifier_inference=verifier,
            fixer_inference=fixer,
            architecture=args.architecture,
            case_ids=_csv(args.cases) or None,
            committee_size=args.committee_size,
        )
    if budget is not None:
        budget_payload = budget.snapshot().to_dict()
        payload["run_budget"] = budget_payload
        _write_json(args.workspace / "run_budget.json", budget_payload)
    # Component functions may write their detailed artifact before the CLI
    # budget context closes. Always persist the final payload as the
    # authoritative benchmark-level summary so cost and execution status
    # cannot disappear from the saved result.
    _write_json(args.workspace / "benchmark_summary.json", payload)
    _print_json(payload)
    return 0 if payload.get("ok") else 1


def _load_lead_memory(path: Path) -> list[dict]:
    """Recent Scout mechanisms. Same file may be proposed again only with a new mechanism."""

    if not path.is_file():
        return []
    rows: list[dict] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or not row.get("file_path"):
            continue
        item = {
            "file_path": str(row["file_path"]),
            "line": int(row.get("line") or 0),
            "mechanism": str(row.get("mechanism") or "")[:800],
            "proposed_change": str(row.get("proposed_change") or "")[:800],
        }
        identity = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if identity in seen:
            continue
        seen.add(identity)
        rows.append(item)
    return rows[-24:]


def _append_lead_memory(path: Path, leads) -> None:
    if not leads:
        return
    with path.open("a", encoding="utf-8") as handle:
        for lead in leads:
            handle.write(
                json.dumps(
                    {
                        "file_path": lead.file_path,
                        "line": lead.line,
                        "mechanism": lead.mechanism,
                        "proposed_change": lead.proposed_change,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _cmd_leads(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.discovery.discover import discover_leads
    from fedotllm.agents.evolve.execution.checkout import resolve_fedot_src
    from fedotllm.agents.evolve.storage.run_budget import EvolveRunBudget

    if args.max_picks < 1 or args.max_actions < 1:
        parser.error("--max-picks and --max-actions must be positive")
    scout, _, _ = _stage_inferences(args.presets)
    checkout = resolve_fedot_src()
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    memory_path = workspace / "lead_memory.jsonl"
    prior = _load_lead_memory(memory_path)
    budget_context = nullcontext(None)
    if scout is not None and not args.unlimited_llm_budget:
        budget_context = EvolveRunBudget(
            {"scout": scout},
            max_queries=args.llm_max_queries,
            max_cost_usd=args.llm_max_cost_usd,
        )
    with budget_context:
        leads = discover_leads(
            checkout,
            inference=scout,
            max_picks=args.max_picks,
            max_actions=args.max_actions,
            present_full_catalog=True,
            prior_hypotheses=prior,
        )
    picked = [lead for lead in leads if lead.mechanism or lead.proposed_change]
    _append_lead_memory(memory_path, picked)
    print(
        json.dumps(
            [asdict(lead) for lead in (picked or leads[: args.max_picks])], indent=2
        )
    )
    return 0 if picked else 1


def _cmd_scoreboard(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.storage.scoreboard import summarize

    print(json.dumps(summarize(args.workspace), indent=2))
    return 0


def _cmd_findings(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.storage.findings import import_workspace, summarize

    imported = [
        import_workspace(workspace, args.dataset) for workspace in args.import_workspace
    ]
    print(json.dumps({"imports": imported, **summarize(args.dataset)}, indent=2))
    return 0


def _cmd_procedures(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.controller.curator import (
        collect_experience,
        curate_procedures,
        validate_procedure,
    )
    from fedotllm.agents.evolve.storage.procedures import ProcedureLibrary

    required = {
        "collect": ("workspace",),
        "curate": ("workspace", "library"),
        "validate": (
            "workspace",
            "library",
            "proposal",
            "cases",
            "max_queries",
            "max_cost_usd",
        ),
        "compare": (
            "workspace",
            "library",
            "proposal",
            "cases",
            "max_queries",
            "max_cost_usd",
        ),
        "approve": ("library", "proposal", "validation"),
        "revoke": ("library", "proposal", "validation", "reason"),
        "snapshot": ("library", "proposal"),
    }
    for name in required[args.action]:
        if getattr(args, name) is None:
            parser.error(
                f"procedures {args.action} requires --{name.replace('_', '-')}"
            )
    try:
        if args.action == "collect":
            result = collect_experience(args.workspace)
        else:
            library = ProcedureLibrary(args.library)
            if args.action in {"curate", "validate", "compare"}:
                _, _, inference = _stage_inferences(args.presets)
                if inference is None:
                    parser.error(
                        "an inference client is required for curate/validate/compare"
                    )
            if args.action == "curate":
                result = {
                    "proposals": curate_procedures(
                        args.workspace, library, inference=inference
                    )
                }
            elif args.action in {"validate", "compare"}:
                cases = json.loads(args.cases.read_text(encoding="utf-8"))
                runner = validate_procedure
                if args.action == "compare":
                    from fedotllm.agents.evolve.controller.curator import (
                        compare_procedure,
                    )

                    runner = compare_procedure
                result = runner(
                    library,
                    args.proposal,
                    cases,
                    inference=inference,
                    max_queries=args.max_queries,
                    max_cost_usd=args.max_cost_usd,
                    workspace=args.workspace,
                )
            elif args.action == "approve":
                result = {"approval": library.approve(args.proposal, args.validation)}
            elif args.action == "revoke":
                result = {
                    "revoke": library.revoke(
                        args.proposal, args.reason, validation_id=args.validation
                    )
                }
            else:
                proposal = library.get_proposal(args.proposal)
                result = library.snapshot(
                    **{
                        key: proposal[key]
                        for key in ("source_hash", "contract_hash", "model_hash")
                    },
                    snapshot_id=args.snapshot,
                )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    _print_json(result)
    return 2 if result.get("status") in {"not_evaluated", "rejected"} else 0


def _cmd_replay(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.storage.replay import load_replay

    payload = load_replay(args.workspace, candidate=args.candidate)
    _print_json(payload)
    return 0 if payload else 1


def _cmd_noise(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.commands.calibrate import calibrate_stock
    from fedotllm.agents.evolve.execution.checkout import resolve_fedot_src

    payload = calibrate_stock(
        checkout=resolve_fedot_src(),
        task_ids=_csv(args.tasks),
        seeds=tuple(int(part) for part in _csv(args.seeds)),
        workspace=args.workspace,
    )
    _print_json(payload["by_task"])
    return 0


def _cmd_recall(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.commands.recall import measure_localization
    from fedotllm.agents.evolve.execution.checkout import resolve_fedot_src

    inference = None if args.no_llm else _stage_inferences(args.presets)[0]
    payload = measure_localization(
        resolve_fedot_src(),
        inference=inference,
        workspace=args.workspace,
    )
    _print_json(payload)
    return 0


def _cmd_repair(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from fedotllm.agents.evolve.commands.repair import (
        gate_saved_repairs,
        holdout_saved_repairs,
        measure_repair,
    )

    if args.replay_holdout:
        payload = holdout_saved_repairs(workspace=args.workspace)
    elif args.replay_tests:
        payload = gate_saved_repairs(workspace=args.workspace)
    else:
        _, _, fixer = _stage_inferences(args.presets)
        payload = measure_repair(
            inference=fixer,
            workspace=args.workspace,
            split=args.split,
            limit=args.limit,
            files=_csv(args.files) or None,
        )
    _print_json(payload)
    return 0


def _cmd_research(args, parser):
    from fedotllm.agents.evolve.research.cli import handle

    return handle(args, parser)


HANDLERS: dict[str, Handler] = {
    "procedures": _cmd_procedures,
    "doctor": _cmd_doctor,
    "benchmark": _cmd_benchmark,
    "leads": _cmd_leads,
    "scoreboard": _cmd_scoreboard,
    "findings": _cmd_findings,
    "replay": _cmd_replay,
    "noise": _cmd_noise,
    "recall": _cmd_recall,
    "repair": _cmd_repair,
}


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "research_action"):
        return _cmd_research(args, parser)
    _bind_fedot(getattr(args, "fedot", None))
    return HANDLERS[args.cmd](args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
