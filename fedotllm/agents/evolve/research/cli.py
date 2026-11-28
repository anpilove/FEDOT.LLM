"""Public commands for the single Evolve research controller."""

from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
import os
import sys
from pathlib import Path

from .protocol import load_protocol, require_resume_origin

DEFAULT_PRESETS = "fedotllm:openrouter"


def add_study_arguments(parser):
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)


def add_start_arguments(parser, *, default_presets, detached=False):
    parser.add_argument(
        "--fedot-source" if detached else "--fedot",
        dest="fedot",
        required=not detached,
        type=Path,
        help="Immutable FEDOT checkout",
    )
    parser.add_argument(
        "--max-parallel-pairs", type=int, help="Pair limit within the approved protocol"
    )
    parser.add_argument("--file", help="Relative source path for a targeted study")
    parser.add_argument("--line", type=int)
    parser.add_argument(
        "--related-file",
        action="append",
        default=[],
        help="Read an additional runtime module or JSON settings file",
    )
    parser.add_argument(
        "--paper",
        action="append",
        default=[],
        help="Optional unread DOI, arXiv ID or URL",
    )
    parser.add_argument(
        "--paper-method",
        action="append",
        default=[],
        type=Path,
        help="JSON with reference, excerpt, provenance and applicability",
    )
    parser.add_argument("--presets", default=default_presets)


def register(subparsers, *, default_presets):
    # Keep the existing research spellings as aliases of the same handlers.
    group = subparsers.add_parser("research", help="Research command group")
    register_commands(
        group.add_subparsers(dest="research_action", required=True),
        default_presets=default_presets,
    )
    register_commands(subparsers, default_presets=default_presets)


def register_commands(actions, *, default_presets):
    actions.add_parser(
        "runtime",
        help="Fingerprint this Python and its ML distributions",
    ).set_defaults(research_action="runtime")
    discover = actions.add_parser(
        "discover",
        help="Discover unmeasured quality hypotheses before selecting datasets",
    )
    discover.set_defaults(research_action="discover")
    discover.add_argument("--fedot", required=True, type=Path)
    discover.add_argument("--workspace", required=True, type=Path)
    discover.add_argument("--presets", default=default_presets)
    discover.add_argument(
        "--env-file", type=Path, help="Read only FEDOTLLM_LLM_API_KEY from this file"
    )
    discover.add_argument(
        "--memory-root", type=Path, help="Shared cross-run hypothesis memory directory"
    )
    discover.add_argument(
        "--resume",
        action="store_true",
        help="Continue the same bound discovery and paid-response ledger",
    )
    discover.add_argument("--scope", choices=("quality", "broad"), default="quality")
    discover.add_argument(
        "--paper", action="append", default=[], help="Optional unread reference"
    )
    discover.add_argument(
        "--paper-method",
        action="append",
        default=[],
        type=Path,
        help="JSON reference/excerpt/provenance/applicability",
    )
    discover.add_argument("--max-output-tokens", type=int, default=8000)
    discover.add_argument("--max-attempt-cost-usd", type=float, default=0.25)
    discover.add_argument("--count", type=int, default=5)
    discover.add_argument("--llm-max-queries", type=int, default=35)
    discover.add_argument("--llm-max-cost-usd", type=float, default=5)
    discover.add_argument("--apply", action="store_true", required=True)
    archive = actions.add_parser("archive", help="Read a historical Evolve artifact")
    archive.set_defaults(research_action="archive")
    archive.add_argument("artifact", type=Path)
    archive.add_argument(
        "--fedot", type=Path, help="Validate archived proposals against this checkout"
    )
    descriptions = {
        "plan": "Count physical sides and compute budgets in a fixed protocol",
        "run": "Start the Evolve study and check the eligible winner",
        "resume": "Continue a bound study using its original inputs",
        "status": "Read checked progress, proposal provenance and FINAL exposure",
        "report": "Read verified metrics, coverage and decisions",
    }
    for action, description in descriptions.items():
        cmd = actions.add_parser(action, help=description)
        cmd.set_defaults(research_action=action)
        if action == "plan":
            cmd.add_argument("--protocol", required=True, type=Path)
            continue
        add_study_arguments(cmd)
        if action in {"run", "resume"}:
            cmd.add_argument(
                "--apply",
                required=True,
                action="store_true",
                help="Allow physical work",
            )
        if action == "run":
            add_start_arguments(cmd, default_presets=default_presets)


def read_accounting(protocol, control_root):
    from .budget import BudgetLedger

    root = control_root / "ledger"
    if (root / "state.json").exists() or (root / "state.json").is_symlink():
        return BudgetLedger.read_snapshot(root, protocol)
    return None


def read_binding(protocol, workspace, control_root, *, require_evidence=False):
    from .evidence import EvidenceStore

    budget = read_accounting(protocol, control_root)
    if budget is None or not budget.get("study_binding"):
        raise ValueError("bound study is missing its matching budget ledger")
    inputs = budget["study_binding"]
    if any(
        inputs.get(name) != value
        for name, value in (
            ("workspace", str(workspace)),
            ("control_root", str(control_root)),
            ("protocol_path", str(protocol.origin_path)),
            ("protocol_hash", protocol.hash),
        )
    ):
        raise ValueError("saved research study has different owner or protocol")
    binding = None
    if any(
        (workspace / name).exists()
        for name in ("research-evidence.json", "research-evidence.lock")
    ):
        binding = EvidenceStore.open_readonly(
            workspace, protocol, control_root=control_root
        ).study_binding()
    if binding is not None and binding["inputs"] != inputs:
        raise ValueError("workspace and ledger study bindings conflict")
    if binding is None and (require_evidence or budget["tickets"]):
        raise ValueError("bound budget ledger is missing its matching evidence journal")
    return inputs


def _saved_lifecycle(control_root, protocol, workspace):
    from ..controller.supervisor import STATUS_PATH

    service = control_root / STATUS_PATH
    if not service.is_file():
        return None
    saved = json.loads(service.read_text())
    if (
        not isinstance(saved, dict)
        or saved.get("protocol_hash") != protocol.hash
        or saved.get("workspace") != str(workspace)
    ):
        return None
    heartbeat = datetime.fromisoformat(saved["heartbeat_at"])
    age = (datetime.now(timezone.utc) - heartbeat).total_seconds()
    return saved | {"heartbeat_age_seconds": max(age, 0.0)}


def _execute(args):
    action = args.research_action
    if action == "discover":
        from ..__main__ import _stage_inferences
        from .development_run import discover_hypotheses
        from dotenv import dotenv_values

        key_name = "FEDOTLLM_LLM_API_KEY"
        previous = os.environ.get(key_name)
        try:
            if args.env_file is not None:
                key = dotenv_values(args.env_file).get(key_name)
                if not key:
                    raise ValueError("explicit project key unavailable")
                os.environ[key_name] = key
            scout, _, _ = _stage_inferences(args.presets)
            result = discover_hypotheses(
                source=args.fedot,
                workspace=args.workspace,
                inference=scout,
                count=args.count,
                max_queries=args.llm_max_queries,
                max_cost_usd=args.llm_max_cost_usd,
                memory_root=args.memory_root
                or args.workspace.absolute().parent / "hypothesis-memory",
                resume=args.resume,
                scope=args.scope,
                papers=list(args.paper)
                + [json.loads(path.read_text()) for path in args.paper_method],
                max_output_tokens=args.max_output_tokens,
                max_attempt_cost_usd=args.max_attempt_cost_usd,
            )
            return result, 0
        finally:
            if previous is None:
                os.environ.pop(key_name, None)
            else:
                os.environ[key_name] = previous
    if action == "runtime":
        from .protocol import canonical_digest
        from .runtime import runtime_description

        runtime = runtime_description()
        return {"environment_hash": canonical_digest(runtime), "runtime": runtime}, 0
    if action == "archive":
        from .archive import summarize_archive, inspect_archive

        if args.artifact.is_dir():
            return inspect_archive(args.artifact, source=args.fedot), 0
        if args.fedot is not None:
            raise ValueError("--fedot requires an archived quality queue")
        return summarize_archive(args.artifact), 0
    protocol = load_protocol(
        args.protocol.absolute(), verify_manifests=action != "status"
    )
    if action == "plan":
        return protocol.plan(), 0

    workspace, control_root = args.workspace.absolute(), args.control_root.absolute()
    if action in {"status", "report"}:
        from .evidence import EvidenceStore

        accounting_state = read_accounting(protocol, control_root)
        accounting = (
            {
                key: accounting_state[key]
                for key in ("spent", "reserved", "remaining", "unknown")
            }
            if accounting_state is not None
            else None
        )
        lifecycle = (
            _saved_lifecycle(control_root, protocol, workspace)
            if action == "status"
            else None
        )
        if lifecycle and not any(
            (workspace / name).exists()
            for name in ("research-evidence.json", "research-evidence.lock")
        ):
            progress = {"phase": "no_evidence", "final_exposed": False}
        else:
            store = EvidenceStore.open_readonly(
                workspace, protocol, control_root=control_root
            )
            if action == "report":
                if store.study_binding() or (
                    accounting_state and accounting_state.get("study_binding")
                ):
                    read_binding(
                        protocol, workspace, control_root, require_evidence=True
                    )
                return store.verification_report() | {"accounting": accounting}, 0
            progress = store.study_progress()
        return {
            "study_id": protocol.study_id,
            "work_kind": protocol.work_kind,
            "protocol_hash": protocol.hash,
            **progress,
            "accounting": accounting,
            "saved_lifecycle": lifecycle,
        }, 0

    from ..__main__ import _stage_inferences
    from ..controller.release import controller_version
    from ..evaluation.pair_scheduler import SharedPairScheduler
    from .confirmation_run import run_confirmation
    from .development_run import prepare_study, resume_study
    from .protocol import _absolute_path

    controller_hash = controller_version()
    if action == "run":
        _absolute_path(workspace, "workspace")
        _absolute_path(control_root, "control_root")
        if control_root.is_dir():
            owned_paths = {
                "controller.lock",
                "ledger",
                "logs",
                "research_service.lock",
                "research-final-exposure.json",
                "research-final-exposure.lock",
            }
            if any(path.name not in owned_paths for path in control_root.iterdir()):
                raise ValueError("control root contains unowned prior state")
        source = args.fedot.absolute()
        presets = args.presets
        max_pairs = args.max_parallel_pairs
        if max_pairs is None:
            max_pairs = protocol.profile.max_parallel_pairs
    else:
        saved = read_binding(protocol, workspace, control_root)
        require_resume_origin(saved, controller_hash, cli=True)
        source = Path(saved["source"])
        presets = saved["client_preset"]
        max_pairs = saved["max_parallel_pairs"]

    os.environ["FEDOTLLM_REPO_PATH"] = str(source)
    scheduler = SharedPairScheduler(max_pairs)

    def client_factory():
        return _stage_inferences(presets)

    try:
        if action == "run":
            prepare_study(
                protocol,
                source,
                workspace,
                control_root,
                file_path=args.file,
                line=args.line,
                related_files=args.related_file,
                papers=[
                    *args.paper,
                    *(json.loads(path.read_text()) for path in args.paper_method),
                ],
                scheduler=scheduler,
                client_factory=client_factory,
                client_preset=presets,
                controller_hash=controller_hash,
            )
        else:
            resume_study(
                protocol,
                workspace,
                control_root,
                scheduler=scheduler,
                client_factory=client_factory,
                controller_hash=controller_hash,
            )
        if protocol.stop_after_dev:
            from .evidence import EvidenceStore

            store = EvidenceStore.open_readonly(
                workspace, protocol, control_root=control_root
            )
            return {
                "study_id": protocol.study_id,
                "status": "dev_finished",
                "confirmation_allowed": False,
                "progress": store.study_progress(),
            }, 0
        decision = run_confirmation(
            protocol, workspace, control_root, scheduler=scheduler
        )
    finally:
        scheduler.shutdown()
    return decision.to_dict(), 4 if decision.status == "not_evaluated" else 0


def handle(args, parser=None):
    try:
        with redirect_stdout(sys.stderr):
            payload, code = _execute(args)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        print(
            json.dumps({"error": str(exc), "type": type(exc).__name__}), file=sys.stderr
        )
        return 4
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return code
