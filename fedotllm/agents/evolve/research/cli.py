"""Command-line entry points for the local research prototype."""

from contextlib import redirect_stdout
import json
import sys
from pathlib import Path

from .protocol import load_protocol


def register(subparsers, *, default_presets):
    parser = subparsers.add_parser(
        "research", help="Plan, run or inspect a controlled FEDOT study"
    )
    actions = parser.add_subparsers(dest="research_action", required=True)
    actions.add_parser(
        "runtime", help="Fingerprint this Python and its ML distributions"
    )
    audit = actions.add_parser(
        "archive", help="Summarize a local composite v19 archive"
    )
    audit.add_argument("artifact", type=Path)
    descriptions = {
        "plan": "Count the physical sides and compute budgets in a fixed protocol",
        "run": "Prepare two revisions and evaluate the eligible winner",
        "confirm": "Select and verify a revision from a sealed DEV study",
        "status": "Read measured side counts, frozen revision and FINAL exposure",
        "report": "Read verified metrics, coverage and decisions for the approved study",
    }
    for action, description in descriptions.items():
        cmd = actions.add_parser(action, help=description)
        cmd.add_argument("--protocol", required=True, type=Path)
        if action == "plan":
            continue
        cmd.add_argument("--workspace", required=True, type=Path)
        cmd.add_argument("--control-root", required=True, type=Path)
        if action in {"run", "confirm"}:
            cmd.add_argument(
                "--apply",
                required=True,
                action="store_true",
                help="Allow physical work",
            )
        if action == "run":
            cmd.add_argument(
                "--fedot",
                required=True,
                type=Path,
                help="Explicit immutable FEDOT checkout",
            )
            cmd.add_argument("--file", help="Relative source path for the study")
            cmd.add_argument(
                "--related-file",
                action="append",
                default=[],
                help="Read an additional runtime module or JSON settings file; repeat for each file",
            )
            cmd.add_argument("--line", type=int)
            cmd.add_argument(
                "--paper",
                action="append",
                default=[],
                help="Optional DOI, arXiv ID or URL (unread reference)",
            )
            cmd.add_argument("--presets", default=default_presets)
            cmd.add_argument(
                "--paper-method",
                action="append",
                default=[],
                type=Path,
                help="JSON with reference, excerpt, provenance and applicability; supplied excerpt only",
            )


def _execute(args):
    if args.research_action == "runtime":
        from .protocol import canonical_digest
        from .runtime import runtime_description

        runtime = runtime_description()
        return {"environment_hash": canonical_digest(runtime), "runtime": runtime}, 0
    if args.research_action == "archive":
        from .archive import summarize_archive

        return summarize_archive(args.artifact), 0
    protocol = load_protocol(args.protocol.absolute())
    if args.research_action == "plan":
        return protocol.plan(), 0

    workspace, control_root = args.workspace.absolute(), args.control_root.absolute()
    if args.research_action in {"status", "report"}:
        from .evidence import EvidenceStore

        store = EvidenceStore.open_readonly(
            workspace, protocol, control_root=control_root
        )
        if args.research_action == "report":
            from .budget import BudgetLedger

            report = store.verification_report()
            ledger_root = control_root / "ledger"
            if (ledger_root / "state.json").is_file() and (
                ledger_root / "ledger.lock"
            ).is_file():
                state = BudgetLedger(ledger_root, protocol).snapshot()
                report["accounting"] = {
                    key: state[key]
                    for key in ("spent", "reserved", "remaining", "unknown")
                }
            else:
                report["accounting"] = None
            return report, 0
        frozen = store.load_frozen()
        receipts = {
            role: store.checked_receipts(role, protocol.hash)
            for role in ("calibration", "dev", "selection", "final")
        }
        return {
            "study_id": protocol.study_id,
            **(
                {"work_kind": protocol.work_kind}
                if protocol.work_kind is not None
                else {}
            ),
            "protocol_hash": protocol.hash,
            "proposal_id": store.checked_proposal_id(),
            "recorded_sides": {
                role: len(records) for role, records in receipts.items()
            },
            "measured_sides": {
                role: sum(
                    r.status == "ok" and r.metric_valid and r.metric is not None
                    for r in records
                )
                for role, records in receipts.items()
            },
            "final_exposed": store.load_exposed() is not None,
            "frozen_revision": frozen.revision.revision_id if frozen else None,
        }, 0

    from ..evaluation.pair_scheduler import SharedPairScheduler
    from .confirmation_run import run_confirmation

    scheduler = SharedPairScheduler(protocol.profile.max_parallel_pairs)
    try:
        if args.research_action == "run":
            from ..__main__ import _stage_inferences
            from .development_run import prepare_study

            prepare_study(
                protocol,
                args.fedot.absolute(),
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
                client_factory=lambda: _stage_inferences(args.presets),
            )
        decision = run_confirmation(
            protocol, workspace, control_root, scheduler=scheduler
        )
    finally:
        scheduler.shutdown()
    return decision.to_dict(), 4 if decision.status == "not_evaluated" else 0


def handle(args, parser):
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
