"""Serve or inspect Evolve through the research controller."""

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "launch":
        from .launch import main as launch

        return launch(argv[1:])
    parser = argparse.ArgumentParser(description="FEDOT.LLM Evolve Controller")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Show module location and release hash")
    status = sub.add_parser(
        "status", help="Read checked study progress or a saved legacy snapshot"
    )
    status.add_argument("--workspace", type=Path, required=True)
    status.add_argument("--protocol", type=Path)
    status.add_argument("--control-root", type=Path)
    diagnosis = sub.add_parser("diagnose", help="Explain saved historical artifacts")
    diagnosis.add_argument("--workspace", type=Path, required=True)
    diagnosis.add_argument("--stale-supervisor-seconds", type=float, default=900)
    diagnosis.add_argument("--stale-worker-seconds", type=float, default=3600)
    sub.add_parser("launch", help="Check or launch a release; default is read-only")
    serve = sub.add_parser("serve", help="Supervise one explicit run or resume")
    from ..research.cli import add_start_arguments, add_study_arguments, DEFAULT_PRESETS
    from .supervisor import service_arguments

    actions = serve.add_subparsers(dest="action", required=True)
    for action in ("run", "resume"):
        command = actions.add_parser(action)
        add_study_arguments(command)
        service_arguments(command)
        command.add_argument("--apply", required=True, action="store_true")
        if action == "run":
            add_start_arguments(command, default_presets=DEFAULT_PRESETS)

    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            from .release import controller_version

            payload, status_code = (
                {
                    "name": "FEDOT.LLM Evolve Controller",
                    "module": __package__,
                    "path": str(Path(__file__).parent),
                    "controller_sha256": controller_version(),
                },
                0,
            )
        elif args.command == "status":
            if args.protocol is not None or args.control_root is not None:
                if args.protocol is None or args.control_root is None:
                    parser.error(
                        "--protocol and --control-root must be supplied together"
                    )
                from ..research.cli import handle

                args.research_action = "status"
                return handle(args)
            path = args.workspace / "logs/service_status.json"
            if not path.is_file():
                path = args.workspace / "service_status.json"
            payload = json.loads(path.read_text())
            if not isinstance(payload, dict):
                parser.error(f"invalid archived status object: {path}")
            status_code = 0
        elif args.command == "diagnose":
            from .diagnose import diagnose_run

            payload = diagnose_run(
                args.workspace,
                stale_supervisor_seconds=args.stale_supervisor_seconds,
                stale_worker_seconds=args.stale_worker_seconds,
            )
            status_code = (
                0 if payload.get("state") in {"progressing", "terminal"} else 2
            )
        else:
            from .supervisor import run_service

            payload, status_code = run_service(args)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
    return status_code


if __name__ == "__main__":
    raise SystemExit(main())
