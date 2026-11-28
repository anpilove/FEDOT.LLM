"""Validate or launch one fixed Evolve research controller from an immutable release.

No SSH, process discovery, source modification, cleanup or arbitrary commands.
The default check mode reads files only; launch mode creates explicitly listed
controller artifacts and starts the named supervisor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import signal
import sys
from contextlib import contextmanager, ExitStack, nullcontext
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True


@contextmanager
def previous_run_guard(
    run: Path, *, allow_stale: bool = False, stale_after_seconds: float = 900
):
    """Require a terminal run or explicitly acknowledge a stale, lock-free run."""
    import fcntl
    from fedotllm.agents.evolve.execution.storage_guard import terminal_service_record

    if not run.is_absolute() or run.is_symlink() or not run.is_dir():
        raise ValueError("previous-run must be an existing absolute run directory")
    with ExitStack() as stack:
        for name in (".quality_service.lock", ".quality_queue.lock"):
            path = run / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"missing previous run lock: {path}")
            lock = stack.enter_context(path.open("r"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"previous run is active: {run}") from exc
        state = json.loads((run / "logs/service_status.json").read_text())
        terminal_states = {
            "artifact_error",
            "storage_error",
            "completed",
            "duration_exhausted",
            "restart_exhausted",
            "hunt_budget_exhausted",
            "hunt_campaigns_exhausted",
        }
        if (
            state.get("state") not in terminal_states
            or state.get("child_running") is not False
        ):
            fallback = terminal_service_record(run / "logs/service-launch.log")
            if (
                fallback is not None
                and fallback.get("state") in terminal_states
                and fallback.get("child_running") is False
                and fallback.get("active_child") is None
            ):
                state = fallback
        terminal = (
            state.get("state") in terminal_states
            and state.get("child_running") is False
            and state.get("active_child") is None
        )
        if terminal:
            yield {
                "path": str(run),
                "state": state["state"],
                "locks": "both acquired nonblocking; no active owner",
            }
            return
        heartbeat = state.get("heartbeat_at")
        try:
            parsed = datetime.fromisoformat(str(heartbeat).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            age = max(
                0.0,
                (
                    datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)
                ).total_seconds(),
            )
        except (TypeError, ValueError):
            age = None
        stale = (
            allow_stale
            and state.get("state") in {"running", "starting"}
            and state.get("child_running") is True
            and isinstance(state.get("active_child"), dict)
            and age is not None
            and age > stale_after_seconds
        )
        if not stale:
            raise ValueError(f"previous run has no terminal lifecycle evidence: {run}")
        yield {
            "path": str(run),
            "state": "stale_unconfirmed",
            "saved_state": state.get("state"),
            "locks": "both acquired nonblocking; no active owner at check time",
            "heartbeat_at": heartbeat,
            "heartbeat_age_seconds": age,
            "active_child_log": state.get("active_child", {}).get("log"),
            "terminal_outcome": "unknown; previous run artifacts preserved",
        }


def main(argv=None) -> int:
    from ..research.cli import DEFAULT_PRESETS, add_start_arguments, add_study_arguments
    from ..research.protocol import _absolute_path
    from ..storage.journal import write_json_atomic
    from .supervisor import (
        check_service_options,
        controller_arguments,
        controller_env,
        service_arguments,
        service_inputs,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "launch"), default="check")
    parser.add_argument(
        "--resume", action="store_true", help="Resume a bound research workspace"
    )
    parser.add_argument("--controller-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--data-cache", type=Path)
    parser.add_argument("--previous-run", type=Path)
    parser.add_argument("--allow-stale-previous-run", action="store_true")
    add_study_arguments(parser)
    add_start_arguments(parser, default_presets=DEFAULT_PRESETS, detached=True)
    service_arguments(parser)
    args = parser.parse_args(argv)
    args.action = "resume" if args.resume else "run"
    try:
        if not args.controller_root.is_absolute() or not args.python.is_absolute():
            raise ValueError("controller-root and python must be absolute")
        if not args.python.is_file():
            raise ValueError("selected Python does not exist")
        # Preserve the venv interpreter path, resolving only the release alias.
        python = str(args.python)
        release = (args.controller_root / "fedotllm").resolve().parent
        if not (release / "fedotllm/agents/evolve/controller").is_dir():
            raise ValueError("controller release is missing")
        version = check_service_options(args, release)
        if args.resume and (
            args.fedot is not None
            or args.file is not None
            or args.line is not None
            or args.related_file
            or args.paper
            or args.paper_method
            or args.max_parallel_pairs is not None
            or args.presets != DEFAULT_PRESETS
        ):
            raise ValueError("resume uses the original study inputs")
        if not args.resume and args.fedot is None:
            raise ValueError("--fedot-source is required to start a study")
        protocol, source, workspace, control_root = service_inputs(args, release)
        if not args.resume and (
            control_root.exists()
            or not workspace.parent.is_dir()
            or not control_root.parent.is_dir()
        ):
            raise ValueError(
                "new workspace and control root require existing parents and unused paths"
            )
        if not args.resume and (args.file is None) != (args.line is None):
            raise ValueError("--file and --line must be supplied together")
        if args.resume:
            from ..research.cli import read_binding

            max_pairs = read_binding(protocol, workspace, control_root)[
                "max_parallel_pairs"
            ]
        else:
            max_pairs = args.max_parallel_pairs
            if max_pairs is None:
                max_pairs = protocol.profile.max_parallel_pairs
        if not 1 <= max_pairs <= protocol.profile.max_parallel_pairs:
            raise ValueError("pair limit exceeds the approved protocol")
        plan = protocol.plan(max_parallel_pairs=max_pairs)
        protocol.check_scientific_roster(plan)
        env = controller_env(source, release, python)
        if args.data_cache is not None:
            data_cache = _absolute_path(args.data_cache, "data cache")
            if not data_cache.is_dir():
                raise ValueError(f"prepared data cache does not exist: {data_cache}")
            env["EVOLVE_QUALITY_DATA_CACHE"] = str(data_cache)
        if args.previous_run is not None and args.resume:
            raise ValueError(
                "--previous-run is available only for a new isolated study"
            )
        if args.allow_stale_previous_run and args.previous_run is None:
            raise ValueError("--allow-stale-previous-run requires --previous-run")
        if (
            args.previous_run is not None
            and args.previous_run.parent.resolve() != workspace.parent
        ):
            raise ValueError("previous-run must belong to the same run directory")
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    command = [
        python,
        "-B",
        "-m",
        "fedotllm.agents.evolve.controller",
        "serve",
        *controller_arguments(args),
        "--expected-controller-sha256",
        version,
        "--duration-seconds",
        str(args.duration_seconds),
        "--poll-seconds",
        str(args.poll_seconds),
    ]
    audit = {
        "mode": args.mode,
        "time": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "controller_sha256": version,
        "controller_root": str(release),
        "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fedot_source_sha256": protocol.source_hash,
        "protocol_hash": protocol.hash,
        "profile": protocol.profile.to_dict() | {"max_parallel_pairs": max_pairs},
        "affected_paths": [str(workspace), str(control_root)],
        "result": "checked",
    }
    guard = (
        previous_run_guard(args.previous_run, allow_stale=args.allow_stale_previous_run)
        if args.previous_run is not None
        else nullcontext()
    )
    with guard as previous:
        if previous is not None:
            audit["previous_run"] = previous
        if args.mode == "launch":
            import uuid

            if not args.resume:
                control_root.mkdir()
            launch_root = control_root / "logs" / f"launch-{uuid.uuid4().hex}"
            launch_root.mkdir(parents=True)
            path = launch_root / "launch_audit.json"
            audit["result"] = "reserved"
            write_json_atomic(path, audit)
            try:
                with (launch_root / "service.log").open("x") as output:
                    proc = subprocess.Popen(
                        command,
                        cwd=launch_root,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
            except OSError as exc:
                audit.update(
                    result="launch_failed", error=f"{type(exc).__name__}: {exc}"
                )
                write_json_atomic(path, audit)
                raise
            audit.update(result="spawned", pid=proc.pid, audit_path=str(path))
            try:
                write_json_atomic(path, audit)
            except OSError as original:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                    if hasattr(original, "add_note"):
                        original.add_note(
                            f"owned supervisor cleanup failed: {cleanup_error}"
                        )
                raise
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
