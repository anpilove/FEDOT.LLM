"""Run and supervise a single, explicitly selected research-controller child."""

from concurrent.futures import Future, TimeoutError as FutureTimeout
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
import threading
import time
import uuid

from ..execution.guard import repo_root
from ..execution.process import clean_subprocess_env, run_worker
from .release import controller_version

DEFAULT_DURATION = 43200
DEFAULT_POLL = 30
_CLEANUP_SECONDS = 8
STATUS_PATH = Path("logs/research_service_status.json")


def controller_env(source, release, python):
    """Forward just the explicit controller environment, keeping workers isolated."""
    extra = {
        name: os.environ[name]
        for name in (
            "FEDOTLLM_LLM_API_KEY",
            "FEDOTLLM_REPO_CACHE",
            "EVOLVE_QUALITY_DATA_CACHE",
            "EVOLVE_OPENML_CACHE",
            "SKLEARN_DATA",
        )
        if name in os.environ
    }
    extra.update(
        {
            "FEDOTLLM_REPO_PATH": str(source),
            "FEDOTLLM_REPO_PYTHON": python,
            "EVOLVE_QUALITY_DATA_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
            # Import the selected release before any code from the FEDOT root.
            "PYTHONPATH": os.pathsep.join(map(str, (release, source))),
        }
    )
    return clean_subprocess_env(source, repo_root=release, extra=extra)


def service_arguments(parser):
    parser.add_argument("--expected-controller-sha256", required=True)
    parser.add_argument("--duration-seconds", type=float, default=DEFAULT_DURATION)
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL)


def check_service_options(args, release):
    for name in ("duration_seconds", "poll_seconds"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    actual = controller_version(release)
    if actual != args.expected_controller_sha256:
        raise ValueError(
            f"controller hash mismatch: expected {args.expected_controller_sha256}, got {actual}"
        )
    return actual


def controller_arguments(args):
    """Serialize only the typed arguments understood by the public research CLI."""
    argv = [
        args.action,
        "--protocol",
        str(args.protocol),
        "--workspace",
        str(args.workspace),
        "--control-root",
        str(args.control_root),
        "--apply",
    ]
    if args.action == "run":
        argv += ["--fedot", str(args.fedot), "--presets", args.presets]
        for key in ("file", "line", "max_parallel_pairs"):
            value = getattr(args, key)
            if value is not None:
                argv += ["--" + key.replace("_", "-"), str(value)]
        for key in ("related_file", "paper", "paper_method"):
            for value in getattr(args, key):
                argv += ["--" + key.replace("_", "-"), str(value)]
    return argv


def _now():
    return datetime.now(timezone.utc).isoformat()


def _run_child(command, *, cwd, env, timeout, poll, log_path, heartbeat):
    """Maintain a heartbeat while the shared watchdog owns the exact child."""
    cancellation = threading.Event()
    future = Future()

    def execute():
        try:
            future.set_result(
                run_worker(
                    command,
                    cwd=cwd,
                    env=env,
                    timeout=timeout,
                    watchdog_timeout=timeout,
                    log_path=log_path,
                    cancellation_event=cancellation,
                    on_spawned=lambda pid: heartbeat(
                        "running", child_running=True, pid=pid
                    ),
                )
            )
        except BaseException as exc:
            future.set_exception(exc)

    thread = threading.Thread(
        target=execute, daemon=True, name="evolve-study-controller"
    )
    thread.start()
    deadline = time.monotonic() + timeout + _CLEANUP_SECONDS
    try:
        while not future.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    "owned research controller exceeded its cleanup deadline"
                )
            try:
                future.result(timeout=min(poll, remaining))
            except FutureTimeout:
                heartbeat()
        return future.result()
    finally:
        cancellation.set()
        if not future.done():
            try:
                future.result(timeout=_CLEANUP_SECONDS)
            except FutureTimeout as exc:
                raise RuntimeError(
                    "owned research controller cleanup is unconfirmed"
                ) from exc


def service_inputs(args, release):
    """Check paths and owner without acquiring a lock or starting work."""
    from ..execution.checkout import source_fingerprint
    from ..research.cli import read_binding
    from ..research.protocol import _absolute_path, load_protocol, require_resume_origin

    protocol = load_protocol(_absolute_path(args.protocol, "protocol"))
    workspace = _absolute_path(args.workspace, "workspace")
    control_root = _absolute_path(args.control_root, "control_root")
    if args.action == "run":
        source = _absolute_path(args.fedot, "FEDOT source")
        args.paper_method = [path.resolve(strict=True) for path in args.paper_method]
        if workspace.exists():
            raise ValueError(
                f"workspace already exists; use resume for a bound study: {workspace}"
            )
    else:
        saved = read_binding(protocol, workspace, control_root)
        require_resume_origin(saved, args.expected_controller_sha256, cli=True)
        source = Path(saved["source"])
    if (
        not (source / "fedot").is_dir()
        or source_fingerprint(source) != protocol.source_hash
    ):
        raise ValueError("immutable source fingerprint differs from protocol")
    if any(
        first.is_relative_to(second) or second.is_relative_to(first)
        for first, second in (
            (workspace, control_root),
            (workspace, source),
            (control_root, source),
            (workspace, release),
            (control_root, release),
        )
    ):
        raise ValueError(
            "workspace and control artifacts must be separate from source and release"
        )
    return protocol, source, workspace, control_root


def run_service(args):
    """Keep lifecycle artifacts outside the study workspace and defer all decisions."""
    from ..research.budget import _directory, _locked_file, write_json_atomic

    release = repo_root()
    version = check_service_options(args, release)
    protocol, source, workspace, control_root = service_inputs(args, release)
    nonce = uuid.uuid4().hex
    run_root = control_root / "logs" / f"controller-{nonce}"
    status_path = control_root / STATUS_PATH
    log_path = run_root / "controller.log"
    python = str(Path(sys.executable).absolute())
    command = [
        python,
        "-B",
        "-m",
        "fedotllm.agents.evolve",
        *controller_arguments(args),
    ]
    with _locked_file(
        _directory(control_root) / "research_service.lock", nonblocking=True
    ):
        run_root.mkdir(parents=True)
        state = {
            "study_id": protocol.study_id,
            "protocol_hash": protocol.hash,
            "controller_sha256": version,
            "workspace": str(workspace),
            "action": args.action,
            "command": command,
            "attempt": nonce,
            "started_at": _now(),
            "log": str(log_path),
        }
        write_lock = threading.Lock()

        def heartbeat(stage=None, **fields):
            with write_lock:
                if stage is not None:
                    state["state"] = stage
                state.update(fields, heartbeat_at=_now())
                write_json_atomic(status_path, state)

        heartbeat("starting", child_running=False)
        try:
            outcome = _run_child(
                command,
                cwd=run_root,
                env=controller_env(source, release, python),
                timeout=args.duration_seconds,
                poll=args.poll_seconds,
                log_path=log_path,
                heartbeat=heartbeat,
            )
        except BaseException as error:
            # A missed cleanup acknowledgment cannot prove the child is gone.
            try:
                heartbeat("interrupted", child_running=None)
                write_json_atomic(run_root / "lifecycle.json", state)
            except OSError as audit_error:
                if hasattr(error, "add_note"):
                    error.add_note(
                        f"Could not publish supervisor interruption: {audit_error}"
                    )
            raise
        reaped = outcome.reaped_returncode
        if reaped is None:
            reaped = outcome.returncode
        child_running = None if reaped is None else False
        state_name = (
            "timed_out"
            if outcome.timed_out
            else "cancelled"
            if outcome.cancelled
            else "exited"
        )
        heartbeat(
            state_name,
            child_running=child_running,
            returncode=outcome.returncode,
            reaped_returncode=reaped,
            cancelled=outcome.cancelled,
            supervisor_finished_at=_now(),
        )
        write_json_atomic(run_root / "lifecycle.json", state)
    if outcome.timed_out:
        return state, 124
    return state, outcome.returncode if outcome.returncode is not None else 3
