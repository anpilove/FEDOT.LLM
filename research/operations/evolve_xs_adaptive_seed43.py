"""Check or run three fixed DEV pairs for an Evolve fixer implementation.

No LLM calls, FINAL exposure, process scans, cleanup, or changes to the stock source.
Agent-authored candidate only, with local model-response provenance bound by hashes.
This is a DEV experiment, not independent confirmation or an Evolve success.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import threading
import uuid
from datetime import datetime, timezone

ROOT = Path("/home/jovyan/fedot-evolve-20261128")
LIBRARY = (
    ROOT
    / "releases/229997207fc0250242daec7cfb69e05912559245caed7ac7ba35fdb06417c025/library"
)
SOURCE = ROOT / "runtime-source-v2/FEDOT"
INPUTS = ROOT / "inputs/adaptive-mutation-seed43-15m"
WORKSPACE = ROOT / "evolve/runs/adaptive-mutation-seed43-15m"
CONTROL = ROOT / "evolve/runs/adaptive-mutation-seed43-15m-control"
LAUNCH = ROOT / "evolve/runs/adaptive-mutation-seed43-15m-launch"
PYTHON = ROOT / "runtime-source-v2/venv/bin/python"
SOURCE_HASH = "0fe7d0dce5753b9cce0979056873fb9f90762b5fe6d4505fac3c485fc13e1a45"
PATCHED_HASH = "17f425acf2fcdf5f00c345687d0ba1fe99d3690bacdcb2efe292011257071944"
PATCH_HASH = "7c75a2d7c04129110a9356be5c7709a2378d26b3858a77af7d79b5f38df697ee"
CANDIDATE_SHA = "0d6a072c1bb73a630aa903b2e4fb86d51abf32cbec2cae6eacdc5191219d9e67"
PROTOCOL_SHA = "4cd132c945c8ded456365a6e98ba63a3eb0f4fa22009b7397a14de3c5bf9f822"
PROVENANCE_SHA = "95590243a9c6150f6102157329a379cfef4f217ad043c74a89fe914b8779f5b9"
CONTROLLER_SHA = "6c9aff6308992cc729ca37b5183f333de21a28072659ceb0eda63de59574aff4"


def checked(path):
    if not path.is_absolute() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("absolute, nonredirected owned paths required")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script-sha256", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--detach",
        action="store_true",
        help="Explicitly launch this fixed trial under the shared supervisor",
    )
    parser.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.detach or args.supervise) and not args.apply:
        parser.error("--detach/--supervise require explicit --apply")
    if args.detach and (args.resume or args.supervise):
        parser.error(
            "detached initial launch only; resume requires explicit foreground accounting review"
        )
    script = checked(Path(__file__).absolute())
    if hashlib.sha256(script.read_bytes()).hexdigest() != args.script_sha256:
        raise ValueError("script hash mismatch")
    for digest in (
        PATCHED_HASH,
        PATCH_HASH,
        CANDIDATE_SHA,
        PROTOCOL_SHA,
        PROVENANCE_SHA,
    ):
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(
                "UNFILLED SCAFFOLD: bind real agent candidate, protocol and provenance first"
            )
    for path in (LIBRARY, SOURCE, INPUTS, WORKSPACE, CONTROL, LAUNCH):
        checked(path)
    for name, digest in (
        ("candidate.json", CANDIDATE_SHA),
        ("protocol.json", PROTOCOL_SHA),
        ("provenance.json", PROVENANCE_SHA),
    ):
        if hashlib.sha256(checked(INPUTS / name).read_bytes()).hexdigest() != digest:
            raise ValueError("trial input hash mismatch: " + name)
    provenance = json.loads((INPUTS / "provenance.json").read_text())
    if (
        provenance.get("schema") != "evolve-fixer-provenance-v1"
        or provenance.get("authorship") != "project-evolve-fixer-implementation"
        or provenance.get("study_id") != "adaptive-mutation-seed43-15m"
        or provenance.get("candidate_sha256") != CANDIDATE_SHA
        or provenance.get("source_hash") != SOURCE_HASH
        or provenance.get("patch_hash") != PATCH_HASH
        or provenance.get("patched_source_hash") != PATCHED_HASH
        or not provenance.get("model")
        or not provenance.get("agent_run_id")
    ):
        raise ValueError("agent implementation provenance is missing or mismatched")
    if (
        provenance.get("source_review_supported") is not True
        or provenance.get("local_mechanism_probe_status") != "changed"
    ):
        raise ValueError(
            "successful source review and actual local mechanism check required"
        )
    receipts = provenance.get("model_receipts")
    if not isinstance(receipts, list) or not receipts:
        raise ValueError("durable model receipt files required")
    artifacts = provenance.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError(
            "bound implementation and independent check artifacts required"
        )
    for receipt in receipts + artifacts:
        relative = Path(receipt["path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("receipt paths must remain inside owned inputs")
        receipt_path = checked(INPUTS / relative)
        if hashlib.sha256(receipt_path.read_bytes()).hexdigest() != receipt["sha256"]:
            raise ValueError("agent model receipt hash mismatch")
        if receipt_path.suffix == ".json":
            json.loads(receipt_path.read_text())
        elif relative.as_posix() == "independent-mechanism-probe.py":
            import ast

            ast.parse(receipt_path.read_text())
        else:
            raise ValueError("unexpected provenance artifact format")
    opened_source = json.loads(checked(INPUTS / "agent-opened-source.json").read_text())
    if not any(
        receipt["path"] == "independent-mechanism-probe.py" for receipt in artifacts
    ):
        raise ValueError("independent mechanism probe must be bound to provenance")
    mechanism_code = checked(INPUTS / "independent-mechanism-probe.py").read_text()
    if not isinstance(opened_source, dict) or not opened_source:
        raise ValueError("actual agent opened source required")
    if not any(receipt["path"] == "agent-opened-source.json" for receipt in artifacts):
        raise ValueError("opened source must be bound to agent provenance")
    for name, text in opened_source.items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not name.startswith("fedot/")
        ):
            raise ValueError("opened source path escapes FEDOT")
        if checked(SOURCE / relative).read_text() != text:
            raise ValueError("actual agent source bytes differ from stock")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(LIBRARY), str(SOURCE)]
    from fedotllm.agents.evolve.controller.release import controller_version
    from fedotllm.agents.evolve.execution.checkout import (
        create_experiment_checkout,
        source_fingerprint,
    )
    from fedotllm.agents.evolve.execution.patch import apply_patch
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from fedotllm.agents.evolve.research.analysis import assess_batch
    from fedotllm.agents.evolve.research.budget import (
        BudgetLedger,
        controller_lock,
        write_json_atomic,
    )
    from fedotllm.agents.evolve.research.evidence import EvidenceStore
    from fedotllm.agents.evolve.research.protocol import (
        ResearchProposal,
        Revision,
        canonical_digest,
        load_protocol,
    )
    from fedotllm.agents.evolve.research.runner import evaluate_pairs
    from fedotllm.agents.evolve.research.runtime import verify_runtime
    from fedotllm.agents.evolve.storage.hypothesis import normalized_patch_hash
    from fedotllm.agents.evolve.types import PatchCandidate, PatchEdit

    if (
        controller_version(LIBRARY) != CONTROLLER_SHA
        or source_fingerprint(SOURCE) != SOURCE_HASH
    ):
        raise ValueError("immutable library or stock source changed")
    protocol = load_protocol(INPUTS / "protocol.json")
    verify_runtime(protocol.environment_hash)
    if (
        protocol.study_id != "adaptive-mutation-seed43-15m"
        or not protocol.stop_after_dev
        or protocol.can_confirm
    ):
        raise ValueError("fixed DEV-only protocol required")
    profile = protocol.profile
    if (
        profile.fedot_search_budget_seconds,
        profile.timeout_seconds,
        profile.watchdog_seconds,
        profile.n_jobs_per_job,
        profile.native_policy,
        profile.preset,
        protocol.seeds,
        profile.max_parallel_pairs,
        profile.cpu_capacity,
        profile.with_tuning,
        profile.require_search_ran,
        profile.final_fit_reserve_seconds,
    ) != (900, 1080, 1800, 4, "upstream", "best_quality", (43,), 6, 32, True, True, 0):
        raise ValueError("approved short-budget resource profile changed")
    dev_ids = sorted(b.dataset_id for b in protocol.datasets if b.role == "dev")
    # The protocol SHA binds the exact roster, splits and seeds; no task selection from scores.
    if dev_ids != [
        "fedot-ts-salaries",
        "openml-146818-australian",
        "openml-regression-airfoil-self-noise",
    ]:
        raise ValueError("exact three-case DEV matrix required")
    expected_policy = {
        "version": "group-sign-v1",
        "gain_margin": 0.01,
        "equivalence_margin": 0.005,
        "max_pair_loss": 0.005,
        "family_alpha": 0.05,
        "M": 4,
        "tol": 1e-12,
        "guards": [
            {"problem": "regression", "metric": "rmse", "max_loss": 0.005},
            {"problem": "ts_forecasting", "metric": "mae", "max_loss": 0.005},
        ],
    }
    if protocol.policy.to_dict() != expected_policy:
        raise ValueError("approved scientific criteria changed")
    record = protocol.preliminary_for_slot(1)
    site = record["source_context"]["opened_site"]
    if checked(SOURCE / site["file_path"]).read_text() != site["source_text"]:
        raise ValueError("opened source context changed")
    raw = json.loads((INPUTS / "candidate.json").read_text())
    raw["edits"] = [PatchEdit(**item) for item in raw["edits"]]
    raw["proposed_test_edits"] = [
        PatchEdit(**item) for item in raw["proposed_test_edits"]
    ]
    candidate = PatchCandidate(**raw)
    if any(edit.file_path not in opened_source for edit in candidate.edits):
        raise ValueError("candidate edits an unopened source file")
    if not apply_patch(
        SOURCE, candidate, dry_run=True, expected_fingerprint=PATCHED_HASH
    ):
        raise ValueError(
            "candidate replay does not produce approved complete source bytes"
        )
    if WORKSPACE.exists() != args.resume:
        raise ValueError(
            "fresh run needs absent workspace; existing run needs explicit --resume"
        )
    if CONTROL.exists() and not args.resume:
        raise ValueError("existing control artifacts require explicit --resume")
    if args.resume and not CONTROL.is_dir():
        raise ValueError("resume control ownership missing")
    hypothesis = record["hypothesis"]
    names = (
        "hypothesis",
        "mechanism",
        "intervention",
        "expected_effect",
        "scope_recommendation",
        "falsification",
        "observation",
        "conditions",
        "alternative",
        "revision_intents",
        "claim_scope",
    )
    proposal = ResearchProposal(
        study_id=protocol.study_id,
        proposal_id="adaptive-mutation-agent",
        protocol_hash=protocol.hash,
        source_hash=SOURCE_HASH,
        opened_site=site,
        related_sites=record["source_context"]["related_sites"],
        **{name: hypothesis[name] for name in names},
    )
    binding = {
        "schema": "evolve-fixer-dev-trial-v1",
        "workspace": str(WORKSPACE),
        "control_root": str(CONTROL),
        "protocol_path": str(protocol.origin_path),
        "protocol_hash": protocol.hash,
        "source": str(SOURCE),
        "source_hash": SOURCE_HASH,
        "controller_sha256": CONTROLLER_SHA,
        "script_sha256": args.script_sha256,
        "candidate_sha256": CANDIDATE_SHA,
        "max_parallel_pairs": 6,
        "provenance_sha256": PROVENANCE_SHA,
        "agent_provenance": provenance,
        "test_allowlist_hash": canonical_digest([]),
        "authorship": "project Evolve fixer implementation; agent-authored candidate; no remote model calls",
        "confirmation": "not attempted; DEV pairs only",
    }
    checked_result = {
        "result": "checked",
        "resume": args.resume,
        "protocol_hash": protocol.hash,
        "datasets": dev_ids,
        "physical_sides": 6,
        "concurrent_sides_max": 6,
        "cpu_max": 24,
        "side_deadline_seconds": 1080,
        "watchdog_seconds": 1800,
        "max_side_deadline_sum_seconds": 6480,
        "controller_timeout_seconds": 2400,
        "ml_started": False,
    }
    if not args.apply:
        if (
            args.resume
            and json.loads((CONTROL / "trial-binding.json").read_text()) != binding
        ):
            raise ValueError("saved trial ownership changed")
        print(json.dumps(checked_result))
        return 0
    os.environ.update(
        {
            "FEDOTLLM_REPO_PATH": str(SOURCE),
            "FEDOTLLM_REPO_PYTHON": str(ROOT / "runtime-source-v2/venv/bin/python"),
            "FEDOTLLM_REPO_CACHE": str(ROOT / "runtime/FEDOT"),
            "EVOLVE_OPENML_CACHE": str(ROOT / "prepared-data-57-v1/openml"),
            "EVOLVE_QUALITY_DATA_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    if args.detach or args.supervise:
        from fedotllm.agents.evolve.controller.supervisor import (
            controller_env,
            _run_child,
        )

        env = controller_env(SOURCE, LIBRARY, PYTHON)
        env.pop("FEDOTLLM_LLM_API_KEY", None)
        env.update(LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_TELEMETRY="False")
        if args.detach:
            if LAUNCH.exists():
                raise ValueError(
                    "prior launch artifacts exist; inspect them before any continuation"
                )
            LAUNCH.mkdir(mode=0o700)
            command = [
                str(PYTHON),
                "-I",
                "-B",
                str(script),
                "--script-sha256",
                args.script_sha256,
                "--apply",
                "--supervise",
            ]
            with (LAUNCH / "bootstrap.log").open("xb") as log:
                child = subprocess.Popen(
                    command,
                    cwd=LAUNCH,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
            receipt = {
                "state": "spawned",
                "time": datetime.now(timezone.utc).isoformat(),
                "pid": child.pid,
                "command": command,
                "script_sha256": args.script_sha256,
                "protocol_hash": protocol.hash,
                "candidate_sha256": CANDIDATE_SHA,
                "affected_paths": [str(WORKSPACE), str(CONTROL), str(LAUNCH)],
            }
            write_json_atomic(LAUNCH / "launch.json", receipt)
            print(json.dumps(receipt))
            return 0
        if not LAUNCH.is_dir():
            raise ValueError("owned initial launch directory missing")
        command = [
            str(PYTHON),
            "-I",
            "-B",
            str(script),
            "--script-sha256",
            args.script_sha256,
            "--apply",
        ]
        if args.resume:
            command.append("--resume")
        state = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "command": command,
            "protocol_hash": protocol.hash,
            "script_sha256": args.script_sha256,
        }
        lock = threading.Lock()

        def heartbeat(stage=None, **fields):
            with lock:
                if stage is not None:
                    state["state"] = stage
                state.update(
                    fields, heartbeat_at=datetime.now(timezone.utc).isoformat()
                )
                write_json_atomic(LAUNCH / "status.json", state)

        with controller_lock(LAUNCH):
            heartbeat("starting", child_running=False)
            log_path = LAUNCH / ("trial-" + uuid.uuid4().hex + ".log")
            try:
                outcome = _run_child(
                    command,
                    cwd=LAUNCH,
                    env=env,
                    timeout=2400,
                    poll=30,
                    log_path=log_path,
                    heartbeat=heartbeat,
                )
            except BaseException:
                heartbeat("interrupted", child_running=None, log=str(log_path))
                raise
            reaped = (
                outcome.reaped_returncode
                if outcome.reaped_returncode is not None
                else outcome.returncode
            )
            heartbeat(
                "timed_out" if outcome.timed_out else "exited",
                child_running=False if reaped is not None else None,
                returncode=outcome.returncode,
                reaped_returncode=reaped,
                log=str(log_path),
            )
            return outcome.returncode if outcome.returncode is not None else 3
    with controller_lock(CONTROL):
        binding_path = CONTROL / "trial-binding.json"
        if args.resume:
            if json.loads(binding_path.read_text()) != binding:
                raise ValueError("saved trial ownership changed")
        else:
            WORKSPACE.mkdir(mode=0o700)
            write_json_atomic(binding_path, binding)
        ledger = BudgetLedger(CONTROL / "ledger", protocol)
        ledger.bind_study(binding)
        store = EvidenceStore(WORKSPACE, protocol, control_root=CONTROL)
        store.bind_study(binding, test_nodes=[])
        store.record_proposal(proposal)
        revision = store.saved_revision("r1")
        if revision is None:
            checkout = create_experiment_checkout(
                SOURCE,
                WORKSPACE,
                run_id="adaptive-mutation-agent",
                candidate_id=candidate.candidate_id,
            )
            if (
                not apply_patch(checkout, candidate)
                or source_fingerprint(checkout) != PATCHED_HASH
            ):
                raise ValueError("applied candidate differs from reviewed source")
            if (
                normalized_patch_hash(candidate, SOURCE_HASH, checkout=checkout)
                != PATCH_HASH
            ):
                raise ValueError("applied normalized patch identity differs")
            from fedotllm.agents.evolve.controller.probes import compare_behavior_probe

            mechanism = compare_behavior_probe(SOURCE, checkout, mechanism_code)
            write_json_atomic(WORKSPACE / "mechanism-probe.json", mechanism)
            if (
                mechanism.get("status") != "changed"
                or mechanism.get("stock", {}).get("status") != "ok"
                or mechanism.get("patched", {}).get("status") != "ok"
            ):
                raise ValueError(
                    "exact server runtime did not confirm the proposed mechanism"
                )
            revision = Revision(
                protocol.study_id,
                proposal.proposal_id,
                "r1",
                protocol.hash,
                SOURCE_HASH,
                PATCH_HASH,
                PATCHED_HASH,
                checkout,
                SOURCE,
                "patch",
                candidate,
                opened_files=tuple(sorted(opened_source)),
            )
            store.record_revision(revision)
        started = datetime.now(timezone.utc).isoformat()
        write_json_atomic(
            CONTROL / "trial-status.json",
            {
                "state": "running",
                "started_at": started,
                "script_sha256": args.script_sha256,
                "binding": binding,
            },
        )
        scheduler = SharedPairScheduler(6)
        try:
            # Same canonical authenticated native sides, scheduled concurrently for a
            # user-authorized short exploratory comparison. Pair assembly remains canonical.
            import time
            from fedotllm.agents.evolve.research import runner
            from fedotllm.agents.evolve.research.data import prepare_data_contract

            protocol.check_scientific_roster()
            store.check_lineage()
            runner._validate_revision(protocol, revision)
            recovered = store.recover_worker_accounting(ledger)
            bindings = [
                binding for binding in protocol.datasets if binding.role == "dev"
            ]
            contracts = {
                binding.dataset_id: prepare_data_contract(protocol, binding)
                for binding in bindings
            }
            cases = [
                (binding, seed, side)
                for binding in bindings
                for seed in protocol.seeds
                for side in ("stock", "patch")
            ]
            submitted = time.monotonic()

            def run_one(case):
                binding, seed, side = case
                return runner._run_side(
                    protocol,
                    revision,
                    binding,
                    seed,
                    side,
                    "dev",
                    contracts[binding.dataset_id],
                    ledger,
                    store,
                    time.monotonic() - submitted,
                    recovered,
                )

            scheduler.run_group(cases, run_one)
            pairs = evaluate_pairs(
                protocol=protocol,
                revision=revision,
                role="dev",
                scheduler=scheduler,
                ledger=ledger,
                store=store,
            )
            assessment = assess_batch(protocol, pairs)
            report = {
                "scope": "DEV-only intermediate metric experiment; not independent confirmation",
                "authorship": binding["authorship"],
                "protocol_hash": protocol.hash,
                "source_hash": SOURCE_HASH,
                "patch_hash": PATCH_HASH,
                "assessment": assessment.to_dict(),
                "pairs": [pair.to_dict() for pair in pairs],
                "accounting": ledger.snapshot(),
            }
            write_json_atomic(WORKSPACE / "paired-result.json", report)
            write_json_atomic(
                CONTROL / "trial-status.json",
                {
                    "state": "completed",
                    "started_at": started,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "assessment": assessment.to_dict(),
                    "report": str(WORKSPACE / "paired-result.json"),
                },
            )
            print(
                json.dumps(
                    {
                        "result": "completed",
                        "assessment": assessment.to_dict(),
                        "report": str(WORKSPACE / "paired-result.json"),
                    }
                )
            )
            return 3 if assessment.signal == "invalid" else 0
        except BaseException as error:
            write_json_atomic(
                CONTROL / "trial-status.json",
                {
                    "state": "interrupted",
                    "started_at": started,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(error).__name__,
                    "resume": "explicit --apply --resume only after accounting review",
                },
            )
            raise
        finally:
            scheduler.shutdown()
            write_json_atomic(CONTROL / "accounting.json", ledger.snapshot())
            if source_fingerprint(SOURCE) != SOURCE_HASH:
                raise ValueError("immutable source changed during experiment")


if __name__ == "__main__":
    raise SystemExit(main())
