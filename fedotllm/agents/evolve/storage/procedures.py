"""Immutable local procedures and controller-owned technical evidence projection.

The library is an explicit trust boundary: only approvals whose validation and
proposal exist in this root are eligible. A snapshot is checked at run start;
its returned value is then independent of later lifecycle events.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import stat
import threading
from typing import Any, Iterable
import uuid

PROCEDURE_STEPS = frozenset(
    {
        "read_source",
        "inspect_signature",
        "inspect_docs",
        "run_probe",
        "single_observation",
        "exact_search",
    }
)
TECHNICAL_ACTIONS = PROCEDURE_STEPS | {
    "apply_patch",
    "probe_preflight",
    "patch_proposed",
    "probe_repair",
}
TECHNICAL_STATUSES = frozenset({"passed", "failed", "not_evaluated"})
TECHNICAL_REASONS = frozenset(
    {
        "ok",
        "missing_probe",
        "observation_count",
        "probe_runtime_error",
        "probe_timeout",
        "apply_failed",
        "apply_error",
        "no_patch",
        "model_error",
        "budget_exhausted",
        "no_change",
        "repaired",
        "scope_violation",
    }
)
PROCEDURE_CONDITIONS = TECHNICAL_REASONS | {"always"}
REVOKE_REASONS = frozenset(
    {
        "missing_probe",
        "observation_count",
        "probe_runtime_error",
        "probe_timeout",
        "apply_failed",
        "apply_error",
        "scope_violation",
    }
)
STEP_TEXT = {
    "read_source": "Read the relevant source before changing it.",
    "inspect_signature": "Inspect the callable signature and accepted arguments.",
    "inspect_docs": "Inspect the relevant documentation and stated contract.",
    "run_probe": "Execute the target through the existing probe tool.",
    "single_observation": "Return one relevant observation from the target execution.",
    "exact_search": "Search for exact definitions and call sites before editing.",
}
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}\Z")
_BUCKETS = ("candidates", "validations", "lifecycle", "snapshots")
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()
_PROPOSAL_KEYS = frozenset(
    {
        "schema_version",
        "kind",
        "steps",
        "conditions",
        "source_hash",
        "contract_hash",
        "model_hash",
        "evidence_ids",
        "parent_id",
    }
)
_IDENTITIES = ("source_hash", "contract_hash", "model_hash")
_ADMISSION_TOKEN = object()
_CONTROLLER_TOKEN = object()


class ControllerValidationReceipt:
    """An in-process evaluator result, deliberately unavailable from JSON."""

    def __init__(
        self, report: dict[str, Any], proof: dict[str, Any], *, _token: object = None
    ):
        if _token is not _CONTROLLER_TOKEN:
            raise ValueError(
                "validation receipts must be issued by the replay controller"
            )
        self.report = json.loads(_canonical(report))
        self.proof = json.loads(_canonical(proof))
        self._seal = content_hash({"report": self.report, "proof": self.proof})


class ProcedureSnapshot(dict):
    """A sealed runtime value minted only after same-library admission."""

    def __init__(self, payload: dict[str, Any], *, _token: object = None):
        if _token is not _ADMISSION_TOKEN:
            raise ValueError(
                "runtime snapshots must be admitted by a procedure library"
            )
        super().__init__(json.loads(_canonical(payload)))
        self._seal = content_hash(self)


class ValidationSnapshot(dict):
    """Proposed instructions accepted only by the explicit validation interface."""

    def __init__(self, payload: dict[str, Any], *, _token: object = None):
        if _token is not _ADMISSION_TOKEN:
            raise ValueError("validation snapshots must use the validation factory")
        super().__init__(json.loads(_canonical(payload)))
        self._seal = content_hash(self)


def _canonical(payload: Any) -> bytes:
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("object is not canonical JSON") from exc


def content_hash(payload: Any) -> str:
    """The stable SHA-256 identity shared by evidence and library objects."""
    return hashlib.sha256(_canonical(payload)).hexdigest()


CONTRACT_HASH = content_hash(
    {"technical_protocol": 1, "steps": sorted(PROCEDURE_STEPS)}
)


def procedure_model_hash(inference: Any) -> str:
    """Bind to the configured model and explicit generation settings, not secrets."""
    config = getattr(inference, "config", None)
    if config is None:
        return content_hash(
            {
                "module": type(inference).__module__,
                "qualname": type(inference).__qualname__,
            }
        )

    def field(value: Any, key: str, default: Any = None) -> Any:
        return (
            value.get(key, default)
            if isinstance(value, dict)
            else getattr(value, key, default)
        )

    params = field(config, "completion_params", {}) or {}
    return content_hash(
        {
            "provider": field(config, "provider"),
            "model_name": field(config, "model_name"),
            "completion_params": {
                key: field(params, key)
                for key in ("temperature", "top_p", "seed", "max_tokens")
            },
        }
    )


def _hash(value: Any, label: str = "hash") -> str:
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"invalid {label}: expected lowercase SHA-256")
    return value


def _keys(value: Any, expected: set[str] | frozenset[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"invalid {label} fields")
    if type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        raise ValueError(f"invalid {label} schema version")


def _enum_list(
    value: Any, choices: Iterable[str], label: str, *, maximum: int, minimum: int = 0
) -> None:
    if (
        not isinstance(value, list)
        or not minimum <= len(value) <= maximum
        or any(not isinstance(item, str) or item not in choices for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"invalid {label}")


def _proposal(value: Any) -> None:
    _keys(value, _PROPOSAL_KEYS, "proposal")
    if value["kind"] not in ("probe", "patch"):
        raise ValueError("invalid procedure kind")
    _enum_list(value["steps"], PROCEDURE_STEPS, "steps", minimum=1, maximum=6)
    _enum_list(
        value["conditions"],
        PROCEDURE_CONDITIONS,
        "conditions",
        maximum=len(PROCEDURE_CONDITIONS),
    )
    for key in _IDENTITIES:
        _hash(value[key], key)
    evidence = value["evidence_ids"]
    if not isinstance(evidence, list) or not 1 <= len(evidence) <= 64:
        raise ValueError("missing or invalid evidence IDs")
    for item in evidence:
        _hash(item, "evidence ID")
    if len(set(evidence)) != len(evidence):
        raise ValueError("duplicate evidence IDs")
    if value["parent_id"] != "":
        _hash(value["parent_id"], "parent ID")


def _validation(value: Any, proposal_id: str, proposal: dict[str, Any]) -> None:
    _keys(value, {"schema_version", "proposal_id", *_IDENTITIES, "cases"}, "validation")
    if value["proposal_id"] != proposal_id:
        raise ValueError("validation belongs to another proposal")
    for key in _IDENTITIES:
        if _hash(value[key], key) != proposal[key]:
            raise ValueError(f"validation {key} mismatch")
    cases = value["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 256:
        raise ValueError("invalid validation cases")
    hashes = []
    for case in cases:
        if not isinstance(case, dict) or set(case) != {
            "role",
            "status",
            "first_pass",
            "case_hash",
        }:
            raise ValueError("invalid validation case fields")
        if case["role"] not in ("trigger", "regression", "transfer"):
            raise ValueError("invalid validation role")
        if (
            not isinstance(case["status"], str)
            or case["status"] not in TECHNICAL_STATUSES
            or type(case["first_pass"]) is not bool
        ):
            raise ValueError("invalid validation result")
        hashes.append(_hash(case["case_hash"], "case hash"))
    if len(set(hashes)) != len(hashes):
        raise ValueError("validation cases must be independent")


def _passed(report: dict[str, Any]) -> bool:
    return {item["role"] for item in report["cases"]} == {
        "trigger",
        "regression",
        "transfer",
    } and all(
        item["status"] == "passed" and item["first_pass"] for item in report["cases"]
    )


def _not_symlink(path: Path) -> None:
    for candidate in (path, *path.parents):
        if candidate.is_symlink():
            raise ValueError(f"symlink is outside library trust boundary: {candidate}")


def _controller_validation_receipt(
    proposal_id: str,
    proposal: dict[str, Any],
    replay_results: list[dict[str, Any]],
    *,
    workspace: Path,
) -> ControllerValidationReceipt:
    """Seal actual controller replay outputs, never a submitted validation flag.

    This private entry point is called by the trusted Python evaluator after its
    replay loop. No CLI or model response is deserialized into this capability.
    Only explicit technical artifacts are hashed; source, prompts and secrets
    are neither copied into the library nor scanned recursively.
    """
    _proposal(proposal)
    if _hash(proposal_id, "proposal ID") != content_hash(proposal):
        raise ValueError("receipt proposal content mismatch")
    root = Path(workspace).absolute()
    _not_symlink(root)
    artifacts: list[str] = []

    def artifact(relative: str, *, lines: bool = False):
        path = root / relative
        _not_symlink(path)
        try:
            if not path.is_file():
                raise ValueError("missing replay artifact")
            raw = path.read_bytes()
            if len(raw) > 8_388_608:
                raise ValueError("oversized replay artifact")
            value = (
                [json.loads(line) for line in raw.splitlines() if line.strip()]
                if lines
                else json.loads(raw)
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("missing or corrupt replay artifact") from exc
        artifacts.append(hashlib.sha256(raw).hexdigest())
        return value

    persisted = artifact("replay_results.json")
    if persisted != replay_results or not isinstance(replay_results, list):
        raise ValueError("replay results differ from finalized controller artifact")
    if (root / "declared_cases.json").exists():
        artifact("declared_cases.json")
    report = {
        "schema_version": 1,
        "proposal_id": proposal_id,
        **{key: proposal[key] for key in _IDENTITIES},
        "cases": [],
    }
    for result in replay_results:
        if not isinstance(result, dict):
            raise ValueError("invalid controller replay result")
        case = {
            key: result[key] for key in ("role", "status", "first_pass", "case_hash")
        }
        report["cases"].append(case)
        _hash(case["case_hash"], "case hash")
        if case["status"] == "not_evaluated":
            continue
        events = project_technical_events(
            artifact(f"cases/{case['case_hash']}/technical_events.jsonl", lines=True)
        )
        if not events or any(
            event[key] != proposal[key] for event in events for key in _IDENTITIES
        ):
            raise ValueError("replay technical evidence identity mismatch")
        observations = result.get("observations", [])
        if case["status"] == "passed":
            usages = artifact(
                f"cases/{case['case_hash']}/procedure_usage.jsonl", lines=True
            )
            if not any(
                isinstance(row, dict) and proposal_id in row.get("offered", [])
                for row in usages
            ):
                raise ValueError("replay did not offer the proposed procedure")
            gate = "apply_patch" if proposal["kind"] == "patch" else "probe_preflight"
            gates = [
                event
                for event in events
                if event["action"] == gate and event["origin"] == "controller"
            ]
            if (
                not case["first_pass"]
                or not gates
                or any(
                    event["status"] != "passed" or event["attempt"] != 1
                    for event in gates
                )
                or len(observations) != 3
                or any(
                    not isinstance(item, dict)
                    or item.get("target_reached") is not True
                    or item.get("status") != "ok"
                    or "observation" not in item
                    or item["observation"] != item.get("expected")
                    for item in observations
                )
            ):
                raise ValueError(
                    "passed replay lacks first-pass gates or semantic observations"
                )
        elif case["status"] == "failed":
            semantic_failure = any(
                isinstance(item, dict)
                and (
                    item.get("target_reached") is False
                    or item.get("observation") != item.get("expected")
                )
                for item in observations
            )
            if not semantic_failure and not any(
                event["status"] == "failed" for event in events
            ):
                raise ValueError(
                    "failed replay lacks actual technical failure evidence"
                )
    _validation(report, proposal_id, proposal)
    return ControllerValidationReceipt(
        report,
        {
            "schema_version": 1,
            "replay_hash": artifacts[0],
            "artifact_hashes": sorted(set(artifacts)),
        },
        _token=_CONTROLLER_TOKEN,
    )


class ProcedureLibrary:
    """A single explicitly chosen local library; no adjacent-root fallback."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().absolute()
        _not_symlink(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        with _LOCKS_GUARD:
            self._thread_lock = _LOCKS.setdefault(str(self.root), threading.RLock())
        for bucket in _BUCKETS:
            path = self.root / bucket
            _not_symlink(path)
            path.mkdir(exist_ok=True)
        with self._locked() as root_fd:
            self._validation_key(root_fd, create=True)

    @contextmanager
    def _locked(self):
        with self._thread_lock:
            _not_symlink(self.root)
            root_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            lock_fd = None
            try:
                try:
                    lock_fd = os.open(
                        ".library.lock",
                        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=root_fd,
                    )
                except OSError as exc:
                    raise ValueError("library lock is not a safe regular file") from exc
                if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
                    raise ValueError("library lock is not a regular file")
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                yield root_fd
            finally:
                if lock_fd is not None:
                    os.close(lock_fd)
                os.close(root_fd)

    def _validation_key(self, root_fd: int, *, create: bool = False) -> bytes:
        name = ".validation-key"
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root_fd)
        except FileNotFoundError as exc:
            if not create:
                raise ValueError(
                    "missing controller validation authentication key"
                ) from exc
            with self._bucket(root_fd, "validations") as directory:
                if any(item.endswith(".json") for item in os.listdir(directory)):
                    raise ValueError(
                        "existing validations have no authentication key"
                    ) from exc
            temporary = f".validation-key.{uuid.uuid4().hex}.tmp"
            descriptor = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=root_fd,
            )
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(secrets.token_bytes(32))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(
                    temporary,
                    name,
                    src_dir_fd=root_fd,
                    dst_dir_fd=root_fd,
                    follow_symlinks=False,
                )
                os.fsync(root_fd)
            finally:
                os.unlink(temporary, dir_fd=root_fd)
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root_fd)
        except OSError as exc:
            raise ValueError("unsafe controller validation authentication key") from exc
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            key = handle.read(33)
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or len(key) != 32:
            raise ValueError(
                "invalid or nonprivate controller validation authentication key"
            )
        return key

    @contextmanager
    def _bucket(self, root_fd: int, name: str):
        try:
            fd = os.open(
                name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd
            )
        except OSError as exc:
            raise ValueError(f"unsafe or missing library directory: {name}") from exc
        try:
            yield fd
        finally:
            os.close(fd)

    def _read(self, root_fd: int, bucket: str, object_id: str) -> dict[str, Any]:
        _hash(object_id, "object ID")
        with self._bucket(root_fd, bucket) as directory:
            try:
                fd = os.open(
                    f"{object_id}.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory
                )
            except OSError as exc:
                raise ValueError(
                    f"missing or unsafe {bucket} object: {object_id}"
                ) from exc
            with os.fdopen(fd, "rb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise ValueError("object is not a regular file")
                raw = handle.read(1_048_577)
            try:
                value = json.loads(raw)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"corrupt {bucket} object: {object_id}") from exc
            if (
                not isinstance(value, dict)
                or len(raw) > 1_048_576
                or _canonical(value) != raw
                or content_hash(value) != object_id
            ):
                raise ValueError(
                    f"hash mismatch or noncanonical {bucket} object: {object_id}"
                )
            return value

    def _put(self, root_fd: int, bucket: str, value: dict[str, Any]) -> str:
        raw = _canonical(value)
        object_id = content_hash(value)
        name = f"{object_id}.json"
        temporary = f".{object_id}.{uuid.uuid4().hex}.tmp"
        with self._bucket(root_fd, bucket) as directory:
            fd = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory,
            )
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                try:
                    os.link(
                        temporary,
                        name,
                        src_dir_fd=directory,
                        dst_dir_fd=directory,
                        follow_symlinks=False,
                    )
                except FileExistsError:
                    if _canonical(self._read(root_fd, bucket, object_id)) != raw:
                        raise ValueError(f"content collision: {object_id}")
                os.fsync(directory)
            finally:
                os.unlink(temporary, dir_fd=directory)
        return object_id

    def _all(self, root_fd: int, bucket: str) -> list[tuple[str, dict[str, Any]]]:
        with self._bucket(root_fd, bucket) as directory:
            names = sorted(os.listdir(directory))
        return [
            (name[:-5], self._read(root_fd, bucket, name[:-5]))
            for name in names
            if name.endswith(".json")
        ]

    def put_proposal(self, payload: dict[str, Any]) -> str:
        _proposal(payload)
        # Freeze caller-owned mutable inputs before taking the cross-process lock.
        frozen = json.loads(_canonical(payload))
        with self._locked() as root_fd:
            return self._put(root_fd, "candidates", frozen)

    def get_proposal(self, proposal_id: str) -> dict[str, Any]:
        with self._locked() as root_fd:
            value = self._read(root_fd, "candidates", proposal_id)
            _proposal(value)
            return value

    def record_validation(
        self, proposal_id: str, receipt: ControllerValidationReceipt
    ) -> str:
        if type(
            receipt
        ) is not ControllerValidationReceipt or receipt._seal != content_hash(
            {"report": receipt.report, "proof": receipt.proof}
        ):
            raise ValueError(
                "validation requires an authentic controller replay receipt"
            )
        frozen = json.loads(_canonical(receipt.report))
        proof = json.loads(_canonical(receipt.proof))
        with self._locked() as root_fd:
            proposal = self._read(root_fd, "candidates", proposal_id)
            _proposal(proposal)
            _validation(frozen, proposal_id, proposal)
            self._validation_proof(proof)
            envelope = {"schema_version": 2, "report": frozen, "proof": proof}
            envelope["authentication"] = hmac.new(
                self._validation_key(root_fd), _canonical(envelope), hashlib.sha256
            ).hexdigest()
            return self._put(root_fd, "validations", envelope)

    @staticmethod
    def _validation_proof(proof: dict[str, Any]) -> None:
        _keys(
            proof,
            {"schema_version", "replay_hash", "artifact_hashes"},
            "controller proof",
        )
        _hash(proof["replay_hash"], "replay hash")
        hashes = proof["artifact_hashes"]
        if not isinstance(hashes, list) or not 1 <= len(hashes) <= 1024:
            raise ValueError("missing controller replay artifact hashes")
        for item in hashes:
            _hash(item, "artifact hash")
        if len(hashes) != len(set(hashes)):
            raise ValueError("duplicate controller replay artifact hashes")

    def _authenticated_validation(
        self, root_fd: int, validation_id: str
    ) -> dict[str, Any]:
        envelope = self._read(root_fd, "validations", validation_id)
        if (
            set(envelope) != {"schema_version", "report", "proof", "authentication"}
            or type(envelope["schema_version"]) is not int
            or envelope["schema_version"] != 2
        ):
            raise ValueError("validation has no controller authentication")
        signature = _hash(envelope["authentication"], "validation authentication")
        signed = {
            key: value for key, value in envelope.items() if key != "authentication"
        }
        expected = hmac.new(
            self._validation_key(root_fd), _canonical(signed), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(signature, expected):
            raise ValueError("validation controller authentication mismatch")
        self._validation_proof(envelope["proof"])
        return envelope["report"]

    def get_validation_report(self, validation_id: str) -> dict[str, Any]:
        with self._locked() as root_fd:
            report = self._authenticated_validation(root_fd, validation_id)
            proposal_id = _hash(report.get("proposal_id"), "proposal ID")
            proposal = self._read(root_fd, "candidates", proposal_id)
            _proposal(proposal)
            _validation(report, proposal_id, proposal)
            return report

    def _lifecycle(self, root_fd: int) -> tuple[dict[str, list[str]], set[str]]:
        approvals: dict[str, list[str]] = {}
        revoked: set[str] = set()
        for _, event in self._all(root_fd, "lifecycle"):
            action = event.get("action")
            if action == "approve":
                _keys(
                    event,
                    {"schema_version", "action", "proposal_id", "validation_id"},
                    "approval",
                )
                _hash(event["validation_id"], "validation ID")
                approvals.setdefault(
                    _hash(event["proposal_id"], "proposal ID"), []
                ).append(event["validation_id"])
            elif action == "revoke":
                _keys(
                    event,
                    {
                        "schema_version",
                        "action",
                        "proposal_id",
                        "reason_code",
                        "validation_id",
                    },
                    "revoke",
                )
                if (
                    not isinstance(event["reason_code"], str)
                    or event["reason_code"] not in REVOKE_REASONS
                ):
                    raise ValueError("invalid revoke reason")
                proposal_id = _hash(event["proposal_id"], "proposal ID")
                proposal = self._read(root_fd, "candidates", proposal_id)
                _proposal(proposal)
                self._revoke_proof(
                    root_fd, proposal_id, proposal, event["validation_id"]
                )
                revoked.add(proposal_id)
            else:
                raise ValueError("invalid lifecycle action")
        return approvals, revoked

    def _eligible(
        self,
        root_fd: int,
        proposal_id: str,
        proposal: dict[str, Any],
        approvals: dict[str, list[str]],
        revoked: set[str],
    ) -> bool:
        _proposal(proposal)
        if proposal_id in revoked or proposal_id not in approvals:
            return False
        for validation_id in approvals[proposal_id]:
            report = self._authenticated_validation(root_fd, validation_id)
            _validation(report, proposal_id, proposal)
            if not _passed(report):
                raise ValueError(
                    "approval references incomplete or rejected validation"
                )
        return True

    def approve(self, proposal_id: str, validation_id: str) -> str:
        with self._locked() as root_fd:
            proposal = self._read(root_fd, "candidates", proposal_id)
            _proposal(proposal)
            report = self._authenticated_validation(root_fd, validation_id)
            _validation(report, proposal_id, proposal)
            if not _passed(report):
                raise ValueError(
                    "all trigger, regression and transfer cases must pass first attempt"
                )
            _, revoked = self._lifecycle(root_fd)
            if proposal_id in revoked:
                raise ValueError("revoked proposal requires a newly validated revision")
            return self._put(
                root_fd,
                "lifecycle",
                {
                    "schema_version": 1,
                    "action": "approve",
                    "proposal_id": proposal_id,
                    "validation_id": validation_id,
                },
            )

    def _revoke_proof(
        self,
        root_fd: int,
        proposal_id: str,
        proposal: dict[str, Any],
        validation_id: str,
    ) -> None:
        report = self._authenticated_validation(root_fd, validation_id)
        _validation(report, proposal_id, proposal)
        if not any(case["status"] == "failed" for case in report["cases"]):
            raise ValueError("revoke requires an actual failed technical validation")

    def revoke(self, proposal_id: str, reason_code: str, *, validation_id: str) -> str:
        if not isinstance(reason_code, str) or reason_code not in REVOKE_REASONS:
            raise ValueError("invalid technical revoke reason")
        with self._locked() as root_fd:
            proposal = self._read(root_fd, "candidates", proposal_id)
            _proposal(proposal)
            self._revoke_proof(root_fd, proposal_id, proposal, validation_id)
            approvals, revoked = self._lifecycle(root_fd)
            if proposal_id not in revoked and not self._eligible(
                root_fd, proposal_id, proposal, approvals, revoked
            ):
                raise ValueError("cannot revoke an unapproved proposal")
            return self._put(
                root_fd,
                "lifecycle",
                {
                    "schema_version": 1,
                    "action": "revoke",
                    "proposal_id": proposal_id,
                    "reason_code": reason_code,
                    "validation_id": validation_id,
                },
            )

    def snapshot(
        self,
        *,
        source_hash: str,
        contract_hash: str,
        model_hash: str,
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        identity = {
            "source_hash": source_hash,
            "contract_hash": contract_hash,
            "model_hash": model_hash,
        }
        for key, value in identity.items():
            _hash(value, key)
        with self._locked() as root_fd:
            approvals, revoked = self._lifecycle(root_fd)
            if snapshot_id is not None:
                stored = self._read(root_fd, "snapshots", snapshot_id)
                _keys(
                    stored, {"schema_version", *_IDENTITIES, "proposal_ids"}, "snapshot"
                )
                if any(stored[key] != value for key, value in identity.items()):
                    raise ValueError("snapshot identity mismatch")
                ids = stored["proposal_ids"]
                if not isinstance(ids, list) or len(ids) != len(set(ids)):
                    raise ValueError("invalid snapshot procedure IDs")
                candidates = [
                    (item, self._read(root_fd, "candidates", item)) for item in ids
                ]
                for item, value in candidates:
                    if not self._eligible(root_fd, item, value, approvals, revoked):
                        raise ValueError(
                            "snapshot contains revoked or unapproved procedure"
                        )
                    if any(
                        value[key] != expected for key, expected in identity.items()
                    ):
                        raise ValueError("snapshot procedure identity mismatch")
            else:
                candidates = []
                for item, value in self._all(root_fd, "candidates"):
                    _proposal(value)
                    if all(
                        value[key] == expected for key, expected in identity.items()
                    ) and self._eligible(root_fd, item, value, approvals, revoked):
                        candidates.append((item, value))
                stored = {
                    "schema_version": 1,
                    **identity,
                    "proposal_ids": [item for item, _ in candidates],
                }
                snapshot_id = self._put(root_fd, "snapshots", stored)
            return ProcedureSnapshot(
                {
                    "id": snapshot_id,
                    "proposals": [{"id": item, **value} for item, value in candidates],
                },
                _token=_ADMISSION_TOKEN,
            )


def _checked_context(context: dict[str, Any], expected_type: type) -> None:
    if type(context) is not expected_type or context._seal != content_hash(context):
        raise ValueError(
            "procedure context is unadmitted or was modified after admission"
        )


def validation_snapshot(
    proposal_id: str, payload: dict[str, Any]
) -> ValidationSnapshot:
    """Create proposed context for validation; this grants no runtime approval."""
    frozen = json.loads(_canonical(payload))
    _proposal(frozen)
    if _hash(proposal_id, "proposal ID") != content_hash(frozen):
        raise ValueError("validation procedure content hash mismatch")
    return ValidationSnapshot(
        {
            "id": content_hash({"validation": proposal_id}),
            "proposals": [{"id": proposal_id, **frozen}],
        },
        _token=_ADMISSION_TOKEN,
    )


def render_procedures(
    snapshot: ProcedureSnapshot, kind: str, signals: Iterable[str] = ()
) -> tuple[str, tuple[str, ...]]:
    """Render one kind from an admitted frozen runtime context."""
    _checked_context(snapshot, ProcedureSnapshot)
    if kind not in ("probe", "patch"):
        raise ValueError("invalid procedure kind")
    return _render(snapshot, {kind}, signals)


def render_fixer_procedures(
    snapshot: ProcedureSnapshot,
    include_probe: bool = False,
    signals: Iterable[str] = (),
) -> tuple[str, tuple[str, ...]]:
    """One combined two-procedure/4096-byte allowance for a normal Fixer call."""
    _checked_context(snapshot, ProcedureSnapshot)
    return _render(
        snapshot, {"patch", "probe"} if include_probe else {"patch"}, signals
    )


def render_validation_procedures(
    snapshot: ValidationSnapshot,
    include_probe: bool = False,
    signals: Iterable[str] = (),
) -> tuple[str, tuple[str, ...]]:
    """Explicitly proposed instructions; unavailable through runtime admission."""
    _checked_context(snapshot, ValidationSnapshot)
    return _render(
        snapshot, {"patch", "probe"} if include_probe else {"patch"}, signals
    )


def render_validation_procedure(
    proposal_id: str, payload: dict[str, Any], kind: str, signals: Iterable[str] = ()
) -> tuple[str, tuple[str, ...]]:
    """Render a single proposed procedure in the explicit checking harness."""
    if kind not in ("probe", "patch"):
        raise ValueError("invalid procedure kind")
    return _render(validation_snapshot(proposal_id, payload), {kind}, signals)


def _render(
    snapshot: dict[str, Any], kinds: set[str], signals: Iterable[str]
) -> tuple[str, tuple[str, ...]]:
    if not isinstance(snapshot, dict) or set(snapshot) != {"id", "proposals"}:
        raise ValueError("invalid runtime snapshot")
    _hash(snapshot["id"], "snapshot ID")
    if not isinstance(snapshot["proposals"], list):
        raise ValueError("invalid runtime procedures")
    available = set(signals)
    if not available <= PROCEDURE_CONDITIONS:
        raise ValueError("invalid technical signals")
    matching = []
    seen = set()
    for entry in snapshot["proposals"]:
        if not isinstance(entry, dict) or set(entry) != _PROPOSAL_KEYS | {"id"}:
            raise ValueError("invalid runtime procedure")
        payload = {key: value for key, value in entry.items() if key != "id"}
        _proposal(payload)
        object_id = _hash(entry["id"], "procedure ID")
        if content_hash(payload) != object_id or object_id in seen:
            raise ValueError("runtime procedure identity mismatch")
        seen.add(object_id)
        conditions = set(payload["conditions"]) - {"always"}
        if payload["kind"] in kinds and conditions <= available:
            matching.append((-len(conditions), object_id, payload))
    parts: list[str] = []
    selected: list[str] = []
    for _, object_id, payload in sorted(matching):
        conditions = ", ".join(payload["conditions"]) or "always"
        part = (
            f"Procedure {object_id} ({payload['kind']}; conditions: {conditions}):\n"
            + "\n".join(
                f"{index}. {STEP_TEXT[step]}"
                for index, step in enumerate(payload["steps"], 1)
            )
        )
        candidate = "\n\n".join([*parts, part])
        if len(candidate.encode("utf-8")) > 4096:
            continue
        parts.append(part)
        selected.append(object_id)
        if len(selected) == 2:
            break
    return "\n\n".join(parts), tuple(selected)


def project_technical_events(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Explicit allowlist: neither FINAL nor arbitrary model text is projected."""
    projected = []
    keys = {
        "event",
        "run_id",
        "revision",
        "fixer_call_id",
        "hypothesis_id",
        "proposal_id",
        "attempt",
        "stage",
        "action",
        "origin",
        "category",
        "status",
        "reason_code",
        *_IDENTITIES,
    }
    for row in rows:
        if not isinstance(row, dict) or row.get("event") != "technical_attempt":
            continue
        event = {key: row[key] for key in keys if key in row}
        if set(event) != keys:
            continue
        if (
            not isinstance(event["fixer_call_id"], str)
            or not re.fullmatch(r"[0-9a-f]{32}", event["fixer_call_id"])
            or any(
                not isinstance(event[key], str) or not _TOKEN.fullmatch(event[key])
                for key in ("run_id", "hypothesis_id", "proposal_id")
            )
            or type(event["revision"]) is not int
            or event["revision"] < 1
            or type(event["attempt"]) is not int
            or not 1 <= event["attempt"] <= 1000
            or any(
                not isinstance(event[key], str)
                for key in (
                    "stage",
                    "action",
                    "origin",
                    "category",
                    "status",
                    "reason_code",
                )
            )
            or event["origin"] not in ("model", "controller")
            or event["stage"] not in ("probe", "patch")
            or event["action"] not in TECHNICAL_ACTIONS
            or event["category"] not in ("structural", "execution", "semantic")
            or event["status"] not in TECHNICAL_STATUSES
            or event["reason_code"] not in TECHNICAL_REASONS
        ):
            continue
        try:
            for key in _IDENTITIES:
                _hash(event[key], key)
        except ValueError:
            continue
        projected.append(event)
    return projected
