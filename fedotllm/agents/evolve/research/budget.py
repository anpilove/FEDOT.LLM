"""Fail-closed, process-safe accounting for one frozen research protocol.

The ledger trusts completed accounting and authenticated receipts supplied by its
controller. It never authenticates worker output itself. A reserved ticket is not
permission to launch: only a successful ``start`` call grants that permission.
"""

from contextlib import contextmanager
import contextvars
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from numbers import Real
import fcntl
import json
import os
from pathlib import Path
import stat
import tempfile
import threading

from ..storage.llm_audit import current_query_context, redact_llm_value
from .protocol import (
    MODEL,
    BudgetAmount,
    ProviderAttemptLimits,
    ExperimentIdentity,
    Receipt,
    StudyProtocol,
    DiscoveryProtocol,
    Ticket,
    _digest,
    canonical_digest,
)

_DIMENSIONS = ("requests", "sides", "usd_micros", "worker_seconds")
_STATES = {"reserved", "started", "unknown", "complete"}


class LedgerError(ValueError):
    """Unsafe path, invalid state, or conflicting accounting evidence."""


class BudgetExceeded(LedgerError):
    """The reservation cannot be funded without using protected budget."""


class ProviderBudgetExceeded(BudgetExceeded):
    """A model request cannot fit under the approved provider allocation."""


class TicketStateError(LedgerError):
    """A ticket cannot grant the requested state transition."""


class ControllerBusy(LedgerError):
    """Another controller already owns this control root."""


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _directory(path):
    path = Path(os.path.abspath(path))
    for part in reversed((path, *path.parents)):
        created = False
        try:
            part.mkdir()
            created = True
        except FileExistsError:
            pass
        if not stat.S_ISDIR(part.lstat().st_mode):
            raise LedgerError(f"not a regular directory: {part}")
        if part != part.parent and (created or os.access(part.parent, os.W_OK)):
            # Reconfirm entries in writable parents, including mkdir left by a
            # failed initialization. Non-writable pre-provisioned ancestry is
            # the durable boundary: traversing it needs no read permission.
            # A directory created here always requires a successful parent sync.
            _sync_directory(part.parent)
    return path


def _regular(path, *, missing=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing:
            return None
        raise LedgerError(f"missing accounting file: {path}") from None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise LedgerError(f"not an independent regular file: {path}")
    return info


@contextmanager
def _locked_file(path, *, nonblocking=False):
    _regular(path, missing=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise LedgerError(f"invalid lock file: {path}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        except BlockingIOError:
            raise ControllerBusy(f"controller already owns {path.parent}") from None
        current = _regular(path)
        if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
            raise LedgerError(f"lock file replaced: {path}")
        yield fd
    finally:
        # Closing the descriptor also releases a successfully acquired flock.
        os.close(fd)


@contextmanager
def controller_lock(control_root):
    """Own the explicit control root, independent of cwd/workspace, or refuse.

    The stable lock file is never unlinked; process death releases its OS lock.
    """
    root = _directory(control_root)
    with _locked_file(root / "controller.lock", nonblocking=True):
        yield root


def _amount(value):
    if not isinstance(value, dict) or set(value) != set(_DIMENSIONS):
        raise LedgerError("invalid budget amount schema")
    try:
        return BudgetAmount(**value)
    except (TypeError, ValueError) as error:
        raise LedgerError("invalid budget amount") from error


def _zero():
    return dict.fromkeys(_DIMENSIONS, 0)


def _add(target, amount):
    for name in _DIMENSIONS:
        target[name] += amount[name]


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise LedgerError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def write_json_atomic(path, state):
    """Publish within the checked directory, fsync file and parent directory."""
    _regular(path, missing=True)
    encoded = json.dumps(
        state, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    fd, temporary = tempfile.mkstemp(prefix=".state-", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        _regular(path, missing=True)
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


class BudgetLedger:
    """Durable upper-bound reservations, in integer micro-USD/worker seconds."""

    def __init__(self, root: Path, protocol: StudyProtocol | DiscoveryProtocol):
        if not isinstance(protocol, (StudyProtocol, DiscoveryProtocol)):
            raise LedgerError("ledger requires StudyProtocol or DiscoveryProtocol")
        self.root = _directory(root)
        self.protocol = protocol
        self._lock_path = self.root / "ledger.lock"
        self._state_path = self.root / "state.json"
        self._thread_lock = threading.RLock()
        with self._thread_lock, _locked_file(self._lock_path) as fd:
            marker = os.read(fd, 4096)
            if marker and marker != protocol.hash.encode():
                raise LedgerError("lock protocol conflict")
            if _regular(self._state_path, missing=True) is None:
                if marker:
                    raise LedgerError("existing ledger lost its state")
                state = {
                    "schema_version": 1,
                    "protocol_hash": protocol.hash,
                    "study_id": protocol.study_id,
                    "limits": protocol.limits.to_dict(),
                    "next_generation": 1,
                    "physical_starts": 0,
                    "closed": False,
                    "spent": _zero(),
                    "reserved": _zero(),
                    "tickets": {},
                }
                write_json_atomic(self._state_path, state)
            self._read_checked_state()
            if not marker:
                os.write(fd, protocol.hash.encode())
                os.fsync(fd)
            self._lock_inode = (
                _regular(self._lock_path).st_dev,
                _regular(self._lock_path).st_ino,
            )

    @contextmanager
    def _transaction(self):
        _directory(self.root)
        with self._thread_lock, _locked_file(self._lock_path):
            info = _regular(self._lock_path)
            if (info.st_dev, info.st_ino) != self._lock_inode:
                raise LedgerError("stable ledger lock inode changed")
            _directory(self.root)
            state = self._read_checked_state()
            yield state

    def _check_identity(self, identity):
        if not isinstance(identity, ExperimentIdentity):
            raise LedgerError("full ExperimentIdentity required")
        protocol = self.protocol
        discovery = isinstance(protocol, DiscoveryProtocol)
        if discovery and (
            identity.kind != "llm"
            or any(
                getattr(identity, name) is not None
                for name in (
                    "role",
                    "dataset_id",
                    "group_id",
                    "split_digest",
                    "seed",
                    "side",
                )
            )
        ):
            raise LedgerError("discovery permits only dataset-free LLM identities")
        for name, expected in (
            ("protocol_hash", protocol.hash),
            ("study_id", protocol.study_id),
            ("source_hash", protocol.source_hash),
            ("environment_hash", protocol.environment_hash),
            (
                "profile_hash",
                protocol.model_config_hash if discovery else protocol.profile.hash,
            ),
            (
                "fidelity",
                "discovery"
                if discovery
                else ("smoke" if protocol.profile.is_smoke else "full"),
            ),
        ):
            if getattr(identity, name) != expected:
                raise LedgerError(f"identity {name} conflicts with protocol")
        if identity.kind == "fedot":
            binding = next(
                (
                    item
                    for item in protocol.datasets
                    if item.dataset_id == identity.dataset_id
                ),
                None,
            )
            if binding is None or any(
                getattr(binding, name) != getattr(identity, name)
                for name in ("role", "group_id", "split_digest")
            ):
                raise LedgerError("identity dataset binding conflicts with protocol")
            if identity.seed not in protocol.seeds:
                raise LedgerError("identity seed conflicts with protocol")

    @staticmethod
    def _is_final(identity):
        return identity["kind"] == "fedot" and identity["role"] == "final"

    @staticmethod
    def _check_units(identity, amount, *, upper):
        if identity.kind == "fedot":
            valid = (
                amount.sides == 1 and amount.requests == 0 and amount.usd_micros == 0
            )
        elif identity.kind == "llm":
            valid = (
                amount.requests == 1
                and amount.sides == 0
                and amount.worker_seconds == 0
            )
            if upper:
                valid = valid and amount.usd_micros > 0
        else:
            valid = amount.requests == amount.sides == amount.usd_micros == 0
        if not valid:
            raise LedgerError("budget units conflict with physical attempt kind")

    def _totals(self, tickets):
        spent, reserved, nonfinal = _zero(), _zero(), _zero()
        starts, overrun = 0, False
        for record in tickets.values():
            amount = (
                record["actual"] if record["state"] == "complete" else record["upper"]
            )
            _add(spent if record["state"] == "complete" else reserved, amount)
            if not self._is_final(record["identity"]):
                _add(nonfinal, amount)
            starts += record["starts"]
            if record["actual"] is not None:
                overrun |= any(
                    record["actual"][name] > record["upper"][name]
                    for name in _DIMENSIONS
                )
        return spent, reserved, nonfinal, starts, overrun

    def _read_checked_state(self):
        _regular(self._state_path)
        try:
            fd = os.open(self._state_path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd) as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise LedgerError("invalid state file descriptor")
                state = json.load(handle, object_pairs_hook=_pairs)
            fields = {
                "schema_version",
                "protocol_hash",
                "study_id",
                "limits",
                "next_generation",
                "physical_starts",
                "closed",
                "spent",
                "reserved",
                "tickets",
            }
            if (
                not isinstance(state, dict)
                or set(state) - {"study_binding", "provider_sealed"} != fields
            ):
                raise LedgerError("invalid ledger schema")
            if type(state["schema_version"]) is not int or state["schema_version"] != 1:
                raise LedgerError("unsupported ledger schema")
            if (
                state["protocol_hash"] != self.protocol.hash
                or state["study_id"] != self.protocol.study_id
                or state["limits"] != self.protocol.limits.to_dict()
            ):
                raise LedgerError("ledger protocol conflict")
            if "study_binding" in state and not isinstance(
                state["study_binding"], dict
            ):
                raise LedgerError("invalid study binding")
            if "provider_sealed" in state and state["provider_sealed"] is not True:
                raise LedgerError("invalid provider seal")
            if not isinstance(state["tickets"], dict):
                raise LedgerError("invalid tickets schema")
            if not isinstance(state["limits"], dict) or set(state["limits"]) != {
                "total",
                "reserved_final",
                "provider_attempt",
            }:
                raise LedgerError("invalid limits schema")
            provider_attempt = state["limits"]["provider_attempt"]
            if provider_attempt is not None:
                if type(provider_attempt) is not dict:
                    raise LedgerError("invalid provider attempt limits")
                try:
                    ProviderAttemptLimits(**provider_attempt)
                except (TypeError, ValueError) as exc:
                    raise LedgerError("invalid provider attempt limits") from exc
            _amount(state["limits"]["total"])
            _amount(state["limits"]["reserved_final"])
            generations = []
            for key, record in state["tickets"].items():
                self._check_record(key, record)
                generations.append(record["generation"])
            if sorted(generations) != list(range(1, len(generations) + 1)):
                raise LedgerError("ticket generation conflict")
            if (
                type(state["next_generation"]) is not int
                or state["next_generation"] != len(generations) + 1
            ):
                raise LedgerError("invalid next generation")
            spent, reserved, nonfinal, starts, overrun = self._totals(state["tickets"])
            for name, expected in (("spent", spent), ("reserved", reserved)):
                _amount(state[name])
                if state[name] != expected:
                    raise LedgerError(f"{name} totals conflict with tickets")
            if (
                type(state["physical_starts"]) is not int
                or state["physical_starts"] != starts
            ):
                raise LedgerError("physical starts conflict with tickets")
            if type(state["closed"]) is not bool or state["closed"] != overrun:
                raise LedgerError("closed state conflicts with accounting")
            if not overrun and any(
                spent[name] + reserved[name] > getattr(self.protocol.limits.total, name)
                or nonfinal[name]
                > getattr(self.protocol.limits.total, name)
                - getattr(self.protocol.limits.reserved_final, name)
                for name in _DIMENSIONS
            ):
                raise LedgerError("unfunded reservations without completed overrun")
            return state
        except LedgerError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise LedgerError(f"invalid ledger state: {self._state_path}") from error

    def _check_record(self, key, record):
        fields = {
            "ticket_id",
            "identity",
            "upper",
            "generation",
            "state",
            "actual",
            "starts",
            "receipt_hash",
        }
        if (
            not isinstance(record, dict)
            or set(record) - {"request_digest", "response_digest", "provider_bill"}
            != fields
        ):
            raise LedgerError("invalid ticket schema")
        identity = ExperimentIdentity(**record["identity"])
        self._check_identity(identity)
        if identity.hash != key or record["ticket_id"] != key:
            raise LedgerError("ticket identity hash conflict")
        self._check_units(identity, _amount(record["upper"]), upper=True)
        if type(record["generation"]) is not int or record["generation"] < 1:
            raise LedgerError("invalid ticket generation")
        if record["state"] not in _STATES:
            raise LedgerError("invalid ticket state")
        if type(record["starts"]) is not int or record["starts"] not in (0, 1):
            raise LedgerError("invalid ticket starts")
        if (
            record["state"] == "reserved"
            and record["starts"] != 0
            or record["state"] == "started"
            and record["starts"] != 1
        ):
            raise LedgerError("ticket state/start conflict")
        if record["state"] == "complete":
            self._check_units(identity, _amount(record["actual"]), upper=False)
        elif record["actual"] is not None:
            raise LedgerError("unfinished ticket has actual cost")
        if "request_digest" in record:
            if identity.kind != "llm":
                raise LedgerError("provider request on non-provider ticket")
            _digest(record["request_digest"], "request digest")
        if "response_digest" in record:
            if "request_digest" not in record or record["starts"] != 1:
                raise LedgerError("provider response has no physical start")
            _digest(record["response_digest"], "response digest")
        if "provider_bill" in record:
            bill = record["provider_bill"]
            if (
                not isinstance(bill, dict)
                or set(bill)
                != {"request_digest", "response_digest", "provider_id", "usd_micros"}
                or "response_digest" not in record
                or bill["request_digest"] != record["request_digest"]
                or bill["response_digest"] != record["response_digest"]
                or not isinstance(bill["provider_id"], str)
                or not bill["provider_id"].strip()
                or record["state"] != "complete"
                or record["actual"]
                != BudgetAmount(requests=1, usd_micros=bill["usd_micros"]).to_dict()
            ):
                raise LedgerError(
                    "late provider bill does not match settled accounting"
                )
        receipt_hash = record["receipt_hash"]
        if receipt_hash is not None and (
            record["state"] != "complete"
            or identity.kind != "fedot"
            or record["starts"] != 1
            or not isinstance(receipt_hash, str)
            or len(receipt_hash) != 64
            or any(c not in "0123456789abcdef" for c in receipt_hash)
        ):
            raise LedgerError("invalid receipt hash")

    def _ticket(self, record):
        return Ticket(
            record["ticket_id"],
            ExperimentIdentity(**record["identity"]),
            _amount(record["upper"]),
            generation=record["generation"],
            state=record["state"],
        )

    def _record_for(self, state, ticket):
        if not isinstance(ticket, Ticket):
            raise LedgerError("Ticket required")
        record = state["tickets"].get(ticket.identity.hash)
        if (
            record is None
            or ticket.ticket_id != record["ticket_id"]
            or ticket.identity.to_dict() != record["identity"]
            or ticket.upper.to_dict() != record["upper"]
            or ticket.generation != record["generation"]
        ):
            raise LedgerError("ticket does not belong to ledger")
        return record

    def _publish(self, state):
        spent, reserved, _, starts, overrun = self._totals(state["tickets"])
        state.update(
            spent=spent, reserved=reserved, physical_starts=starts, closed=overrun
        )
        write_json_atomic(self._state_path, state)

    def reserve(
        self, identity: ExperimentIdentity, upper: BudgetAmount, *, request_digest=None
    ) -> Ticket:
        """Idempotently reserve identity; a duplicate is never a new launch grant."""
        self._check_identity(identity)
        if not isinstance(upper, BudgetAmount):
            raise LedgerError("upper must be BudgetAmount")
        self._check_units(identity, upper, upper=True)
        if request_digest is not None:
            _digest(request_digest, "request digest")
            if identity.kind != "llm":
                raise LedgerError("only LLM tickets bind provider requests")
        with self._transaction() as state:
            record = state["tickets"].get(identity.hash)
            if record is not None:
                if record["upper"] != upper.to_dict():
                    raise LedgerError("identity already reserved with different upper")
                if record.get("request_digest") != request_digest:
                    raise LedgerError(
                        "provider request or model configuration differs from reserved step"
                    )
                return self._ticket(record)
            if identity.kind == "llm" and state.get("provider_sealed"):
                raise TicketStateError("DEV provider is sealed")
            self._reserve_checked(state, identity, upper)
            record = state["tickets"][identity.hash]
            if request_digest is not None:
                record["request_digest"] = request_digest
            self._publish(state)
            return self._ticket(record)

    def _reserve_checked(self, state, identity, upper):
        if state["closed"]:
            raise BudgetExceeded("budget closed after overrun")
        _, _, nonfinal, _, _ = self._totals(state["tickets"])
        for name in _DIMENSIONS:
            total = getattr(self.protocol.limits.total, name)
            if (
                state["spent"][name] + state["reserved"][name] + getattr(upper, name)
                > total
            ):
                raise BudgetExceeded(f"insufficient total {name}")
            if not self._is_final(identity.to_dict()) and nonfinal[name] + getattr(
                upper, name
            ) > total - getattr(self.protocol.limits.reserved_final, name):
                raise BudgetExceeded(f"protected final reserve: {name}")
        state["tickets"][identity.hash] = {
            "ticket_id": identity.hash,
            "identity": identity.to_dict(),
            "upper": upper.to_dict(),
            "generation": state["next_generation"],
            "state": "reserved",
            "actual": None,
            "starts": 0,
            "receipt_hash": None,
        }
        state["next_generation"] += 1

    def start(self, ticket: Ticket) -> Ticket:
        """Atomically grant exactly one physical attempt. Never automatically retry."""
        with self._transaction() as state:
            record = self._record_for(state, ticket)
            if record["state"] != "reserved":
                raise TicketStateError("ticket has already started or completed")
            if ticket.identity.kind == "llm" and state.get("provider_sealed"):
                raise TicketStateError("DEV provider is sealed")
            if state["closed"]:
                raise BudgetExceeded("budget closed after overrun")
            record.update(state="started", starts=1)
            self._publish(state)
            return self._ticket(record)

    def complete(self, ticket: Ticket, actual: BudgetAmount | None) -> None:
        """Trusted accounting; None explicitly preserves unresolved upper bound."""
        if actual is not None and not isinstance(actual, BudgetAmount):
            raise LedgerError("actual must be BudgetAmount or unknown None")
        with self._transaction() as state:
            record = self._record_for(state, ticket)
            if "request_digest" in record and actual is not None:
                raise LedgerError(
                    "provider cost requires its durable response or matched bill"
                )
            self._complete_checked(record, actual)
            self._publish(state)

    def _complete_checked(self, record, actual):
        if actual is not None:
            self._check_units(
                ExperimentIdentity(**record["identity"]), actual, upper=False
            )
        if record["state"] == "complete":
            if actual is None or record["actual"] != actual.to_dict():
                raise TicketStateError("completion conflicts with recorded actual")
            return
        record.update(
            state="unknown" if actual is None else "complete",
            actual=None if actual is None else actual.to_dict(),
        )

    def reconcile(self, ticket: Ticket, receipt: Receipt) -> None:
        """Account an externally authenticated FEDOT receipt with exact identity."""
        if not isinstance(receipt, Receipt) or receipt.identity != ticket.identity:
            raise LedgerError("receipt identity conflicts with ticket")
        actual = BudgetAmount(sides=1, worker_seconds=receipt.worker_seconds)
        with self._transaction() as state:
            record = self._record_for(state, ticket)
            if record["starts"] != 1:
                raise TicketStateError(
                    "worker receipt requires recorded physical start"
                )
            if record["receipt_hash"] not in (None, receipt.hash):
                raise LedgerError("receipt conflicts with prior reconciliation")
            self._complete_checked(record, actual)
            record["receipt_hash"] = receipt.hash
            self._publish(state)

    def bind_study(self, binding) -> None:
        """Bind a new ledger to one controller invocation before spending."""
        with self._transaction() as state:
            existing = state.get("study_binding")
            if existing != binding:
                if existing is not None or state["tickets"]:
                    raise LedgerError("ledger workspace or study input binding differs")
                state["study_binding"] = binding
                self._publish(state)

    def seal_provider(self) -> None:
        with self._transaction() as state:
            if not state.get("provider_sealed"):
                state["provider_sealed"] = True
                self._publish(state)

    def _provider_path(self, ticket_id):
        return self.root / "provider" / f"{ticket_id}.json"

    @staticmethod
    def _response_usage(response):
        names = {"usd_micros", "prompt_tokens", "completion_tokens", "cached_tokens"}
        if (
            not isinstance(response, dict)
            or set(response) != {"text", "provider_id", "usage"}
            or not isinstance(response["text"], str)
            or response["provider_id"] is not None
            and not isinstance(response["provider_id"], str)
        ):
            raise LedgerError("invalid provider response schema")
        usage = response["usage"]
        if (
            not isinstance(usage, dict)
            or set(usage) != names | {"cost_present", "cost_source"}
            or type(usage["cost_present"]) is not bool
            or usage["cost_source"]
            not in (None, "usage.cost", "_hidden_params.response_cost")
            or usage["cost_present"] != (usage["cost_source"] is not None)
            or not usage["cost_present"]
            and usage["usd_micros"] is not None
            or any(
                usage[k] is not None and (type(usage[k]) is not int or usage[k] < 0)
                for k in names
            )
        ):
            raise LedgerError("invalid provider usage evidence")
        return usage

    def _read_response(self, record):
        path = self._provider_path(record["ticket_id"])
        if path.parent.is_symlink():
            raise LedgerError("provider response directory must not be a symlink")
        if _regular(path, missing=True) is None:
            if "response_digest" in record:
                raise LedgerError("settled provider ticket lost its response")
            return None
        _directory(path.parent)
        with path.open(encoding="utf-8") as handle:
            envelope = json.load(handle, object_pairs_hook=_pairs)
        response = envelope["response"]
        usage = self._response_usage(response)
        evidence = {
            "ticket": record["ticket_id"],
            "generation": record["generation"],
            "request": record["request_digest"],
            "response": response,
        }
        digest = canonical_digest(evidence)
        if (
            envelope != evidence | {"digest": digest}
            or record.get("response_digest", digest) != digest
        ):
            raise LedgerError("provider response evidence conflicts with ticket")
        if record["starts"] != 1:
            raise LedgerError("provider response lacks a matching physical start")
        if "response_digest" in record:
            cost = usage["usd_micros"]
            bill = record.get("provider_bill")
            if bill is not None:
                if cost is not None or response["provider_id"] != bill["provider_id"]:
                    raise LedgerError(
                        "late provider bill conflicts with the original response"
                    )
                cost = bill["usd_micros"]
            actual = (
                None
                if cost is None
                else BudgetAmount(requests=1, usd_micros=cost).to_dict()
            )
            if record["actual"] != actual or record["state"] != (
                "unknown" if actual is None else "complete"
            ):
                raise LedgerError("provider response does not match settled accounting")
        return envelope

    def publish_provider_response(self, ticket, *, request_digest, response):
        """Accept trusted completion evidence for this exact started request.

        External reconciliation must authenticate the response with the provider
        before using this entry point. The controller never guesses missing text
        or cost, and cannot grant another physical start for the same ticket.
        """
        self._response_usage(response)
        with self._transaction() as state:
            record = self._record_for(state, ticket)
            if (
                ticket.identity.kind != "llm"
                or record["starts"] != 1
                or record.get("request_digest") != request_digest
            ):
                raise LedgerError("response does not match a started provider request")
            envelope = {
                "ticket": ticket.ticket_id,
                "generation": ticket.generation,
                "request": request_digest,
                "response": response,
            }
            wanted = envelope | {"digest": canonical_digest(envelope)}
            saved = self._read_response(record)
            if saved is not None:
                if saved != wanted:
                    raise LedgerError("provider response differs from durable evidence")
                return
            path = self._provider_path(ticket.ticket_id)
            _directory(path.parent)
            write_json_atomic(path, wanted)

    def reconcile_provider_cost(
        self, ticket, *, request_digest, response_digest, provider_id, usd_micros
    ):
        """Settle an externally authenticated bill for an existing unknown-cost response.

        The caller authenticates the bill with the provider. This transition
        checks the exact request, response and provider ID, then updates the
        accounting and its bill binding in one atomic ledger publication.
        """
        _digest(request_digest, "request digest")
        _digest(response_digest, "response digest")
        if not isinstance(provider_id, str) or not provider_id.strip():
            raise LedgerError("late provider bill requires a provider ID")
        actual = BudgetAmount(requests=1, usd_micros=usd_micros)
        bill = {
            "request_digest": request_digest,
            "response_digest": response_digest,
            "provider_id": provider_id,
            "usd_micros": usd_micros,
        }
        with self._transaction() as state:
            record = self._record_for(state, ticket)
            if (
                ticket.identity.kind != "llm"
                or record.get("request_digest") != request_digest
            ):
                raise LedgerError("late provider bill does not match the request")
            envelope = self._read_response(record)
            if (
                envelope is None
                or envelope["digest"] != response_digest
                or envelope["response"]["provider_id"] != provider_id
                or envelope["response"]["usage"]["usd_micros"] is not None
            ):
                raise LedgerError(
                    "late provider bill does not match an unknown-cost response"
                )
            saved = record.get("provider_bill")
            if saved is not None:
                if saved != bill:
                    raise LedgerError("late provider bill differs from settled cost")
                return
            self._complete_checked(record, actual)
            record.update(response_digest=response_digest, provider_bill=bill)
            self._publish(state)

    def _reconcile_response(self, record, envelope):
        response = envelope["response"]
        cost = response["usage"]["usd_micros"]
        actual = None if cost is None else BudgetAmount(requests=1, usd_micros=cost)
        self._complete_checked(record, actual)
        record["response_digest"] = envelope["digest"]

    def recover_provider(self, ticket):
        """Reconcile a durable response before replay; distinguish unfinished starts."""
        with self._transaction() as state:
            record = self._record_for(state, ticket)
            envelope = self._read_response(record)
            if envelope is None:
                if record["state"] != "reserved":
                    raise ProviderAttemptUnknown(
                        "provider started without a trusted response"
                    )
                return None
            if "response_digest" not in record:
                self._reconcile_response(record, envelope)
                self._publish(state)
            return envelope["response"]

    def check_provider_recovery(self):
        """Block new work when any already started provider step is ambiguous."""
        with self._transaction() as state:
            changed = False
            for record in state["tickets"].values():
                if record["identity"]["kind"] != "llm":
                    continue
                response = self._read_response(record)
                if response is None and record["state"] != "reserved":
                    raise ProviderAttemptUnknown(
                        f"provider attempt {record['ticket_id']} lacks a trusted response"
                    )
                if response is not None and "response_digest" not in record:
                    self._reconcile_response(record, response)
                    changed = True
            if changed:
                self._publish(state)

    def snapshot(self) -> dict:
        """Fresh checked state plus remaining totals and unresolved identity hashes."""
        with self._transaction() as state:
            return self._summarize(state)

    @classmethod
    def read_snapshot(cls, root, protocol):
        """Read the atomically published ledger without creating a file or taking a write lock."""
        root = Path(os.path.abspath(root))
        ledger = cls.__new__(cls)
        ledger.protocol = protocol
        ledger._state_path = root / "state.json"
        if any(
            not stat.S_ISDIR(part.lstat().st_mode) for part in (root, *root.parents)
        ):
            raise LedgerError("ledger path must be a nonredirected directory")
        lock = root / "ledger.lock"
        _regular(lock)
        fd = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as handle:
            if handle.read(4096) != protocol.hash.encode():
                raise LedgerError("lock protocol conflict")
        return ledger._summarize(ledger._read_checked_state())

    def _summarize(self, state):
        state["remaining"] = {
            name: max(
                0,
                getattr(self.protocol.limits.total, name)
                - state["spent"][name]
                - state["reserved"][name],
            )
            for name in _DIMENSIONS
        }
        state["unknown"] = sorted(
            key
            for key, record in state["tickets"].items()
            if record["state"] == "unknown"
        )
        return state


# The transport shim is installed only for active bridges. Context-local capture
# makes unrelated calls pass through and isolates simultaneously active calls.
_provider_capture = contextvars.ContextVar("research_provider_capture", default=None)
_provider_proxy_lock = threading.RLock()
_provider_proxy_users = 0
_provider_original_transport = None
_provider_active_proxy = None


class ProviderAttemptUnknown(RuntimeError):
    """A started provider attempt failed; its charge and completion are unknown."""


class ProviderBridgeError(ValueError):
    """The provider configuration or bridge ownership is unsafe."""


def _make_provider_transport_proxy(original):
    def proxy(messages, params):
        capture = _provider_capture.get()
        if capture is None:
            return original(messages, params)
        # LiteLLM's process-global cache is useful for ordinary queries, but
        # its cache entries cannot identify a physical research invocation.
        response = original(messages, {**params, "caching": False})
        capture(response)
        return response

    return proxy


def _field(obj, name):
    if isinstance(obj, dict):
        return (name in obj, obj.get(name))
    return (
        (hasattr(obj, name), getattr(obj, name, None))
        if obj is not None
        else (False, None)
    )


def _raw_observation(response):
    usage = getattr(response, "usage", None)
    hidden = getattr(response, "_hidden_params", None)
    present, cost = _field(usage, "cost")
    source = "usage.cost" if present else None
    if not present:
        present, cost = _field(hidden, "response_cost")
        source = "_hidden_params.response_cost" if present else None
    micros = None
    if present and isinstance(cost, Real) and not isinstance(cost, bool):
        try:
            value = Decimal(str(cost))
            if value.is_finite() and value >= 0:
                micros = int(
                    (value * 1000000).to_integral_value(rounding=ROUND_CEILING)
                )
        except (InvalidOperation, ValueError, OverflowError):
            pass
    _, details = _field(usage, "prompt_tokens_details")

    def token(obj, name):
        found, value = _field(obj, name)
        return value if found and type(value) is int and value >= 0 else None

    return {
        "cost_present": present,
        "cost_source": source,
        "usd_micros": micros,
        "prompt_tokens": token(usage, "prompt_tokens"),
        "completion_tokens": token(usage, "completion_tokens"),
        "cached_tokens": token(details, "cached_tokens"),
    }


class ProviderBudgetBridge:
    """Account each actual AIInference._complete call.

    identity_factory(client) returns a fresh complete LLM ExperimentIdentity for
    every attempt. upper and max_output_tokens must come from approved immutable
    protocol configuration, not pricing estimates made here. observations holds
    raw per-response evidence; unknown cost keeps the full durable reservation.

    For process caps, enter this bridge first, then EvolveRunBudget. Exit in the
    reverse order. Never mutate wrappers or transport while the context is live.
    """

    def __init__(self, clients, *, ledger, upper, max_output_tokens, identity_factory):
        from fedotllm.llm import AIInference

        if (
            not isinstance(upper, BudgetAmount)
            or upper != BudgetAmount(requests=1, usd_micros=upper.usd_micros)
            or type(upper.usd_micros) is not int
            or upper.usd_micros <= 0
        ):
            raise ProviderBridgeError("positive fixed provider upper required")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ProviderBridgeError("positive output token cap required")
        if not callable(identity_factory):
            raise ProviderBridgeError("identity_factory must be callable")
        self.clients = list({id(client): client for client in clients}.values())
        if not self.clients or any(
            not isinstance(client, AIInference) for client in self.clients
        ):
            raise ProviderBridgeError("AIInference clients required")
        self.ledger, self.upper = ledger, upper
        self.max_output_tokens, self.identity_factory = (
            max_output_tokens,
            identity_factory,
        )
        self.observations = []
        self._saved = []
        self._observation_lock = threading.Lock()
        self._entered = False

    def _validate(self, client):
        provider = client.config.provider
        route = (provider, client.config.model_name)
        if route not in {tuple(MODEL.split("/", 1)), ("openrouter", MODEL)}:
            raise ProviderBridgeError("pinned model and no fallback required")
        expected = "/".join(route)
        cap = client.completion_params.get("max_tokens")
        if (
            client._primary_model() != expected
            or client.completion_params.get("model") != expected
            or client._model_chain() != [expected]
            or client.completion_params.get("custom_llm_provider")
            not in (None, provider)
            or client.config.fallback_models
            or os.environ.get("FEDOTLLM_LLM_FALLBACK")
            or client.completion_params.get("fallbacks")
            or client.completion_params.get("num_retries", 0) != 0
        ):
            raise ProviderBridgeError("pinned model and no fallback required")
        alternate = client.completion_params.get("max_completion_tokens")
        if alternate is not None and (
            type(alternate) is not int or not 0 < alternate <= self.max_output_tokens
        ):
            raise ProviderBridgeError(
                "effective max_completion_tokens exceeds approved cap"
            )
        if type(cap) is not int or not 0 < cap <= self.max_output_tokens:
            raise ProviderBridgeError(
                "effective max_tokens exceeds approved cap or is missing"
            )

    def effective_config(self, client):
        self._validate(client)
        # API credentials can rotate without changing the treatment. The
        # transport settings (including the presence of custom headers) bind
        # the request, but only their digest is persisted.
        params = dict(client.completion_params)
        params.pop("api_key", None)
        metadata = params.get("metadata")
        if isinstance(metadata, dict):
            params["metadata"] = {
                key: value for key, value in metadata.items() if key != "session_id"
            }
        params["caching"] = False
        return canonical_digest(params)

    def _call(self, client, original, messages):
        model_config = self.effective_config(client)
        identity = self.identity_factory(client)
        if not isinstance(identity, ExperimentIdentity) or identity.kind != "llm":
            raise ProviderBridgeError("identity_factory must return an LLM identity")
        context = current_query_context()
        request_digest = canonical_digest(
            {
                "messages": messages,
                "effective_config": model_config,
                "structured_query": {
                    key: context[key]
                    for key in ("query_number", "stage", "response_schema")
                    if key in context
                },
            }
        )
        try:
            ticket = self.ledger.reserve(
                identity, self.upper, request_digest=request_digest
            )
            response = self.ledger.recover_provider(ticket)
            if response is not None:
                return response["text"]
            ticket = self.ledger.start(ticket)
        except BudgetExceeded as exc:
            raise ProviderBudgetExceeded(str(exc)) from exc
        captured = []

        def record(raw):
            if captured:
                raise ProviderBridgeError("multiple transport responses for one ticket")
            content = raw.choices[0].message.content or ""
            provider_id = getattr(raw, "id", None)
            response = dict(
                text=content,
                provider_id=provider_id if isinstance(provider_id, str) else None,
                usage=_raw_observation(raw),
            )
            secrets = [client.config.api_key, client.completion_params.get("api_key")]
            if response != redact_llm_value(response, extra_secrets=secrets):
                raise ProviderBridgeError(
                    "provider evidence contains a configured secret"
                )
            self.ledger.publish_provider_response(
                ticket, request_digest=request_digest, response=response
            )
            captured.append(response)

        token = _provider_capture.set(record)
        try:
            result = original(messages)
            if not captured:
                raise ProviderBridgeError(
                    "provider transport returned no durable response"
                )
        except BaseException as exc:
            # If fsync or parsing failed after publication, reconciliation may
            # find the trusted response on reopen. Never issue a second call here.
            self.ledger.complete(ticket, None)
            with self._observation_lock:
                self.observations.append(
                    {
                        "identity": identity,
                        "model": client.completion_params.get("model"),
                        "status": "unknown",
                        "error": type(exc).__name__,
                    }
                )
            if isinstance(exc, Exception):
                raise ProviderAttemptUnknown(
                    "provider attempt ended without a reliable caller result"
                ) from exc
            raise
        finally:
            _provider_capture.reset(token)
        response = self.ledger.recover_provider(ticket)
        observation = dict(
            response["usage"],
            identity=identity,
            model=client.completion_params.get("model"),
            status="complete"
            if response["usage"]["usd_micros"] is not None
            else "unknown",
            error=None,
        )
        with self._observation_lock:
            self.observations.append(observation)
        return result

    def __enter__(self):
        global \
            _provider_proxy_users, \
            _provider_original_transport, \
            _provider_active_proxy
        from fedotllm import llm

        with _provider_proxy_lock:
            if self._entered:
                raise ProviderBridgeError("bridge already entered")
            acquired = False
            try:
                if (
                    _provider_proxy_users
                    and llm.completion_with_timeout is not _provider_active_proxy
                ):
                    raise ProviderBridgeError("transport ownership changed")
                if not _provider_proxy_users:
                    _provider_original_transport = llm.completion_with_timeout
                    _provider_active_proxy = _make_provider_transport_proxy(
                        _provider_original_transport
                    )
                    llm.completion_with_timeout = _provider_active_proxy
                _provider_proxy_users += 1
                acquired = True
                for client in self.clients:
                    if getattr(client, "_research_budget_owner", None) is not None:
                        raise ProviderBridgeError(
                            "client already has a research bridge"
                        )
                    original = client._complete
                    if (
                        getattr(original, "__func__", None)
                        is not llm.AIInference._complete
                    ):
                        raise ProviderBridgeError(
                            "enter research bridge before other client wrappers"
                        )
                    had_instance = "_complete" in client.__dict__
                    previous = client.__dict__.get("_complete")
                    self._saved.append((client, had_instance, previous))
                    client._research_budget_owner = self
                    client._complete = (
                        lambda messages, client=client, original=original: self._call(
                            client, original, messages
                        )
                    )
            except BaseException:
                if acquired:
                    self._restore()
                raise
            self._entered = True
        return self

    def _restore(self):
        global _provider_proxy_users, _provider_original_transport
        from fedotllm import llm

        for client, had_instance, previous in reversed(self._saved):
            if had_instance:
                client._complete = previous
            else:
                del client._complete
            del client._research_budget_owner
        self._saved.clear()
        self._entered = False
        _provider_proxy_users -= 1
        if not _provider_proxy_users:
            llm.completion_with_timeout = _provider_original_transport

    def __exit__(self, exc_type, exc, tb):
        with _provider_proxy_lock:
            self._restore()
        return False
