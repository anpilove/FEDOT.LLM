"""Fail-closed, process-safe accounting for one frozen research protocol.

The ledger trusts completed accounting and authenticated receipts supplied by its
controller. It never authenticates worker output itself. A reserved ticket is not
permission to launch: only a successful ``start`` call grants that permission.
"""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import stat
import tempfile
import threading

from .protocol import (
    BudgetAmount,
    ExperimentIdentity,
    Receipt,
    StudyProtocol,
    Ticket,
)

_DIMENSIONS = ("requests", "sides", "usd_micros", "worker_seconds")
_STATES = {"reserved", "started", "unknown", "complete"}


class LedgerError(ValueError):
    """Unsafe path, invalid state, or conflicting accounting evidence."""


class BudgetExceeded(LedgerError):
    """The reservation cannot be funded without using protected budget."""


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

    def __init__(self, root: Path, protocol: StudyProtocol):
        if not isinstance(protocol, StudyProtocol):
            raise LedgerError("ledger requires StudyProtocol")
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
        for name, expected in (
            ("protocol_hash", protocol.hash),
            ("study_id", protocol.study_id),
            ("source_hash", protocol.source_hash),
            ("environment_hash", protocol.environment_hash),
            ("profile_hash", protocol.profile.hash),
            ("fidelity", "smoke" if protocol.profile.is_smoke else "full"),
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
            if not isinstance(state, dict) or set(state) != fields:
                raise LedgerError("invalid ledger schema")
            if type(state["schema_version"]) is not int or state["schema_version"] != 1:
                raise LedgerError("unsupported ledger schema")
            if (
                state["protocol_hash"] != self.protocol.hash
                or state["study_id"] != self.protocol.study_id
                or state["limits"] != self.protocol.limits.to_dict()
            ):
                raise LedgerError("ledger protocol conflict")
            if not isinstance(state["tickets"], dict):
                raise LedgerError("invalid tickets schema")
            if not isinstance(state["limits"], dict) or set(state["limits"]) != {
                "total",
                "reserved_final",
            }:
                raise LedgerError("invalid limits schema")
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
        if not isinstance(record, dict) or set(record) != fields:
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

    def reserve(self, identity: ExperimentIdentity, upper: BudgetAmount) -> Ticket:
        """Idempotently reserve identity; a duplicate is never a new launch grant."""
        self._check_identity(identity)
        if not isinstance(upper, BudgetAmount):
            raise LedgerError("upper must be BudgetAmount")
        self._check_units(identity, upper, upper=True)
        with self._transaction() as state:
            record = state["tickets"].get(identity.hash)
            if record is not None:
                if record["upper"] != upper.to_dict():
                    raise LedgerError("identity already reserved with different upper")
                return self._ticket(record)
            self._reserve_checked(state, identity, upper)
            self._publish(state)
            return self._ticket(state["tickets"][identity.hash])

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

    def snapshot(self) -> dict:
        """Fresh checked state plus remaining totals and unresolved identity hashes."""
        with self._transaction() as state:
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
