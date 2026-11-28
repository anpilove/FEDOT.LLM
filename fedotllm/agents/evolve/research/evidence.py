"""Checked research evidence and the explicit model-facing DEV projection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from fedotllm.agents.evolve.evaluation.fedot_quality import worker_artifact_paths
from fedotllm.agents.evolve.execution.checkout import source_fingerprint
from fedotllm.agents.evolve.storage.hypothesis import normalized_patch_hash
from fedotllm.agents.evolve.types import PatchEdit, ScoreResult

from . import budget
from .budget import _directory, _locked_file, _regular, write_json_atomic
from .data import (
    data_contract_from_spec,
    load_research_fold,
    prepare_data_contract,
    train_profile,
)
from .protocol import (
    BudgetAmount,
    DevDiagnosis,
    DevEvidence,
    ExperimentIdentity,
    FrozenCandidate,
    FrozenRevision,
    InvalidDiagnosis,
    NativeLineCount,
    PairedObservation,
    Receipt,
    ResearchProposal,
    Revision,
    STUDY_REVISIONS,
    StudyProtocol,
    Ticket,
    TrainProfile,
    _absolute_path,
    _unique_object,
    canonical_digest,
)
from .runner import registry_for_case, revision_trace_targets


def project_dev_evidence(evidence: DevEvidence) -> dict:
    """Project typed DEV evidence without exposing physical artifacts or logs."""
    if not isinstance(evidence, DevEvidence):
        raise ValueError("model projection requires typed DEV evidence")

    def side(receipt):
        result = {
            "metric": receipt.metric,
            "metric_valid": receipt.metric_valid,
            "status": receipt.status,
            "search_ran": receipt.search_ran,
            "was_tuned": receipt.was_tuned,
            "worker_seconds": receipt.worker_seconds,
            "queue_seconds": receipt.queue_seconds,
        }
        if receipt.native_trace is not None:
            result["native_lines_observed"] = [
                row.to_dict() for row in receipt.native_trace if row.hits
            ]
        return result

    def location(receipt):
        identity = receipt.identity
        return {
            "dataset_id": identity.dataset_id,
            "group_id": identity.group_id,
            "seed": identity.seed,
            "problem": receipt.problem,
            "metric_name": receipt.metric_name,
        }

    return {
        "study_id": evidence.study_id,
        "proposal_id": evidence.proposal_id,
        "protocol_hash": evidence.protocol_hash,
        "revision_id": evidence.active_revision_id,
        "memory_digest": evidence.memory_digest,
        "train_profile": [
            {
                name: getattr(profile, name)
                for name in (
                    "dataset_id",
                    "n_train",
                    "n_features",
                    "n_classes",
                    "missing_fraction",
                    "categorical_features",
                    "constant_features",
                    "forecast_horizon",
                )
            }
            for profile in evidence.train_profile
        ],
        "baseline_results": [location(r) | side(r) for r in evidence.baseline_results],
        "observations": [
            location(pair.stock)
            | {
                "stock": side(pair.stock),
                "patch": side(pair.patch),
                "delta": pair.patch.metric - pair.stock.metric
                if pair.stock.metric_valid
                and pair.patch.metric_valid
                and pair.stock.metric is not None
                and pair.patch.metric is not None
                else None,
            }
            for pair in evidence.observations
        ],
    }


def _json(data):
    try:
        return json.loads(data, object_pairs_hook=_unique_object)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid evidence JSON") from exc


def _artifact(path):
    path = _absolute_path(path, "artifact")
    _regular(path)
    return path.read_bytes()


def _optional_worker_result(path):
    path = _absolute_path(path, "worker result")
    return _artifact(path) if path.exists() else None


def _digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _immutable(mapping, key, value):
    if key in mapping and canonical_digest(mapping[key]) != canonical_digest(value):
        raise ValueError(f"conflicting immutable record: {key}")
    mapping[key] = value


def _worker_attestations(observations, status):
    if not isinstance(observations, dict):
        raise ValueError("missing worker attestations")
    metric_valid = observations.get("metric_valid")
    search_ran = observations.get("search_ran")
    tuned = observations.get("was_tuned")
    if type(metric_valid) is not bool or type(search_ran) is not bool:
        raise ValueError("metric and search attestations require explicit booleans")
    if type(tuned) is not bool and not (
        tuned is None and status != "ok" and not metric_valid
    ):
        raise ValueError("missing or invalid tuning attestation")
    return {"metric_valid": metric_valid, "search_ran": search_ran, "was_tuned": tuned}


def _native_trace(spec, observations, targets, status):
    if canonical_digest(
        {"targets": spec.get("native_trace_targets")}
    ) != canonical_digest({"targets": targets}):
        raise ValueError(
            "worker native trace targets differ from the registered revision"
        )
    counts = observations.get("native_trace_counts")
    if counts is None and (targets is None or status != "ok"):
        return None
    if (
        targets is None
        or not isinstance(counts, dict)
        or counts.keys() != targets.keys()
    ):
        raise ValueError(
            "worker native trace file coverage differs from the registered targets"
        )
    rows = []
    for filename, lines in sorted(targets.items()):
        hits = counts[filename]
        if not isinstance(hits, dict) or hits.keys() != {str(line) for line in lines}:
            raise ValueError(
                "worker native trace line coverage differs from the registered targets"
            )
        rows.extend(NativeLineCount(filename, line, hits[str(line)]) for line in lines)
    return tuple(rows)


def _revision(raw):
    data = dict(raw)
    candidate = dict(data.pop("candidate"))
    for field in ("edits", "proposed_test_edits"):
        candidate[field] = tuple(PatchEdit(**edit) for edit in candidate[field])
    return Revision(**data, candidate=FrozenCandidate(**candidate))


class _Journal:
    """A checked snapshot, atomically published under one stable per-file lock."""

    def __init__(self, root, name, owner):
        self.root = root
        self.path = root / (name + ".json")
        self.lock = root / (name + ".lock")
        self.owner = owner

    def absent(self):
        _absolute_path(self.root, "journal directory")
        return (
            _regular(self.path, missing=True) is None
            and _regular(self.lock, missing=True) is None
        )

    def read(self):
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        data = _json(_artifact(self.path))
        if not isinstance(data, dict) or set(data) != {"owner", "records", "digest"}:
            raise ValueError("invalid journal envelope")
        if data["owner"] != self.owner or data["digest"] != canonical_digest(
            {"owner": self.owner, "records": data["records"]}
        ):
            raise ValueError("journal digest or owner conflict")
        if _artifact(self.lock) != self.owner.encode():
            raise ValueError("journal ownership marker mismatch")
        return data["records"]

    def publish(self, records):
        envelope = {"owner": self.owner, "records": records}
        write_json_atomic(self.path, envelope | {"digest": canonical_digest(envelope)})

    @contextmanager
    def transaction(self, initial=None):
        _directory(self.root)
        with _locked_file(self.lock) as fd:
            marker = os.read(fd, 4096)
            if marker and marker != self.owner.encode():
                raise ValueError("journal ownership conflict")
            if not marker:
                if self.path.exists():
                    data = _json(_artifact(self.path))
                    if data.get("owner") != self.owner:
                        raise ValueError("journal owner conflict")
                elif initial is None:
                    raise ValueError("journal missing")
                else:
                    self.publish(initial)
                os.write(fd, self.owner.encode())
            # A prior publication may have replaced the entry before its directory
            # fsync raised. Reconfirm durability before granting any transition.
            os.fsync(fd)
            budget._sync_directory(self.root)
            records = self.read()
            old_digest = canonical_digest(records)
            yield records
            if canonical_digest(records) != old_digest:
                self.publish(records)


class EvidenceStore:
    """Controller-owned physical evidence. Public reads always reopen durable state."""

    def __init__(self, workspace: Path, protocol: StudyProtocol, *, control_root: Path):
        self._configure(workspace, protocol, control_root, readonly=False)
        with self._db.transaction(self._initial()):
            pass

    def _configure(self, workspace, protocol, control_root, *, readonly):
        self.workspace = _absolute_path(workspace, "workspace")
        self.control_root = _absolute_path(control_root, "control_root")
        self.protocol = protocol
        self._readonly = readonly
        owner = canonical_digest(
            {
                "schema": 1,
                "protocol": protocol.hash,
                "workspace": str(self.workspace),
                "control_root": str(self.control_root),
            }
        )
        self._db = _Journal(self.workspace, "research-evidence", owner)

    @staticmethod
    def _initial():
        return {
            "plans": {},
            "completions": {},
            "witnesses": {},
            "profiles": {},
            "proposal": {},
            "revisions": {},
            "journal": {},
            "seal": {},
            "frozen": {},
            "exposure": {},
        }

    @contextmanager
    def _change(self):
        if self._readonly:
            raise ValueError("read-only evidence store")
        with self._db.transaction() as state:
            yield state

    def _binding(self, identity):
        p = self.protocol
        b = next((b for b in p.datasets if b.dataset_id == identity.dataset_id), None)
        if (
            b is None
            or identity.kind != "fedot"
            or identity.study_id != p.study_id
            or identity.protocol_hash != p.hash
            or identity.seed not in p.seeds
            or identity.role != b.role
            or identity.group_id != b.group_id
            or identity.split_digest != b.split_digest
            or identity.source_hash != p.source_hash
            or identity.environment_hash != p.environment_hash
            or identity.profile_hash != p.profile.hash
            or identity.fidelity != ("smoke" if p.profile.is_smoke else "full")
        ):
            raise ValueError("side origin conflicts with protocol")
        return b

    def _check_identity(self, state, identity):
        b = self._binding(identity)
        if identity.role == "calibration" or identity.stage == "profile_development":
            if identity.role == "calibration":
                valid_stage = identity.stage == "calibration"
            else:
                valid_stage = identity.role == "dev" and identity.side == "stock"
            patch_hash = _digest_bytes(
                ("stock-control:" + self.protocol.source_hash).encode()
            )
            if not (
                valid_stage
                and identity.revision_id == "r0"
                and identity.proposal_id is None
                and identity.checkout_hash == identity.source_hash
                and identity.patch_hash == patch_hash
            ):
                raise ValueError("invalid stock-control origin")
        else:
            rev = self._registered(state, identity.revision_id)
            if (
                identity.stage != identity.role
                or identity.proposal_id != rev.proposal_id
                or identity.patch_hash != rev.patch_hash
                or identity.checkout_hash
                != (rev.source_hash if identity.side == "stock" else rev.checkout_hash)
            ):
                raise ValueError("invalid revision origin")
        return b

    def _paths(self, b, identity, worker_paths):
        root = self.workspace / "attempts"
        invocation = worker_paths.get("worker_invocation_id")
        if not isinstance(invocation, str):
            raise ValueError("missing worker invocation")
        expected = worker_artifact_paths(
            b.descriptor.task_id,
            identity.side,
            identity.proposal_id,
            identity.attempt,
            root=root,
            worker_invocation_id=invocation,
        )
        # Native tracing is optional and its switch may differ on resume.
        trace = expected.pop("fedot_trace_dir", None)
        paths = dict(worker_paths)
        actual_trace = paths.pop("fedot_trace_dir", None)
        if (
            paths != expected
            or Path(paths["worker_spec_path"]).parent != root / invocation
        ):
            raise ValueError("invalid physical artifact origin")
        for key, path in paths.items():
            if key.endswith("_path") or key.endswith("_dir"):
                _absolute_path(path, key)
        if actual_trace is not None:
            canonical_trace = Path(expected["worker_result_path"]).with_suffix(
                ".fedot-traces"
            )
            if actual_trace != (trace or str(canonical_trace)):
                raise ValueError("invalid trace origin")
        return worker_paths

    def _registered(self, state, revision_id):
        if revision_id not in state["revisions"]:
            raise ValueError("unregistered revision origin")
        return _revision(state["revisions"][revision_id])

    def record_proposal(self, proposal: ResearchProposal, *, slot=1):
        if not isinstance(proposal, ResearchProposal) or (
            proposal.study_id,
            proposal.source_hash,
            proposal.protocol_hash,
        ) != (self.protocol.study_id, self.protocol.source_hash, self.protocol.hash):
            raise ValueError("proposal origin mismatch")
        key = self._proposal_slot_key(slot)
        with self._change() as state:
            proposals = state["proposal"]
            if key not in proposals and (
                state["seal"]
                or any(
                    raw["proposal_id"] == proposal.proposal_id
                    for raw in proposals.values()
                )
            ):
                raise ValueError("duplicate proposal or sealed portfolio")
            _immutable(proposals, key, proposal.to_dict())

    def _proposal_slot_key(self, slot):
        self.protocol.portfolio_limits.revisions(slot)
        return str(slot) if self.protocol.portfolio else "proposal"

    def load_proposal(self, *, slot=1):
        raw = self._db.read()["proposal"].get(self._proposal_slot_key(slot))
        return ResearchProposal(**raw) if raw else None

    def _proposal_for_revision(self, state, revision_id):
        number = int(revision_id[1:])
        slot = (number - 1) // self.protocol.portfolio_limits.revisions_per_proposal + 1
        raw = state["proposal"].get(self._proposal_slot_key(slot))
        if raw is None:
            raise ValueError("revision has no registered proposal")
        return ResearchProposal(**raw), slot

    def _check_checkout(self, revision):
        if (
            revision.protocol_hash != self.protocol.hash
            or revision.study_id != self.protocol.study_id
            or revision.source_hash != self.protocol.source_hash
            or revision.kind != "patch"
            or source_fingerprint(revision.source_checkout) != revision.source_hash
            or source_fingerprint(revision.checkout) != revision.checkout_hash
        ):
            raise ValueError("revision physical checkout or study origin mismatch")
        for edit in revision.candidate.edits:
            path = _absolute_path(
                revision.checkout / edit.file_path, "candidate target"
            )
            if (
                not path.is_relative_to(revision.checkout)
                or not path.is_file()
                or (
                    revision.opened_files is None
                    and edit.new_code not in path.read_text()
                )
            ):
                raise ValueError("candidate edit is not applied")
        if revision.opened_files is not None:
            from ..execution.patch import apply_patch

            if not apply_patch(
                revision.source_checkout,
                revision.candidate,
                expected_fingerprint=revision.checkout_hash,
            ):
                raise ValueError("candidate edit is not applied")
        if (
            normalized_patch_hash(
                revision.candidate, revision.source_hash, checkout=revision.checkout
            )
            != revision.patch_hash
        ):
            raise ValueError("normalized patch hash mismatch")

    def record_revision(self, revision: Revision):
        self._check_checkout(revision)
        if not self.protocol.accepts_revision(revision.revision_id):
            raise ValueError("revision exceeds the approved portfolio")
        with self._change() as state:
            proposal, slot = self._proposal_for_revision(state, revision.revision_id)
            if proposal.proposal_id != revision.proposal_id or (
                state["seal"] and revision.revision_id not in state["revisions"]
            ):
                raise ValueError("revision conflicts with proposal or sealed portfolio")
            if self.protocol.portfolio:
                revisions = self.protocol.portfolio.revisions(slot)
                index = revisions.index(revision.revision_id)
                parent = revisions[index - 1] if index else None
                if revision.parent_revision_id != parent or (
                    parent is not None and parent not in state["journal"]
                ):
                    raise ValueError(
                        "revision parent differs from the completed proposal chain"
                    )
            if (revision.opened_files is None) != (proposal.related_sites is None):
                raise ValueError("revision source context differs from proposal format")
            if revision.opened_files is not None:
                initial_files = {
                    site.file_path
                    for site in (proposal.opened_site, *proposal.related_sites)
                }
                if not initial_files.issubset(revision.opened_files):
                    raise ValueError("revision lost opened proposal files")
            _immutable(state["revisions"], revision.revision_id, revision.to_dict())

    def load_revision(self, revision_id):
        revision = self._registered(self._db.read(), revision_id)
        self._check_checkout(revision)
        return revision

    def saved_revision(self, revision_id):
        state = self._db.read()
        if revision_id not in state["revisions"]:
            return None
        revision = self._registered(state, revision_id)
        self._check_checkout(revision)
        return revision

    def study_binding(self):
        record = self._db.read().get("study_binding")
        if record is not None and record["inputs"][
            "test_allowlist_hash"
        ] != canonical_digest(record["test_nodes"]):
            raise ValueError("workspace test declaration allowlist has changed")
        return record

    def bind_study(self, binding, *, test_nodes):
        """Persist pre-execution test declarations with the immutable owner inputs."""
        with self._change() as state:
            record = state.get("study_binding")
            if record is None:
                if any(state.values()) or test_nodes is None:
                    raise ValueError(
                        "workspace cannot adopt previous evidence or missing test declarations"
                    )
                record = {"inputs": binding, "test_nodes": sorted(test_nodes)}
                state["study_binding"] = record
            if record["inputs"] != binding or binding[
                "test_allowlist_hash"
            ] != canonical_digest(record["test_nodes"]):
                raise ValueError(
                    "workspace study input binding or test declaration allowlist differs"
                )
            return frozenset(record["test_nodes"])

    def revision_step(self, revision_id, name):
        return self._db.read().get("revision_steps", {}).get(revision_id, {}).get(name)

    def record_revision_step(self, revision_id, name, value):
        """Durably save a local stage's input or result before the next stage."""
        with self._change() as state:
            if state["seal"] or not self.protocol.accepts_revision(revision_id):
                raise ValueError("cannot change a sealed or foreign revision step")
            steps = state.setdefault("revision_steps", {}).setdefault(revision_id, {})
            _immutable(steps, name, value)

    def check_revision_recovery(self):
        steps = self._db.read().get("revision_steps", {})
        for revision_id, records in steps.items():
            for key in records:
                if (
                    key.endswith(":started")
                    and key.removesuffix(":started") not in records
                ):
                    raise ValueError(
                        f"{revision_id} local experiment {key} lacks a trusted completion"
                    )

    def portfolio_progress(self):
        return self._portfolio_progress(self._db.read())

    def _portfolio_progress(self, state):
        return {
            "proposals": {
                slot: row["proposal_id"] for slot, row in state["proposal"].items()
            },
            "branch_stops": state.get("branch_stops", {}),
            "selection_revision_ids": self._selection_ids(state)
            if state["seal"]
            else (),
        }

    def branch_stop(self, slot):
        return self._db.read().get("branch_stops", {}).get(str(slot))

    def record_branch_stop(self, slot, reason):
        if reason not in {
            "revision_cap_reached",
            "budget_exhausted",
            "invalid_hypothesis",
            "rejected_revision",
            "invalid_dev_measurement",
            "infrastructure_failure",
            "implementation_failure",
            "invalid_diagnosis",
        }:
            raise ValueError("unknown proposal branch outcome")
        revisions = self.protocol.portfolio_limits.revisions(slot)
        with self._change() as state:
            if state["seal"]:
                raise ValueError("proposal branch cannot change after DEV seal")
            if reason == "revision_cap_reached" and any(
                state["journal"].get(key, {}).get("diagnosis") is None
                for key in revisions
            ):
                raise ValueError("branch revision cap requires all planned diagnoses")
            _immutable(state.setdefault("branch_stops", {}), str(slot), reason)

    def prior_dev_history(self):
        """Expose only revalidated DEV observations from completed earlier branches."""
        state = self._db.read()
        history = []
        for key, row in state["journal"].items():
            if row["coverage"] != "complete":
                continue
            projection = project_dev_evidence(self._export(state, key))
            history.append(
                {
                    name: projection[name]
                    for name in ("proposal_id", "revision_id", "observations")
                }
            )
        return history

    @staticmethod
    def _slot(identity):
        data = identity.to_dict()
        del data["attempt"]
        return canonical_digest(data)

    def _active(self, state, identity):
        slot = self._slot(identity)
        candidates = (
            plan["identity"]["attempt"]
            for plan in state["plans"].values()
            if plan["slot"] == slot
        )
        if identity.attempt != max(candidates, default=0):
            raise ValueError("superseded or missing physical attempt")

    def _mutable_side(self, state, identity):
        exposed = None
        if identity.role == "final":
            exposed = self._exposed(state)
            if exposed is None or exposed.revision.revision_id != identity.revision_id:
                raise ValueError("FINAL requires a matching shared exposure")
        if identity.stage == "profile_development" and state["proposal"]:
            raise ValueError("profiling must precede the proposal")
        if identity.role == "dev" and (
            state["seal"] or identity.revision_id in state["journal"]
        ):
            raise ValueError("DEV outcome is closed")
        if identity.role == "selection" and (
            not state["seal"]
            or state["frozen"]
            or identity.revision_id not in self._selection_ids(state)
        ):
            raise ValueError(
                "selection requires a sealed DEV candidate before freezing"
            )
        return exposed

    def recover_worker_accounting(self, ledger):
        """Authenticate paid sides and preflight all pending starts before scheduling."""
        state = self._db.read()
        workers = {
            key: row
            for key, row in ledger.snapshot()["tickets"].items()
            if row["identity"]["kind"] == "fedot"
        }
        plans, acknowledgments, witnesses = (
            state["plans"],
            state["completions"],
            state["witnesses"],
        )
        if (
            plans.keys() - workers.keys()
            or (acknowledgments.keys() | witnesses.keys()) - plans.keys()
        ):
            raise ValueError(
                "worker attempt missing its matching budget ticket or plan"
            )

        reusable, unsettled = {}, []
        exposed = None
        slots = set()
        upper = BudgetAmount(
            sides=1, worker_seconds=self.protocol.profile.watchdog_seconds
        )
        for key, record in workers.items():
            identity = ExperimentIdentity(**record["identity"])
            binding = self._check_identity(state, identity)
            if identity.role == "selection" and (
                not state["seal"]
                or identity.revision_id not in self._selection_ids(state)
            ):
                raise ValueError(f"unauthorized selection worker attempt {key}")
            slot = self._slot(identity)
            if (
                identity.attempt != 1
                or slot in slots
                or record["upper"] != upper.to_dict()
            ):
                raise ValueError(f"worker attempt {key} differs from planned matrix")
            slots.add(slot)
            plan = plans.get(key)
            if plan is not None:
                if (
                    plan["identity"] != record["identity"]
                    or plan["ticket"]
                    != replace(ledger._ticket(record), state="reserved").to_dict()
                    or plan["slot"] != slot
                ):
                    raise ValueError(f"worker attempt {key} conflicts with its plan")
                paths = self._paths(binding, identity, plan["paths"])

            if record["starts"] == 0 and record["state"] == "reserved":
                self._mutable_side(state, identity)
                if (
                    key in acknowledgments
                    or key in witnesses
                    or (
                        plan is not None
                        and Path(paths["worker_spec_path"]).parent.exists()
                    )
                ):
                    raise ValueError(f"unstarted worker attempt {key} has side effects")
                if plan is not None:
                    reusable[key] = plan
                continue
            if record["starts"] != 1 or key not in acknowledgments or plan is None:
                raise ValueError(f"ambiguous worker attempt {key}; cannot relaunch")
            side_exposure = None
            if identity.role == "final":
                if exposed is None:
                    exposed = self._exposed(state)
                    if exposed is None:
                        raise ValueError(
                            "FINAL evidence requires its original exposure"
                        )
                side_exposure = exposed
            if key in witnesses:
                receipt, _ = self._checked_artifact(state, identity, side_exposure)
                if record["receipt_hash"] not in (None, receipt.hash):
                    raise ValueError(
                        f"worker receipt conflicts with budget ticket {key}"
                    )
            elif record["state"] == "complete":
                raise ValueError(f"settled worker attempt {key} lost its witness")
            else:
                receipt, _ = self._physical(
                    state, identity, paths["worker_result_path"], side_exposure
                )
            reusable[key] = receipt
            if record["receipt_hash"] is None:
                unsettled.append((identity, receipt, plan, upper, key in witnesses))

        # Validate every existing side before mutating or granting any work.
        for identity, receipt, plan, upper, witnessed in unsettled:
            if not witnessed:
                receipt = self.record_side(
                    identity, plan["paths"]["worker_result_path"]
                )
            ticket = ledger.reserve(identity, upper)
            ledger.reconcile(ticket, receipt)
        return reusable

    def plan_side(self, identity, *, worker_paths, ticket, queue_seconds):
        with self._change() as state:
            b = self._check_identity(state, identity)
            self._mutable_side(state, identity)
            if identity.role != "final":
                self._check_prior_exposures(b)
            self._paths(b, identity, worker_paths)
            if (
                not isinstance(ticket, Ticket)
                or ticket.identity != identity
                or ticket.state != "reserved"
                or ticket.ticket_id != identity.hash
                or ticket.upper
                != BudgetAmount(
                    sides=1, worker_seconds=self.protocol.profile.watchdog_seconds
                )
            ):
                raise ValueError("plan requires the matching reserved side ticket")
            if (
                type(queue_seconds) not in (int, float)
                or not math.isfinite(queue_seconds)
                or queue_seconds < 0
            ):
                raise ValueError("invalid queue seconds")
            slot = self._slot(identity)
            plan = dict(
                identity=identity.to_dict(),
                paths=dict(worker_paths),
                ticket=ticket.to_dict(),
                queue_seconds=queue_seconds,
                slot=slot,
            )
            if self.protocol.schema_version >= 2 and identity.revision_id != "r0":
                revision = self._registered(state, identity.revision_id)
                plan["native_trace_targets"] = revision_trace_targets(
                    revision, identity.side
                )
            if identity.hash not in state["plans"]:
                for key, prior in state["plans"].items():
                    if (
                        prior["paths"]["worker_invocation_id"]
                        == worker_paths["worker_invocation_id"]
                    ):
                        raise ValueError("worker invocation is already planned")
                    if prior["slot"] == slot and (
                        key in state["witnesses"]
                        or key in state.get("completions", {})
                        or prior["identity"]["attempt"] >= identity.attempt
                        or prior["ticket"]["generation"] >= ticket.generation
                    ):
                        raise ValueError("conflicting physical attempt")
                if Path(worker_paths["worker_result_path"]).parent.exists():
                    raise ValueError("cannot authorize a previously used invocation")
            _immutable(state["plans"], identity.hash, plan)
            self._active(state, identity)
        return plan.get("native_trace_targets")

    def _terminal_timeout(
        self, identity, binding, paths, outcome, worker_elapsed, *, has_worker_result
    ):
        """Authenticate the native parent's separate terminal veto, not the worker's metric."""
        obs = outcome.metric_observations
        kind = obs.get("timeout_kind")
        reaped = obs.get("worker_reaped_return_code")
        if (obs.get("worker_return_code") is None or reaped is not None) and type(
            reaped
        ) is not int:
            raise ValueError("unproven native termination after the worker deadline")
        if (
            outcome.status != "timeout"
            or obs.get("failure_kind") != "timeout"
            or obs.get("metric_outcome") != "not_measured"
            or kind not in {"task_timeout", "watchdog_timeout"}
            or obs.get("timeout_manifest_path") != paths["timeout_manifest_path"]
            or "timeout_manifest_write_error" in obs
            or "worker_elapsed_seconds" not in obs
            or _worker_attestations(obs, "timeout")
            != {"metric_valid": False, "search_ran": False, "was_tuned": None}
        ):
            raise ValueError("missing or inconsistent native terminal timeout evidence")
        observed = obs.get("worker_result_observed")
        if observed is not has_worker_result and not (
            observed is None and has_worker_result
        ):
            raise ValueError(
                "worker result presence differs from the native parent observation"
            )
        side_elapsed = obs.get("side_elapsed_seconds")
        if (
            type(side_elapsed) not in (int, float)
            or not math.isfinite(side_elapsed)
            or side_elapsed < worker_elapsed
        ):
            raise ValueError("invalid parent timeout elapsed time")
        worker_budget = obs.get("worker_timeout_budget_seconds")
        if (
            type(worker_budget) not in (int, float)
            or not math.isfinite(worker_budget)
            or not 0 <= worker_budget <= self.protocol.profile.timeout_seconds
        ):
            raise ValueError("invalid parent timeout worker budget")
        manifest_bytes = _artifact(paths["timeout_manifest_path"])
        manifest = _json(manifest_bytes)
        expected = {
            "schema_version": 1,
            "event": "quality_worker_parent_timeout",
            "status": "timeout",
            "failure_kind": "timeout",
            "metric_outcome": "not_measured",
            "metric_valid": False,
            "timeout_kind": kind,
            "worker_return_code": obs["worker_return_code"],
            "worker_elapsed_seconds": worker_elapsed,
            "side_elapsed_seconds": side_elapsed,
            "worker_timeout_budget_seconds": worker_budget,
            "side_timeout_seconds": float(self.protocol.profile.timeout_seconds),
            "watchdog_timeout_seconds": float(self.protocol.profile.watchdog_seconds),
            "evaluation_identity": identity.to_dict(),
            "proposal_id": identity.proposal_id,
            "side": identity.side,
            "attempt": identity.attempt,
            "attempt_id": paths["attempt_id"],
            "worker_invocation_id": paths["worker_invocation_id"],
            "task_id": binding.descriptor.task_id,
            "source_dataset": binding.descriptor.task_id,
            "registry_identity": registry_for_case(
                self.protocol, binding, identity.seed
            ).identity,
            **{
                k: paths[k]
                for k in (
                    "worker_spec_path",
                    "worker_result_path",
                    "worker_log_path",
                    "stage_status_path",
                    "stack_trace_path",
                )
            },
        }
        if reaped is not None:
            expected["worker_reaped_return_code"] = reaped
        if observed is not None:
            expected["worker_result_observed"] = observed
        if (
            not isinstance(manifest, dict)
            or not set(expected) <= manifest.keys()
            or canonical_digest({k: manifest[k] for k in expected})
            != canonical_digest(expected)
        ):
            raise ValueError(
                "terminal timeout manifest conflicts with planned invocation or native outcome"
            )
        return {
            "manifest_path": paths["timeout_manifest_path"],
            "manifest_sha256": _digest_bytes(manifest_bytes),
            "timeout_kind": kind,
            **({"worker_reaped_return_code": reaped} if reaped is not None else {}),
        }

    def _terminal_exit(self, identity, paths, outcome, elapsed, code):
        obs = outcome.metric_observations
        manifest_path = Path(paths["worker_result_path"]).with_suffix(".exit.json")
        error = "worker_signal" if type(code) is int and code < 0 else "worker_exit"
        absent_metric = {"metric_valid": False, "search_ran": False, "was_tuned": None}
        if (
            type(code) is not int
            or outcome.status != "invalid"
            or obs.get("parent_exit_manifest_path") != str(manifest_path)
            or obs.get("failure_kind") != error
            or _worker_attestations(obs, outcome.status) != absent_metric
        ):
            raise ValueError("unproven native termination without a worker result")
        expected = {
            "schema_version": 1,
            "event": "quality_worker_parent_exit",
            "status": "invalid",
            "failure_kind": error,
            "evaluation_identity": identity.to_dict(),
            "worker_invocation_id": paths["worker_invocation_id"],
            "worker_return_code": code,
            "worker_elapsed_seconds": elapsed,
            "worker_result_path": paths["worker_result_path"],
            "metric_valid": False,
        }
        blob = _artifact(manifest_path)
        if canonical_digest(_json(blob)) != canonical_digest(expected):
            raise ValueError(
                "terminal exit manifest conflicts with planned native invocation"
            )
        return {
            "manifest_path": str(manifest_path),
            "manifest_sha256": _digest_bytes(blob),
            "failure_kind": error,
        }

    def acknowledge_side(
        self, identity: ExperimentIdentity, outcome: ScoreResult
    ) -> None:
        """Persist the native parent's process outcome before any worker metric can enter evidence."""
        if not isinstance(outcome, ScoreResult) or not isinstance(
            outcome.metric_observations, dict
        ):
            raise ValueError("completion requires the native parent ScoreResult")
        with self._change() as state:
            self._active(state, identity)
            binding = self._check_identity(state, identity)
            self._mutable_side(state, identity)
            plan = state["plans"][identity.hash]
            paths = self._paths(binding, identity, plan["paths"])
            obs = outcome.metric_observations
            if (
                outcome.task_id != binding.descriptor.task_id
                or type(outcome.seed) is not int
                or outcome.seed != identity.seed
                or obs.get("worker_paths") != paths
                or any(
                    obs.get(k) != paths[k]
                    for k in (
                        "worker_invocation_id",
                        "worker_result_path",
                        "worker_log_path",
                    )
                )
            ):
                raise ValueError(
                    "parent completion differs from planned worker invocation"
                )
            code = obs.get("worker_return_code")
            elapsed = obs.get("worker_elapsed_seconds", obs.get("elapsed_seconds"))
            if (
                (code is not None and type(code) is not int)
                or type(elapsed) not in (int, float)
                or not math.isfinite(elapsed)
                or elapsed < 0
            ):
                raise ValueError(
                    "completion requires a measured process duration and a valid return code"
                )
            if outcome.status not in {"ok", "invalid", "crash", "timeout"}:
                raise ValueError("invalid parent completion status")
            if outcome.status == "ok" and (
                code != 0
                or obs.get("metric_valid") is not True
                or type(outcome.score) not in (int, float)
                or not math.isfinite(outcome.score)
            ):
                raise ValueError(
                    "successful completion requires a clean exit and valid native metric"
                )
            result_bytes = _optional_worker_result(paths["worker_result_path"])
            raw = _json(result_bytes) if result_bytes is not None else {}
            if not isinstance(raw, dict):
                raise ValueError("invalid native worker result")
            terminal = None
            if (
                "timeout_manifest_path" in obs
                or obs.get("failure_kind") == "timeout"
                or "timeout_kind" in obs
                or (outcome.status == "timeout" and raw.get("status") != "timeout")
            ):
                terminal = self._terminal_timeout(
                    identity,
                    binding,
                    paths,
                    outcome,
                    elapsed,
                    has_worker_result=result_bytes is not None,
                )
            if code is None and terminal is None:
                raise ValueError("unproven native termination without a return code")
            exited = None
            absent_metric = {
                "metric_valid": False,
                "search_ran": False,
                "was_tuned": None,
            }
            if result_bytes is None:
                if terminal is None:
                    if outcome.status == "ok":
                        raise ValueError(
                            "successful native completion requires a worker result"
                        )
                    exited = self._terminal_exit(
                        identity, paths, outcome, elapsed, code
                    )
                attestations = absent_metric
            else:
                if "parent_exit_manifest_path" in obs:
                    raise ValueError(
                        "worker result appeared after the native parent exit"
                    )
                attestations = _worker_attestations(
                    raw.get("metric_observations"), raw.get("status")
                )
                if (
                    terminal is None
                    and _worker_attestations(obs, outcome.status) != attestations
                ):
                    raise ValueError("native parent and worker attestations differ")
            completion = {
                "identity_hash": identity.hash,
                "ticket_generation": plan["ticket"]["generation"],
                "worker_invocation_id": paths["worker_invocation_id"],
                "return_code": code,
                "status": outcome.status,
                "metric": outcome.score if outcome.status == "ok" else None,
                "worker_elapsed_seconds": elapsed,
                "worker_attestations": attestations,
                "artifact_sha256": {
                    "worker_spec_path": _digest_bytes(
                        _artifact(paths["worker_spec_path"])
                    ),
                    "worker_result_path": (
                        _digest_bytes(result_bytes)
                        if result_bytes is not None
                        else None
                    ),
                    "worker_log_path": _digest_bytes(
                        _artifact(paths["worker_log_path"])
                    ),
                },
            }
            if outcome.status == "timeout":
                # None distinguishes a checked worker budget timeout from old
                # timeout records that never established the origin of the veto.
                completion["parent_timeout"] = terminal
            if exited is not None:
                completion["parent_exit"] = exited
            persisted = [
                paths[name]
                for name, digest in completion["artifact_sha256"].items()
                if digest is not None
            ]
            if outcome.status == "timeout" and terminal is not None:
                persisted.append(paths["timeout_manifest_path"])
            for name in persisted:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            budget._sync_directory(Path(paths["worker_spec_path"]).parent)
            budget._sync_directory(self.workspace / "attempts")
            _immutable(state.setdefault("completions", {}), identity.hash, completion)

    def _physical(self, state, identity, result_path, exposed):
        self._active(state, identity)
        plan = state["plans"][identity.hash]
        b = self._check_identity(state, identity)
        paths = self._paths(b, identity, plan["paths"])
        if (
            str(result_path) != paths["worker_result_path"]
            or plan["identity"] != identity.to_dict()
        ):
            raise ValueError("worker result origin differs from plan")
        spec_bytes = _artifact(paths["worker_spec_path"])
        result_bytes = _optional_worker_result(result_path)
        log_bytes = _artifact(paths["worker_log_path"])
        completion = state.get("completions", {}).get(identity.hash)
        hashes = {
            "worker_spec_path": _digest_bytes(spec_bytes),
            "worker_result_path": (
                _digest_bytes(result_bytes) if result_bytes is not None else None
            ),
            "worker_log_path": _digest_bytes(log_bytes),
        }
        if (
            completion is None
            or completion["identity_hash"] != identity.hash
            or completion["ticket_generation"] != plan["ticket"]["generation"]
            or completion["worker_invocation_id"] != paths["worker_invocation_id"]
            or completion["artifact_sha256"] != hashes
        ):
            raise ValueError("missing or conflicting physical completion proof")
        spec = _json(spec_bytes)
        contract = data_contract_from_spec(spec, physical_worker=True)
        if (
            contract.protocol_hash != self.protocol.hash
            or contract.protocol_path != self.protocol.origin_path
        ):
            raise ValueError("worker protocol origin differs from workspace")
        common = dict(
            evaluation_identity=identity.to_dict(),
            attempt=identity.attempt,
            side=identity.side,
            source_dataset=b.descriptor.task_id,
            proposal_id=identity.proposal_id,
            attempt_id=paths["attempt_id"],
            worker_invocation_id=paths["worker_invocation_id"],
            registry_identity=registry_for_case(
                self.protocol, b, identity.seed
            ).identity,
        )

        def require(raw, expected):
            if (
                not isinstance(raw, dict)
                or not set(expected) <= raw.keys()
                or canonical_digest({k: raw[k] for k in expected})
                != canonical_digest(expected)
            ):
                raise ValueError(
                    "physical worker origin conflicts with planned identity"
                )

        require(
            spec,
            common
            | {
                "worker_log_path": paths["worker_log_path"],
                "stack_trace_path": paths["stack_trace_path"],
            },
        )
        if identity.role == "final" and (
            exposed is None or exposed.revision.revision_id != identity.revision_id
        ):
            raise ValueError("FINAL witness requires matching shared exposure")
        witness = {
            "completion": completion,
            "spec_path": paths["worker_spec_path"],
            "spec_sha256": hashes["worker_spec_path"],
        }
        receipt_origin = dict(
            identity=identity,
            worker_log_path=paths["worker_log_path"],
            worker_log_sha256=hashes["worker_log_path"],
            worker_seconds=math.ceil(completion["worker_elapsed_seconds"]),
            queue_seconds=plan["queue_seconds"],
            problem=b.descriptor.problem,
            metric_name=b.descriptor.metric,
            exposure_token=exposed.exposure_token if exposed is not None else None,
        )
        terminal = completion.get("parent_timeout")
        if terminal is not None:
            if (
                completion["status"] != "timeout"
                or terminal["manifest_path"] != paths["timeout_manifest_path"]
                or _digest_bytes(_artifact(paths["timeout_manifest_path"]))
                != terminal["manifest_sha256"]
            ):
                raise ValueError("terminal timeout manifest proof changed")
        if result_bytes is None:
            parent = terminal or completion.get("parent_exit")
            if (
                parent is None
                or completion["metric"] is not None
                or completion["status"] not in {"timeout", "invalid"}
            ):
                raise ValueError("missing authenticated parent-only terminal evidence")
            if terminal is None and (
                parent["manifest_path"]
                != str(Path(result_path).with_suffix(".exit.json"))
                or type(completion["return_code"]) is not int
                or _digest_bytes(_artifact(parent["manifest_path"]))
                != parent["manifest_sha256"]
            ):
                raise ValueError("terminal exit manifest proof changed")
            receipt = Receipt(
                **receipt_origin,
                result_path=parent["manifest_path"],
                result_sha256=parent["manifest_sha256"],
                result_origin="native_parent",
                metric=None,
                metric_valid=False,
                search_ran=False,
                was_tuned=None,
                status=completion["status"],
                failure_kind=terminal["timeout_kind"]
                if terminal
                else parent["failure_kind"],
            )
            return receipt, witness | {"receipt": receipt.to_dict()}

        result = _json(result_bytes)
        require(
            result, common | {"seed": identity.seed, "task_id": b.descriptor.task_id}
        )
        status = result.get("status")
        flags = result.get("metric_observations")
        if status not in {"ok", "invalid", "crash", "timeout"} or not isinstance(
            flags, dict
        ):
            raise ValueError("invalid native worker status")
        duration = result.get("duration_s")
        if (
            type(duration) not in (int, float)
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise ValueError("missing or invalid native worker duration")
        if "score" not in result or (
            status != "ok"
            and (result["score"] is not None or flags.get("metric_valid") is not False)
        ):
            raise ValueError("invalid failed native measurement")
        attestations = _worker_attestations(flags, status)
        if completion.get("worker_attestations") != attestations:
            raise ValueError("missing or conflicting native parent attestations")
        native_trace = None
        failure_kind = None
        if self.protocol.schema_version >= 2:
            native_trace = _native_trace(
                spec, flags, plan.get("native_trace_targets"), status
            )
            if completion["status"] != "ok":
                if terminal is not None:
                    failure_kind = terminal["timeout_kind"]
                elif completion["return_code"] < 0:
                    failure_kind = "worker_signal"
                elif status == "ok":
                    failure_kind = "worker_exit"
                else:
                    failure_kind = result.get("failure_kind")
        receipt = Receipt(
            **receipt_origin,
            result_path=result_path,
            result_sha256=hashes["worker_result_path"],
            metric=result["score"],
            status=status,
            native_trace=native_trace,
            failure_kind=failure_kind,
            **attestations,
        )
        if completion["status"] == "timeout" and (
            "parent_timeout" not in completion
            or (terminal is None and status != "timeout")
        ):
            raise ValueError("missing checked native timeout origin")
        if terminal is not None:
            # The process deadline is authoritative even if the child wrote a
            # valid metric before hanging during shutdown.
            receipt = replace(
                receipt,
                status="timeout",
                metric=None,
                metric_valid=False,
                search_ran=False,
                was_tuned=None,
            )
        elif completion["status"] == "ok":
            if (
                receipt.status != "ok"
                or not receipt.metric_valid
                or receipt.metric != completion["metric"]
                or completion["return_code"] != 0
            ):
                raise ValueError("parent completion conflicts with raw worker metric")
        else:
            # Preserve the original worker bytes and its search/tuning observations.
            # A failed process cannot supply a usable metric, even if it wrote one.
            receipt = replace(
                receipt, status=completion["status"], metric_valid=False, metric=None
            )
        return receipt, witness | {"receipt": receipt.to_dict()}

    def record_side(self, identity, result_path):
        with self._change() as state:
            if identity.hash not in state["plans"]:
                raise ValueError("unplanned worker result origin")
            exposed = None
            if identity.hash not in state["witnesses"] or identity.role == "final":
                exposed = self._mutable_side(state, identity)
            receipt, witness = self._physical(state, identity, result_path, exposed)
            _immutable(state["witnesses"], identity.hash, witness)
            return receipt

    def _checked_artifact(self, state, identity, exposed):
        witness = state["witnesses"].get(identity.hash)
        if witness is None:
            raise ValueError("no recorded physical evidence for identity")
        receipt, current = self._physical(
            state,
            identity,
            state["plans"][identity.hash]["paths"]["worker_result_path"],
            exposed,
        )
        if current != witness:
            raise ValueError("previously recorded physical evidence changed")
        return receipt, current

    def checked_artifacts(self, identity):
        """Reopen the human-only spec/result/log proof for one recorded side."""
        state = self._db.read()
        exposed = self._exposed(state) if identity.role == "final" else None
        return self._checked_artifact(state, identity, exposed)[1]

    def _checked(self, state, role, revision_id):
        exposed = None
        if role == "final" and any(
            v["receipt"]["identity"]["role"] == "final"
            for v in state["witnesses"].values()
        ):
            exposed = self._exposed(state)
            if exposed is None:
                raise ValueError("recorded FINAL has no matching shared exposure")
        receipts = []
        for key in state["witnesses"]:
            origin = state["plans"][key]["identity"]
            if (origin["role"], origin["revision_id"]) != (role, revision_id):
                continue
            receipt, _ = self._checked_artifact(
                state, ExperimentIdentity(**origin), exposed
            )
            receipts.append(receipt)
        return tuple(
            sorted(
                receipts,
                key=lambda r: (r.identity.dataset_id, r.identity.seed, r.identity.side),
            )
        )

    @staticmethod
    def _pairs(receipts):
        groups = {}
        for receipt in receipts:
            i = receipt.identity
            sides = groups.setdefault((i.dataset_id, i.seed), {})
            if i.side in sides:
                raise ValueError("duplicate checked measurement")
            sides[i.side] = receipt
        return tuple(
            PairedObservation(sides["stock"], sides["patch"])
            for sides in groups.values()
            if len(sides) == 2
        )

    def load_pairs(self, role, revision_id):
        return self._pairs(self._checked(self._db.read(), role, revision_id))

    def record_train_profile(self, profile: TrainProfile):
        if not isinstance(profile, TrainProfile):
            raise ValueError("untyped training profile")
        b = next(
            (
                b
                for b in self.protocol.datasets
                if b.dataset_id == profile.dataset_id and b.role == "dev"
            ),
            None,
        )
        if b is None:
            raise ValueError("training profile binding is not DEV")
        self._check_prior_exposures(b)
        contract = prepare_data_contract(self.protocol, b, validate_fold=False)
        if profile != train_profile(b, load_research_fold(contract)[1]):
            raise ValueError("training profile differs from DEV train partition")
        with self._change() as state:
            if state["seal"] or state["proposal"]:
                raise ValueError("training profile must precede proposal")
            _immutable(
                state["profiles"],
                profile.dataset_id,
                dict(contract_hash=contract.hash, profile=profile.to_dict()),
            )

    def _profiles(self, state):
        profiles = []
        for key, raw in sorted(state["profiles"].items()):
            binding = next(
                (
                    b
                    for b in self.protocol.datasets
                    if b.dataset_id == key and b.role == "dev"
                ),
                None,
            )
            if (
                binding is None
                or prepare_data_contract(
                    self.protocol, binding, validate_fold=False
                ).hash
                != raw["contract_hash"]
            ):
                raise ValueError("invalid DEV profile origin")
            profile = TrainProfile(**raw["profile"])
            if profile.dataset_id != key:
                raise ValueError("mismatched DEV profile origin")
            profiles.append(profile)
        return tuple(profiles)

    def _export(self, state, revision_id, *, proposal_id=None):
        if revision_id is not None:
            proposal_id = self._registered(state, revision_id).proposal_id
        elif proposal_id is None and self.protocol.portfolio is None:
            proposal_id = state["proposal"].get("proposal", {}).get("proposal_id")
        profiles = self._profiles(state)
        return DevEvidence(
            self.protocol.study_id,
            proposal_id,
            self.protocol.hash,
            profiles,
            self._checked(state, "dev", "r0"),
            revision_id,
            self._pairs(self._checked(state, "dev", revision_id))
            if revision_id
            else (),
            self._memory_digest(state),
        )

    def dev_outcome(self, revision_id):
        return self._db.read()["journal"].get(revision_id)

    @staticmethod
    def _diagnosis_inputs(state, row):
        if row is None:
            return state
        return dict(
            state,
            journal={k: state["journal"][k] for k in row["prior_revision_ids"]},
            proposal=(
                {k: state["proposal"][k] for k in row["prior_proposal_slots"]}
                if "prior_proposal_slots" in row
                else state["proposal"]
            ),
            portfolio_resolution=None,
        )

    def dev_journal(self):
        state = self._db.read()
        self._memory_digest(state)
        return tuple(state["journal"][k] for k in sorted(state["journal"]))

    def record_dev_outcome(
        self, revision_id, *, diagnosis: DevDiagnosis | None = None, issue=None
    ):
        with self._change() as state:
            rev = self._registered(state, revision_id)
            self._check_checkout(rev)
            sides = self._checked(state, "dev", revision_id)
            expected = (
                sum(b.role == "dev" for b in self.protocol.datasets)
                * len(self.protocol.seeds)
                * 2
            )
            saved = state["journal"].get(revision_id)
            prior_ids = (
                saved["prior_revision_ids"] if saved else sorted(state["journal"])
            )
            if diagnosis is not None:
                if not isinstance(diagnosis, DevDiagnosis) or (
                    diagnosis.study_id,
                    diagnosis.proposal_id,
                    diagnosis.protocol_hash,
                    diagnosis.revision_id,
                ) != (rev.study_id, rev.proposal_id, rev.protocol_hash, revision_id):
                    raise ValueError("diagnosis origin mismatch")
                # The model saw the evidence immediately BEFORE this journal admission.
                prior = self._diagnosis_inputs(state, saved)
                if diagnosis.evidence_digest != self._export(prior, revision_id).hash:
                    raise ValueError("diagnosis evidence digest mismatch")
                allowed = (
                    revision_trace_targets(rev, "patch")
                    if diagnosis.mechanism_targets
                    else {}
                )
                if any(
                    target.line not in allowed.get(target.file_path, ())
                    for target in diagnosis.mechanism_targets or ()
                ):
                    raise InvalidDiagnosis(
                        "diagnosis targets must be registered executable patch lines"
                    )
            rows = [
                {
                    "dataset_id": r.identity.dataset_id,
                    "group_id": r.identity.group_id,
                    "seed": r.identity.seed,
                    "side": r.identity.side,
                    "attempt": r.identity.attempt,
                    "metric": r.metric,
                    "metric_valid": r.metric_valid,
                    "status": r.status,
                    "problem": r.problem,
                    "metric_name": r.metric_name,
                    "search_ran": r.search_ran,
                    "was_tuned": r.was_tuned,
                    "worker_seconds": r.worker_seconds,
                    "queue_seconds": r.queue_seconds,
                }
                for r in sides
            ]
            row = dict(
                revision_id=revision_id,
                patch_hash=rev.patch_hash,
                prior_revision_ids=prior_ids,
                coverage="complete" if len(sides) == expected else "incomplete",
                expected_sides=expected,
                sides=rows,
                diagnosis=diagnosis.to_dict() if diagnosis else None,
            )
            if issue is not None:
                row["issue"] = issue
            if self.protocol.portfolio:
                row["prior_proposal_slots"] = (
                    saved["prior_proposal_slots"]
                    if saved
                    else sorted(state["proposal"])
                )
            if state["seal"] and revision_id not in state["journal"]:
                raise ValueError("DEV journal sealed")
            _immutable(state["journal"], revision_id, row)
            return row

    @classmethod
    def open_readonly(cls, workspace, protocol, *, control_root):
        store = cls.__new__(cls)
        store._configure(workspace, protocol, control_root, readonly=True)
        store._db.read()
        return store

    def checked_receipts(self, role, protocol_hash, revision_id=None):
        if protocol_hash != self.protocol.hash or role not in {
            "calibration",
            "dev",
            "selection",
            "final",
        }:
            raise ValueError("invalid receipt query origin")
        state = self._db.read()
        return self._checked_receipts(state, role, revision_id)

    def _checked_receipts(self, state, role, revision_id=None):
        if revision_id is not None:
            return self._checked(state, role, revision_id)
        return tuple(
            r
            for revision in ("r0", *sorted(state["revisions"]))
            for r in self._checked(state, role, revision)
        )

    def _recorded_receipts(self, state):
        """Check witnessed identities and parent attestations from saved journal records."""
        receipts = {}
        for key, witness in state["witnesses"].items():
            plan = state["plans"][key]
            completion = state["completions"][key]
            raw = witness["receipt"]
            identity = ExperimentIdentity(**raw["identity"])
            binding = self._check_identity(state, identity)
            self._active(state, identity)
            paths = plan["paths"]
            hashes = completion["artifact_sha256"]
            parent = (
                completion.get("parent_timeout") or completion.get("parent_exit")
                if raw.get("result_origin") == "native_parent"
                else None
            )
            result_path, result_hash = (
                (parent["manifest_path"], parent["manifest_sha256"])
                if parent
                else (paths["worker_result_path"], hashes["worker_result_path"])
            )
            if (
                key != identity.hash
                or plan["identity"] != raw["identity"]
                or completion["identity_hash"] != key
                or completion["ticket_generation"] != plan["ticket"]["generation"]
                or completion["worker_invocation_id"] != paths["worker_invocation_id"]
                or completion != witness["completion"]
                or witness["spec_path"] != paths["worker_spec_path"]
                or witness["spec_sha256"] != hashes["worker_spec_path"]
                or raw["result_path"] != result_path
                or raw["result_sha256"] != result_hash
                or raw["worker_log_path"] != paths["worker_log_path"]
                or raw["worker_log_sha256"] != hashes["worker_log_path"]
                or raw["status"] != completion["status"]
                or raw["metric"] != completion["metric"]
                or raw["metric_valid"] != (completion["status"] == "ok")
                or raw["worker_seconds"]
                != math.ceil(completion["worker_elapsed_seconds"])
                or raw["queue_seconds"] != plan["queue_seconds"]
                or raw["problem"] != binding.descriptor.problem
                or raw["metric_name"] != binding.descriptor.metric
                or (raw.get("result_origin") == "native_parent" and parent is None)
            ):
                raise ValueError(
                    "stored worker witness conflicts with its plan or completion"
                )
            fields = raw | {"identity": identity}
            if raw.get("native_trace") is not None:
                fields["native_trace"] = tuple(
                    NativeLineCount(**row) for row in raw["native_trace"]
                )
            receipt = Receipt(**fields)
            receipts.setdefault((identity.role, identity.revision_id), []).append(
                receipt
            )
        return {
            key: tuple(
                sorted(
                    items,
                    key=lambda r: (
                        r.identity.dataset_id,
                        r.identity.seed,
                        r.identity.side,
                    ),
                )
            )
            for key, items in receipts.items()
        }

    def _side_receipts(self, state, role, revision_id, recorded):
        if recorded is None:
            return self._checked(state, role, revision_id)
        return recorded.get((role, revision_id), ())

    def _matrix_ready(self, state, role, revision_id, *, recorded=None):
        receipts = self._side_receipts(state, role, revision_id, recorded)
        actual = {
            (r.identity.dataset_id, r.identity.seed, r.identity.side) for r in receipts
        }
        expected = {
            (b.dataset_id, seed, side)
            for b in self.protocol.datasets
            if b.role == role
            for seed in self.protocol.seeds
            for side in ("stock", "patch")
        }
        if actual - expected or len(actual) != len(receipts):
            raise ValueError(f"foreign or duplicate {role} side for {revision_id}")
        return bool(receipts) and actual == expected

    def matrix_ready(self, role, revision_id):
        return self._matrix_ready(self._db.read(), role, revision_id)

    def _dev_ineligibility(self, state, candidates, *, recorded=None):
        if not candidates or (
            self.protocol.can_confirm
            and not (
                self._eligible_dev_mechanisms(state, recorded=recorded).keys()
                & set(candidates)
            )
        ):
            return self._terminal_dev_issue(state) or (
                "no eligible DEV mechanism under the approved causal scope"
            )
        return None

    def dev_ineligibility(self, candidates):
        return self._dev_ineligibility(self._db.read(), candidates)

    def _confirmation_progress(self, state, frozen, exposed, *, recorded=None):
        if not state["seal"]:
            return "development", None
        candidates = self._selection_ids(state)
        issue = self._dev_ineligibility(state, candidates, recorded=recorded)
        if issue is not None:
            return "completed", issue
        if frozen is not None:
            phase = (
                "completed"
                if exposed
                and self._matrix_ready(
                    state, "final", frozen.revision.revision_id, recorded=recorded
                )
                else "final"
            )
            return phase, None
        if all(
            self._matrix_ready(state, "selection", key, recorded=recorded)
            for key in candidates
        ):
            _, winner = self._selection(state, recorded=recorded)
            if winner is None:
                return "completed", "selection did not yield an eligible revision"
        return "selection", None

    def _proposal_origin(self, state, frozen):
        if frozen is not None:
            proposal, _ = self._proposal_for_revision(
                state, frozen.revision.revision_id
            )
            if proposal.proposal_id != frozen.revision.proposal_id:
                raise ValueError("frozen revision proposal origin changed")
            return proposal.proposal_id, proposal.claim_scope or "undetermined"
        if self.protocol.portfolio is None:
            proposal = state["proposal"].get("proposal", {})
            return proposal.get("proposal_id"), proposal.get(
                "claim_scope"
            ) or "undetermined"
        return None, None

    def study_progress(self):
        """Summarize saved witnesses without reopening data, checkouts or native runtime."""
        state = self._db.read()
        recorded = self._recorded_receipts(state)
        if state["seal"] and state["seal"]["digest"] != self._stored_memory_digest(
            state
        ):
            raise ValueError("sealed DEV journal changed")
        frozen = self._frozen(state, recorded=recorded)
        exposed = self._matching_exposure(state, frozen)
        for (role, revision), rows in recorded.items():
            if role == "final" and (
                exposed is None
                or revision != exposed.revision.revision_id
                or any(row.exposure_token != exposed.exposure_token for row in rows)
            ):
                raise ValueError("stored FINAL witness has no matching exposure")
        phase, reason = self._confirmation_progress(
            state, frozen, exposed, recorded=recorded
        )
        proposal_id, claim_scope = self._proposal_origin(state, frozen)
        if phase == "completed" and frozen is None:
            proposal_id = claim_scope = None
        receipts = {
            role: [
                receipt
                for (recorded_role, _), rows in recorded.items()
                if role == recorded_role
                for receipt in rows
            ]
            for role in ("calibration", "dev", "selection", "final")
        }
        binding = state.get("study_binding")
        return {
            "evidence_scope": "recorded_witnesses",
            "phase": phase,
            "reason": reason,
            "proposal_id": proposal_id,
            "claim_scope": claim_scope,
            "portfolio": self._portfolio_progress(state),
            "controller_sha256": binding["inputs"].get("controller_sha256")
            if binding
            else None,
            "recorded_sides": {role: len(rows) for role, rows in receipts.items()},
            "measured_sides": {
                role: sum(
                    r.status == "ok" and r.metric_valid and r.metric is not None
                    for r in rows
                )
                for role, rows in receipts.items()
            },
            "profile": self.protocol.profile.to_dict()
            | {
                "max_parallel_pairs": binding["inputs"]["max_parallel_pairs"]
                if binding
                else self.protocol.profile.max_parallel_pairs
            },
            "frozen_revision": frozen.revision.revision_id if frozen else None,
            "final_exposed": exposed is not None,
        }

    def _verification_matrix(self, state, role, stage, revision_id, revisions):
        from .analysis import (
            assess_batch,
            measurement_issue,
            paired_effect,
            primary_native_execution_observed,
        )

        protocol = self.protocol
        receipts = self._checked(state, role, revision_id)
        sides = ("stock",) if stage == "profile_development" else ("stock", "patch")
        checked = {
            (r.identity.dataset_id, r.identity.seed, r.identity.side): r
            for r in receipts
        }
        planned = {
            (origin["dataset_id"], origin["seed"], origin["side"])
            for plan in state["plans"].values()
            if (origin := plan["identity"])["stage"] == stage
            and origin["revision_id"] == revision_id
        }

        def side_result(receipt, key, stock):
            if receipt is None:
                return {"issue": "unverified_attempt" if key in planned else "missing"}
            return {
                "identity_hash": receipt.identity.hash,
                "receipt_hash": receipt.hash,
                "attempt": receipt.identity.attempt,
                "status": receipt.status,
                "failure_kind": receipt.failure_kind,
                "metric": receipt.metric,
                "metric_valid": receipt.metric_valid,
                "search_ran": receipt.search_ran,
                "was_tuned": receipt.was_tuned,
                "worker_seconds": receipt.worker_seconds,
                "worker_elapsed_seconds": state["witnesses"][receipt.identity.hash][
                    "completion"
                ]["worker_elapsed_seconds"],
                "queue_seconds": receipt.queue_seconds,
                "result_path": str(receipt.result_path),
                "result_origin": receipt.result_origin or "worker",
                "result_sha256": receipt.result_sha256,
                "worker_log_path": str(receipt.worker_log_path),
                "worker_log_sha256": receipt.worker_log_sha256,
                "native_lines_observed": [
                    count.to_dict()
                    for count in receipt.native_trace or ()
                    if count.hits
                ],
                "native_target_lines": len(receipt.native_trace or ()),
                "spec_sha256": state["witnesses"][receipt.identity.hash]["spec_sha256"],
                "issue": measurement_issue(protocol, receipt, matched_stock=stock),
                "native_execution": (
                    "unavailable"
                    if not receipt.native_trace
                    else "observed"
                    if any(row.hits for row in receipt.native_trace)
                    else "not_observed"
                ),
            }

        datasets, families = [], {}
        for binding in protocol.datasets:
            if binding.role != role:
                continue
            descriptor = binding.descriptor
            family = families.setdefault(
                (descriptor.problem, descriptor.metric),
                dict(
                    problem=descriptor.problem,
                    metric=descriptor.metric,
                    groups=set(),
                    datasets=0,
                    valid=0,
                    invalid=0,
                    missing=0,
                    losses_exceeded=0,
                ),
            )
            family["groups"].add(binding.group_id)
            family["datasets"] += 1
            cases = []
            for seed in protocol.seeds:
                keys = {side: (binding.dataset_id, seed, side) for side in sides}
                stock = checked.get(keys["stock"])
                row = {
                    side: side_result(checked.get(key), key, stock)
                    for side, key in keys.items()
                }
                missing = any(key not in checked for key in keys.values())
                issue = any(side["issue"] for side in row.values())
                status = "missing" if missing else "invalid" if issue else "valid"
                family[status] += 1
                case = {"seed": seed, "state": status, **row}
                if len(sides) == 2 and status == "valid":
                    delta, limit, loss = paired_effect(
                        protocol,
                        binding,
                        row["stock"]["metric"],
                        row["patch"]["metric"],
                    )
                    case.update(
                        oriented_delta=delta, loss_limit=limit, loss_exceeded=loss
                    )
                    family["losses_exceeded"] += int(loss)
                cases.append(case)
            datasets.append(
                {
                    "dataset_id": binding.dataset_id,
                    "group_id": binding.group_id,
                    "source_id": binding.source_id,
                    "task_id": descriptor.task_id,
                    "purpose": binding.purpose,
                    "problem": descriptor.problem,
                    "metric": descriptor.metric,
                    "higher_is_better": descriptor.higher_is_better,
                    "split_digest": binding.split_digest,
                    "manifest_sha256": binding.manifest_sha256,
                    "seeds": cases,
                }
            )
        for family in families.values():
            family["independent_groups"] = len(family.pop("groups"))
        observations = self._pairs(receipts) if len(sides) == 2 else ()
        return {
            "stage": stage,
            "revision_id": revision_id,
            "revision": revisions.get(revision_id),
            "datasets": datasets,
            "families": list(families.values()),
            "assessment": assess_batch(protocol, observations).to_dict()
            if len(sides) == 2
            else None,
            "primary_native_execution_observed": primary_native_execution_observed(
                protocol, observations
            ),
            "verified_worker_seconds": sum(
                receipt.worker_seconds for receipt in receipts
            ),
        }

    def verification_report(self):
        """Reopen evidence for the approved roster. FINAL stays closed until exposure."""
        from .analysis import calibrate_null, confirm_revision

        state = self._db.read()
        protocol = self.protocol
        revisions = {}
        for key in state["revisions"]:
            revision = self._registered(state, key)
            self._check_checkout(revision)
            revisions[key] = {
                "revision_hash": revision.hash,
                "proposal_id": revision.proposal_id,
                "patch_hash": revision.patch_hash,
                "checkout_hash": revision.checkout_hash,
                "patch_edits": [vars(edit) for edit in revision.candidate.edits],
            }

        exposed = self._exposed(state)
        frozen = exposed or self._frozen(state)
        proposal_id, claim_scope = self._proposal_origin(state, frozen)
        phase, reason = self._confirmation_progress(state, frozen, exposed)
        slots = [
            ("calibration", "calibration", "r0"),
            ("dev", "profile_development", "r0"),
        ]
        slots.extend(
            (role, role, revision)
            for role, revision_ids in (
                (
                    "dev",
                    sorted(state["revisions"])
                    if protocol.portfolio
                    else STUDY_REVISIONS,
                ),
                (
                    "selection",
                    self._selection_ids(state)
                    if protocol.portfolio
                    else STUDY_REVISIONS,
                ),
            )
            for revision in revision_ids
        )
        if exposed is not None:
            slots.append(("final", "final", exposed.revision.revision_id))
        matrices = [
            self._verification_matrix(state, role, stage, revision, revisions)
            for role, stage, revision in slots
        ]
        try:
            calibration = calibrate_null(
                protocol, self._pairs(self._checked(state, "calibration", "r0"))
            )
        except ValueError:
            calibration = None
        decision = None
        if exposed is not None and phase == "completed":
            final = self._pairs(
                self._checked(state, "final", exposed.revision.revision_id)
            )
            decision = confirm_revision(protocol, exposed, calibration, final).to_dict()
        if phase == "completed" and reason is not None:
            from .protocol import ResearchDecision

            decision = ResearchDecision(
                "not_evaluated",
                protocol.mode,
                protocol.study_id,
                protocol.hash,
                reason=reason,
                work_kind=protocol.work_kind,
            ).to_dict()
        selection = None
        if state["seal"]:
            digest, winner = self._selection(state)
            selection = {"digest": digest, "winner": winner}
        study_inputs = state.get("study_binding", {}).get("inputs", {})
        return {
            "study_id": protocol.study_id,
            "mode": protocol.mode,
            "work_kind": protocol.work_kind,
            "controller_sha256": study_inputs.get("controller_sha256"),
            "bound_max_parallel_pairs": study_inputs.get("max_parallel_pairs"),
            **(
                {"portfolio": self._portfolio_progress(state)}
                if protocol.portfolio
                else {}
            ),
            "proposal_id": proposal_id,
            "claim_scope": claim_scope,
            "dev_causal_check": protocol.plan()["dev_causal_check"]
            | {
                "performed_component_ablation_sides": 0,
            },
            "dev_causal_assessments": {
                key: self._diagnosed_evidence(state, key)[1].to_dict()
                for key, row in state["journal"].items()
                if row["diagnosis"] is not None
            },
            "protocol_hash": protocol.hash,
            "source_hash": protocol.source_hash,
            "environment_hash": protocol.environment_hash,
            "baseline_registry_hash": protocol.baseline_registry_hash,
            "profile_hash": protocol.profile.hash,
            "profile": protocol.profile.to_dict(),
            "observation_policy": protocol.plan()["observation_policy"],
            "policy": protocol.policy.to_dict(),
            "seeds": protocol.seeds,
            "final_exposed": exposed is not None,
            "frozen_mechanism_targets": [
                target.to_dict() for target in (exposed.mechanism_targets or ())
            ]
            if exposed
            else [],
            "final_expected_datasets": sum(
                binding.role == "final" for binding in protocol.datasets
            ),
            "native_trace_scope": "selected changed Python lines in native worker fit/predict and new threads",
            "native_trace_limitations": [
                "unhooked subprocesses",
                "native frames",
                "threads created before tracing",
            ],
            "calibration": calibration.to_dict() if calibration else None,
            "selection": selection,
            "decision": decision,
            "matrices": matrices,
        }

    def checked_proposal_id(self):
        proposal = self.load_proposal()
        return proposal.proposal_id if proposal else None

    def checked_train_profile(self) -> dict:
        return {
            profile.dataset_id: profile.to_dict()
            for profile in self._profiles(self._db.read())
        }

    def checked_dev_baseline_results(self):
        return self.checked_receipts("dev", self.protocol.hash, "r0")

    def _memory_digest(self, state):
        for revision_id in state["journal"]:
            self._checked(state, "dev", revision_id)
        return self._stored_memory_digest(state)

    def _stored_memory_digest(self, state):
        if self.protocol.schema_version >= 2 or self.protocol.portfolio:
            memory = {"proposal": state["proposal"], "journal": state["journal"]}
            if state.get("portfolio_resolution") is not None:
                memory["portfolio_resolution"] = state["portfolio_resolution"]
            return canonical_digest(memory)
        return canonical_digest(state["journal"])

    def dev_memory_digest(self):
        return self._memory_digest(self._db.read())

    def _diagnosed_evidence(self, state, revision_id):
        row = state["journal"].get(revision_id)
        if not row or row["diagnosis"] is None:
            raise ValueError("no admitted diagnosis for revision")
        prior = self._diagnosis_inputs(state, row)
        evidence = self._export(prior, revision_id)
        diagnosis = DevDiagnosis(**row["diagnosis"])
        if evidence.hash != diagnosis.evidence_digest:
            raise ValueError("admitted diagnosis evidence has changed")
        return evidence, diagnosis

    def load_diagnosis(self, revision_id):
        return self._diagnosed_evidence(self._db.read(), revision_id)[1]

    def load_diagnosed_evidence(self, revision_id):
        return self._diagnosed_evidence(self._db.read(), revision_id)[0]

    def seal_dev_memory(self):
        with self._change() as state:
            if state["journal"].keys() != state["revisions"].keys() or (
                not self.protocol.portfolio and not state["revisions"]
            ):
                raise ValueError(
                    "seal requires an outcome for every registered revision"
                )
            if self.protocol.portfolio:
                branches = state.get("branch_stops", {})
                expected = {
                    str(i) for i in range(1, self.protocol.portfolio.proposals + 1)
                }
                if branches.keys() != expected:
                    raise ValueError(
                        "seal requires a terminal outcome for every proposal slot"
                    )
                resolution = {
                    "selection_ids": list(self._rank_dev_candidates(state)),
                    "branch_stops": branches,
                }
                _immutable(state, "portfolio_resolution", resolution)
            digest = self._sealed_inputs(state)
            _immutable(state["seal"], "digest", digest)
            return digest

    def sealed_dev_digest(self):
        state = self._db.read()
        if not state["seal"]:
            return None
        digest = self._sealed_inputs(state)
        if state["seal"]["digest"] != digest:
            raise ValueError("sealed DEV journal changed")
        return digest

    def terminal_dev_issue(self):
        return self._terminal_dev_issue(self._db.read())

    def _terminal_dev_issue(self, state):
        if self.protocol.portfolio is None and any(
            row.get("issue") == "invalid_diagnosis" for row in state["journal"].values()
        ):
            return "invalid_diagnosis"
        return None

    def _selection_ids(self, state):
        if self.protocol.portfolio:
            if not state["seal"]:
                return ()
            return tuple(state["portfolio_resolution"]["selection_ids"])
        if self._terminal_dev_issue(state):
            return ()
        return tuple(sorted(state["revisions"]))

    def selection_revision_ids(self):
        if self.sealed_dev_digest() is None:
            raise ValueError("selection requires sealed DEV journal")
        return self._selection_ids(self._db.read())

    def _rank_dev_candidates(self, state):
        from .analysis import rank_revisions

        complete = [
            key
            for key, row in state["journal"].items()
            if row["coverage"] == "complete" and "issue" not in row
        ]
        pairs = [
            pair
            for key in complete
            for pair in self._pairs(self._checked(state, "dev", key))
        ]
        eligible = (
            self._eligible_dev_mechanisms(state) if self.protocol.can_confirm else None
        )
        ranked = rank_revisions(
            self.protocol, pairs, role="dev", eligible_revisions=eligible
        )
        return ranked[: self.protocol.portfolio.selection]

    def _sealed_inputs(self, state):
        self._profiles(state)
        self._checked(state, "dev", "r0")
        for revision_id, row in state["journal"].items():
            if row["diagnosis"] is not None:
                self._diagnosed_evidence(state, revision_id)
        return self._memory_digest(state)

    def _eligible_dev_mechanisms(self, state, *, recorded=None):
        from .analysis import assess_batch, primary_native_execution_observed

        eligible = {}
        for key, row in state["journal"].items():
            proposal, _ = self._proposal_for_revision(state, key)
            if proposal.claim_scope != "whole_revision" or row["diagnosis"] is None:
                continue
            if recorded is None:
                evidence, diagnosis = self._diagnosed_evidence(state, key)
                observations = evidence.observations
            else:
                diagnosis = DevDiagnosis(**row["diagnosis"])
                observations = self._pairs(recorded.get(("dev", key), ()))
            targets = diagnosis.mechanism_targets
            if (
                diagnosis.causal_check == "whole_revision"
                and targets
                and assess_batch(self.protocol, observations).signal != "invalid"
                and primary_native_execution_observed(
                    self.protocol, observations, targets=targets
                )
            ):
                eligible[key] = targets
        return eligible

    def eligible_dev_mechanisms(self):
        state = self._db.read()
        if not state["seal"] or state["seal"]["digest"] != self._sealed_inputs(state):
            raise ValueError("causal eligibility requires sealed DEV evidence")
        return self._eligible_dev_mechanisms(state)

    def _selection(self, state, *, recorded=None):
        from .analysis import select_revision

        seal_digest = (
            (
                self._sealed_inputs(state)
                if recorded is None
                else self._stored_memory_digest(state)
            )
            if state["seal"]
            else None
        )
        if not state["seal"] or state["seal"]["digest"] != seal_digest:
            raise ValueError("selection requires sealed DEV journal")
        rows = {}
        pairs = []
        represented = set()
        scientific = self.protocol.can_confirm and self.protocol.schema_version >= 2
        eligible = (
            self._eligible_dev_mechanisms(state, recorded=recorded)
            if scientific
            else None
        )
        candidates = self._selection_ids(state)
        for key in candidates:
            receipts = self._side_receipts(state, "selection", key, recorded)
            checked_pairs = self._pairs(receipts)
            if checked_pairs:
                pairs.extend(checked_pairs)
                represented.add(key)
            rows[key] = [
                {
                    "receipt_hash": r.hash,
                    "spec_sha256": state["witnesses"][r.identity.hash]["spec_sha256"],
                }
                for r in receipts
            ]
        digest = canonical_digest(
            {"protocol_hash": self.protocol.hash, "revisions": rows}
        )
        # The selector validates each submitted matrix. A registered revision
        # with no complete pair has no row through which it could be validated.
        winner = (
            select_revision(self.protocol, pairs, eligible_revisions=eligible)
            if represented == rows.keys()
            and (
                self.protocol.portfolio
                or not scientific
                or represented == set(STUDY_REVISIONS)
            )
            else None
        )
        return digest, winner

    def selection_result(self):
        return self._selection(self._db.read())

    def selection_digest(self):
        digest, _ = self.selection_result()
        return digest

    def _frozen(self, state, *, recorded=None):
        raw = state["frozen"].get("revision")
        if raw is None:
            return None
        revision = self._registered(state, raw["revision_id"])
        if recorded is None:
            self._check_checkout(revision)
        selection_digest, winner = self._selection(state, recorded=recorded)
        if (
            raw["revision_hash"] != revision.hash
            or raw["revision_id"] != winner
            or raw["selection_digest"] != selection_digest
            or raw["dev_journal_digest"] != state["seal"]["digest"]
        ):
            raise ValueError("frozen revision proof conflict")
        return FrozenRevision(
            revision,
            raw["dev_journal_digest"],
            raw["selection_digest"],
            raw["exposure_token"],
            mechanism_targets=(
                self._eligible_dev_mechanisms(state, recorded=recorded).get(
                    revision.revision_id
                )
                if self.protocol.schema_version >= 2 and self.protocol.can_confirm
                else None
            ),
        )

    def freeze(self, revision_id, selection_digest):
        with self._change() as state:
            revision = self._registered(state, revision_id)
            self._check_checkout(revision)
            checked_digest, winner = self._selection(state)
            if selection_digest != checked_digest:
                raise ValueError("selection digest conflicts with checked rows")
            if winner != revision_id:
                raise ValueError(
                    "revision did not win selection across all registered revisions"
                )
            prior = state["frozen"].get("revision")
            payload = dict(
                revision_id=revision_id,
                revision_hash=revision.hash,
                selection_digest=selection_digest,
                dev_journal_digest=state["seal"]["digest"],
                exposure_token=prior["exposure_token"] if prior else uuid.uuid4().hex,
            )
            _immutable(state["frozen"], "revision", payload)
            return self._frozen(state)

    def load_frozen(self):
        return self._frozen(self._db.read())

    @staticmethod
    def _lineage(binding):
        descriptor = binding.descriptor
        keys = [
            ("dataset", binding.dataset_id),
            ("group", binding.group_id),
            ("source", binding.source_id),
            ("task", descriptor.task_id),
        ]
        if descriptor.openml_data:
            keys.append(("openml_data", descriptor.openml_data))
        if descriptor.openml_task:
            keys.append(("openml_task", descriptor.openml_task))
        if descriptor.data_sha256:
            keys.append(("data_sha256", descriptor.data_sha256))
        if descriptor.ts_dataset:
            keys.append(("ts_source", [descriptor.source, descriptor.ts_dataset]))
        return [canonical_digest({"kind": k, "id": v}) for k, v in keys]

    @staticmethod
    def _overlaps_claim(wanted, *, pinned, prior):
        # Earlier registry records contain no indication whether their underlying
        # native descriptor was checksum-pinned. Renamed pins cannot be cleared
        # against such history from mutable dataset IDs alone.
        if pinned and any("data_sha256" not in row for row in prior["datasets"]):
            raise ValueError("historical FINAL exposure lacks checksum provenance")
        return any(wanted.intersection(row["lineage"]) for row in prior["datasets"])

    def _check_prior_exposures(self, binding):
        registry = self._registry()
        if registry.absent():
            return
        wanted = set(self._lineage(binding))
        for record in registry.read().values():
            if (
                binding.role == "final"
                and record["workspace"] == str(self.workspace)
                and record["protocol_hash"] == self.protocol.hash
            ):
                continue
            if self._overlaps_claim(
                wanted, pinned=bool(binding.descriptor.data_sha256), prior=record
            ):
                raise ValueError("binding aliases an exposed FINAL lineage")

    def check_lineage(self):
        """Read-only preflight before profiling/loading data or calling models."""
        for binding in self.protocol.datasets:
            self._check_prior_exposures(binding)

    def _exposure_record(self, frozen):
        bindings = [b for b in self.protocol.datasets if b.role == "final"]
        if not bindings:
            raise ValueError("no FINAL lineage to expose")
        return dict(
            workspace=str(self.workspace),
            study_id=self.protocol.study_id,
            protocol_hash=self.protocol.hash,
            policy_hash=self.protocol.policy.hash,
            revision_id=frozen.revision.revision_id,
            frozen_hash=frozen.hash,
            exposure_token=frozen.exposure_token,
            datasets=[
                {
                    "dataset_id": b.dataset_id,
                    "group_id": b.group_id,
                    "source_id": b.source_id,
                    "manifest_sha256": b.manifest_sha256,
                    "data_sha256": b.descriptor.data_sha256 or None,
                    "split_digest": b.split_digest,
                    "lineage": self._lineage(b),
                }
                for b in bindings
            ],
        )

    def _registry(self):
        return _Journal(
            self.control_root,
            "research-final-exposure",
            canonical_digest({"schema": 1, "control_root": str(self.control_root)}),
        )

    def _exposed(self, state):
        return self._matching_exposure(state, self._frozen(state))

    def _matching_exposure(self, state, frozen):
        if frozen is None:
            return None
        registry = self._registry()
        if registry.absent() and not state["exposure"]:
            return None
        records = registry.read()
        actual = records.get(frozen.exposure_token)
        if actual is None:
            if state["exposure"]:
                raise ValueError("lost shared exposure record")
            return None
        if actual != self._exposure_record(frozen):
            raise ValueError("shared exposure identity conflict")
        if not state["exposure"]:
            # The global reservation survived but its local acknowledgment did
            # not. reserve_final replays that exact record before any FINAL plan.
            return None
        if state["exposure"].get("frozen_hash") != frozen.hash:
            raise ValueError("local exposure acknowledgement conflict")
        return frozen

    def load_exposed(self):
        return self._exposed(self._db.read())

    def reserve_final(self, frozen) -> str:
        # Always acquire workspace then dedicated exposure lock. The coordinator
        # may already own controller.lock for its entire lifetime.
        with self._change() as state:
            checked = self._frozen(state)
            if checked is None or checked != frozen:
                raise ValueError("FINAL exposure differs from checked frozen revision")
            for b in self.protocol.datasets:
                if b.role == "final":
                    prepare_data_contract(self.protocol, b, validate_fold=False)
            record = self._exposure_record(checked)
            wanted = {key for b in record["datasets"] for key in b["lineage"]}
            registry = self._registry()
            if state["exposure"]:
                self._exposed(state)
            with registry.transaction(initial={}) as records:
                for token, prior in records.items():
                    if token == checked.exposure_token:
                        continue
                    if self._overlaps_claim(
                        wanted,
                        pinned=any(row["data_sha256"] for row in record["datasets"]),
                        prior=prior,
                    ):
                        raise ValueError(
                            "FINAL lineage exposed by another frozen study"
                        )
                _immutable(records, checked.exposure_token, record)
            # A crash here leaves the shared entry authoritative and replayable.
            _immutable(state["exposure"], "frozen_hash", checked.hash)
            return checked.exposure_token


def export_dev_evidence(store, protocol, *, revision_id=None, proposal_id=None):
    if store.protocol.hash != protocol.hash:
        raise ValueError("DEV export protocol mismatch")
    return store._export(store._db.read(), revision_id, proposal_id=proposal_id)
