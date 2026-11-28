"""Frozen research-domain contracts and strict, content-addressed protocol loading.

These records describe evidence; constructing a record does not authenticate it.
EvidenceStore and the coordinator own physical receipt checks and scientific gates.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field as dataclass_field, fields, is_dataclass
from pathlib import Path

from fedotllm.agents.evolve.evaluation.quality_registry import QualityDataset

ROLES = frozenset({"calibration", "dev", "selection", "final"})
MODEL = "z-ai/glm-5.3-flash"
STUDY_REVISIONS = ("r1", "r2")
ARTIFACT_ONLY_OBSERVATIONS = "artifact-only-v1"


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _string(value, name):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")


def _optional_text(value, name):
    if value is not None:
        _text(value, name)


def _sequence(value, name):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple sequence")
    return tuple(value)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value, name, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")


def _digest(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA256 hash")


def _choice(value, allowed, name):
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"invalid {name}: {value!r}")


def _plain(value):
    if is_dataclass(value):
        return {
            field.name: _plain(getattr(value, field.name))
            for field in fields(value)
            if field.name != "origin_path"
            and not (
                field.metadata.get("omit_none") and getattr(value, field.name) is None
            )
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def canonical_digest(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class _Record:
    def to_dict(self) -> dict:
        return _plain(self)

    @property
    def hash(self) -> str:
        return canonical_digest(self.to_dict())


@dataclass(frozen=True)
class BudgetAmount(_Record):
    requests: int = 0
    sides: int = 0
    usd_micros: int = 0
    worker_seconds: int = 0

    def __post_init__(self):
        for field in fields(self):
            _integer(getattr(self, field.name), field.name)


@dataclass(frozen=True)
class ProviderAttemptLimits(_Record):
    max_output_tokens: int
    max_cost_usd_micros: int

    def __post_init__(self):
        _integer(self.max_output_tokens, "max_output_tokens", 1)
        _integer(self.max_cost_usd_micros, "max_cost_usd_micros", 1)


@dataclass(frozen=True)
class BudgetLimits(_Record):
    total: BudgetAmount
    reserved_final: BudgetAmount
    provider_attempt: ProviderAttemptLimits | None = None

    def __post_init__(self):
        if self.provider_attempt is not None and not isinstance(
            self.provider_attempt, ProviderAttemptLimits
        ):
            raise ValueError("provider_attempt requires ProviderAttemptLimits")
        if not isinstance(self.total, BudgetAmount) or not isinstance(
            self.reserved_final, BudgetAmount
        ):
            raise ValueError("budget limits require BudgetAmount")
        for field in fields(self.total):
            if getattr(self.reserved_final, field.name) > getattr(
                self.total, field.name
            ):
                raise ValueError(f"reserved_final.{field.name} exceeds total")


@dataclass(frozen=True)
class DiscoveryProtocol(_Record):
    """Dataset-free ownership and provider budget for preliminary discovery."""

    study_id: str
    source_hash: str
    environment_hash: str
    model_config_hash: str
    controller_hash: str
    limits: BudgetLimits
    binding: dict

    def __post_init__(self):
        _text(self.study_id, "discovery id")
        for name in (
            "source_hash",
            "environment_hash",
            "model_config_hash",
            "controller_hash",
        ):
            _digest(getattr(self, name), name)
        if not isinstance(self.limits, BudgetLimits) or not isinstance(
            self.binding, dict
        ):
            raise ValueError("discovery limits and binding required")
        if (
            self.limits.reserved_final != BudgetAmount()
            or self.limits.total.sides
            or self.limits.total.worker_seconds
        ):
            raise ValueError("discovery cannot fund ML workers or FINAL")
        if self.limits.provider_attempt is None:
            raise ValueError("explicit discovery provider attempt cap required")
        canonical_digest(self.binding)


@dataclass(frozen=True)
class GuardPolicy(_Record):
    problem: str
    metric: str
    max_loss: float

    def __post_init__(self):
        _choice(
            self.problem,
            {"classification", "regression", "ts_forecasting"},
            "guard problem",
        )
        _text(self.metric, "guard metric")
        _number(self.max_loss, "guard max_loss")


@dataclass(frozen=True)
class AnalysisPolicy(_Record):
    version: str
    gain_margin: float
    equivalence_margin: float
    max_pair_loss: float
    family_alpha: float
    M: int
    tol: float
    guards: tuple[GuardPolicy, ...] = ()

    def __post_init__(self):
        _choice(self.version, {"group-sign-v1"}, "analysis policy")
        _integer(self.M, "M", 1)
        for name in (
            "gain_margin",
            "equivalence_margin",
            "max_pair_loss",
            "family_alpha",
            "tol",
        ):
            _number(getattr(self, name), name)
        if not 0 < self.equivalence_margin <= self.gain_margin:
            raise ValueError("require 0 < equivalence_margin <= gain_margin")
        if self.family_alpha != 0.05:
            raise ValueError("family_alpha must be 0.05 in v1")
        guards = _sequence(self.guards, "guards")
        if any(not isinstance(item, GuardPolicy) for item in guards):
            raise ValueError("guards must contain GuardPolicy")
        if len({(item.problem, item.metric) for item in guards}) != len(guards):
            raise ValueError("duplicate guard policy")
        object.__setattr__(self, "guards", guards)

    @property
    def test_alpha(self) -> float:
        return self.family_alpha / (4 * self.M)


@dataclass(frozen=True)
class RunProfile(_Record):
    api: str
    preset: str
    with_tuning: bool
    fedot_search_budget_seconds: int
    timeout_seconds: int
    watchdog_seconds: int
    n_jobs_per_job: int
    max_parallel_pairs: int
    require_search_ran: bool
    final_fit_reserve_seconds: int | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )
    native_policy: str | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )
    cpu_capacity: int | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )

    def __post_init__(self):
        _choice(self.api, {"fedot"}, "profile api")
        _choice(self.preset, {"best_quality"}, "profile preset")
        for name in ("with_tuning", "require_search_ran"):
            _boolean(getattr(self, name), name)
        for name in (
            "fedot_search_budget_seconds",
            "timeout_seconds",
            "watchdog_seconds",
            "n_jobs_per_job",
            "max_parallel_pairs",
        ):
            _integer(getattr(self, name), name, 1)
        if self.cpu_capacity is None:
            if self.n_jobs_per_job != 4 or self.max_parallel_pairs > 7:
                raise ValueError(
                    "legacy profile requires 4 CPU per side and at most 7 pairs"
                )
        else:
            _integer(self.cpu_capacity, "CPU capacity", 1)
            if (
                not self.n_jobs_per_job * self.max_parallel_pairs
                <= self.cpu_capacity
                <= 32
            ):
                raise ValueError(
                    "declared CPU capacity must cover the assigned CPU and be at most 32"
                )
        if self.native_policy is not None:
            _choice(self.native_policy, {"registered", "upstream"}, "native policy")
        if self.native_policy == "upstream" and self.final_fit_reserve_seconds != 0:
            raise ValueError("upstream profile requires zero final fit reserve")
        if self.final_fit_reserve_seconds is not None:
            _integer(self.final_fit_reserve_seconds, "final_fit_reserve_seconds")
            if self.final_fit_reserve_seconds >= self.fedot_search_budget_seconds:
                raise ValueError(
                    "profile final fit reserve must be below the search budget"
                )
        if (
            not self.fedot_search_budget_seconds
            < self.timeout_seconds
            <= self.watchdog_seconds
        ):
            raise ValueError("profile time budgets are inconsistent")

    @property
    def is_research(self) -> bool:
        return (
            self.with_tuning
            and self.require_search_ran
            and (
                self.final_fit_reserve_seconds is not None
                or (
                    self.n_jobs_per_job == 4
                    and self.fedot_search_budget_seconds == 4500
                    and self.timeout_seconds == 5400
                    and self.watchdog_seconds == 10800
                )
            )
        )

    @property
    def is_smoke(self) -> bool:
        return (
            not self.with_tuning
            and not self.require_search_ran
            and self.n_jobs_per_job == 4
            and self.max_parallel_pairs <= 7
            and self.final_fit_reserve_seconds in (None, 0)
            and self.native_policy in (None, "registered")
            and self.fedot_search_budget_seconds == 150
            and self.timeout_seconds == 180
            and self.watchdog_seconds == 600
        )


def _absolute_path(value, name):
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be an absolute canonical path")
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError(f"{name} must not contain a symlink")
    return path


def _validate_descriptor(descriptor):
    from fedotllm.agents.evolve.evaluation.smoke_data import SMOKE_IDENTITY

    if not isinstance(descriptor, QualityDataset):
        raise ValueError("descriptor must be QualityDataset")
    for name in (
        "task_id",
        "source",
        "name",
        "problem",
        "metric",
        "why_full",
        "delta_mode",
    ):
        _text(getattr(descriptor, name), f"descriptor.{name}")
    for name in ("openml_task", "openml_data", "fold", "repeat", "forecast_horizon"):
        _integer(getattr(descriptor, name), f"descriptor.{name}")
    _choice(
        descriptor.source,
        {"openml_task", "fedot_public_ts", "fedot_local_ts", SMOKE_IDENTITY},
        "descriptor source",
    )
    _boolean(descriptor.higher_is_better, "descriptor.higher_is_better")
    _number(descriptor.min_delta, "descriptor.min_delta")
    _choice(
        descriptor.problem,
        {"classification", "regression", "ts_forecasting"},
        "problem",
    )
    _choice(descriptor.delta_mode, {"absolute", "relative"}, "delta_mode")
    if descriptor.fold != 0 or descriptor.repeat != 0:
        raise ValueError("descriptor requires fold=0 repeat=0")
    if type(descriptor.tags) is not tuple or any(
        not isinstance(tag, str) for tag in descriptor.tags
    ):
        raise ValueError("descriptor.tags must be immutable strings")
    for name in ("ts_dataset", "data_path", "target", "data_sha256"):
        if not isinstance(getattr(descriptor, name), str):
            raise ValueError(f"descriptor.{name} must be a string")
    if descriptor.source == "openml_task" and (
        descriptor.openml_task < 1 or descriptor.openml_data < 1
    ):
        raise ValueError("OpenML descriptor requires task and data IDs")
    if descriptor.data_sha256:
        _digest(descriptor.data_sha256, "descriptor.data_sha256")


@dataclass(frozen=True)
class DatasetBinding(_Record):
    dataset_id: str
    group_id: str
    role: str
    purpose: str
    descriptor: QualityDataset
    manifest_path: Path
    manifest_sha256: str
    split_digest: str
    source_id: str
    provenance: str
    previously_exposed: bool

    def __post_init__(self):
        for name in ("dataset_id", "group_id", "source_id", "provenance"):
            _text(getattr(self, name), name)
        _choice(self.role, ROLES, "role")
        _choice(self.purpose, {"primary", "guard"}, "purpose")
        _validate_descriptor(self.descriptor)
        if self.purpose == "primary" and (
            self.descriptor.problem != "classification"
            or self.descriptor.metric != "roc_auc"
            or not self.descriptor.higher_is_better
        ):
            raise ValueError("primary v1 requires classification ROC-AUC")
        object.__setattr__(
            self, "manifest_path", _absolute_path(self.manifest_path, "manifest_path")
        )
        _digest(self.manifest_sha256, "manifest_sha256")
        _digest(self.split_digest, "split_digest")
        _boolean(self.previously_exposed, "previously_exposed")
        if self.role == "final" and self.previously_exposed:
            raise ValueError("FINAL source was previously exposed")


@dataclass(frozen=True)
class PortfolioLimits(_Record):
    proposals: int
    revisions_per_proposal: int
    selection: int

    def __post_init__(self):
        for field in fields(self):
            _integer(getattr(self, field.name), field.name, 1)
        if self.selection > self.dev_comparisons:
            raise ValueError("selection cap exceeds the DEV revision cap")

    @property
    def dev_comparisons(self):
        return self.proposals * self.revisions_per_proposal

    def revisions(self, slot):
        _integer(slot, "proposal slot", 1)
        if slot > self.proposals:
            raise ValueError("proposal slot exceeds the approved portfolio")
        first = (slot - 1) * self.revisions_per_proposal + 1
        return tuple(f"r{i}" for i in range(first, first + self.revisions_per_proposal))


@dataclass(frozen=True)
class StudyProtocol(_Record):
    schema_version: int
    mode: str
    study_id: str
    source_hash: str
    environment_hash: str
    baseline_registry_hash: str
    model: str
    profile: RunProfile
    seeds: tuple[int, ...]
    datasets: tuple[DatasetBinding, ...]
    policy: AnalysisPolicy
    limits: BudgetLimits
    M: int
    origin_path: Path | None = dataclass_field(default=None, compare=False)
    work_kind: str | None = dataclass_field(default=None, metadata={"omit_none": True})
    wall_reserve_seconds: int | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )
    portfolio: PortfolioLimits | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )

    stop_after_dev: bool | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )
    preliminary_hypotheses: AssetReference | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )

    def __post_init__(self):
        if self.stop_after_dev is not None:
            _boolean(self.stop_after_dev, "stop_after_dev")
        if self.preliminary_hypotheses is not None and not isinstance(
            self.preliminary_hypotheses, AssetReference
        ):
            raise ValueError("preliminary_hypotheses requires AssetReference")
        _integer(self.schema_version, "schema_version", 1)
        if self.work_kind is not None:
            _choice(self.work_kind, {"research", "fix"}, "work_kind")
        if self.schema_version not in (1, 2):
            raise ValueError("unsupported protocol schema_version")
        _choice(self.mode, {"research", "engineering"}, "mode")
        _text(self.study_id, "study_id")
        for name in ("source_hash", "environment_hash", "baseline_registry_hash"):
            _digest(getattr(self, name), name)
        _choice(self.model, {MODEL}, "model")
        if not isinstance(self.profile, RunProfile):
            raise ValueError("profile requires RunProfile")
        if not isinstance(self.policy, AnalysisPolicy) or not isinstance(
            self.limits, BudgetLimits
        ):
            raise ValueError("protocol requires policy and limits")
        _integer(self.M, "M", 1)
        if self.mode == "research" and self.policy.gain_margin != 0.01:
            raise ValueError("research v1 requires gain_margin=0.01")
        if self.M != self.policy.M:
            raise ValueError("protocol and policy M disagree")
        if self.portfolio is not None:
            if not isinstance(self.portfolio, PortfolioLimits):
                raise ValueError("portfolio requires PortfolioLimits")
            if self.portfolio.dev_comparisons > self.M:
                raise ValueError(
                    "approved M does not cover planned portfolio comparisons"
                )
        seeds = _sequence(self.seeds, "seeds")
        for seed in seeds:
            _integer(seed, "seed")
            if seed >= 2**32:
                raise ValueError("seed exceeds the native unsigned 32-bit range")
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be nonempty and unique")
        if self.mode == "research" and not self.profile.is_research:
            raise ValueError("research profile must require native search and tuning")
        if not self.profile.is_research and not self.profile.is_smoke:
            raise ValueError(
                "engineering profile must enable search and tuning or use exact native smoke"
            )
        if self.schema_version == 1:
            if any(
                value is not None
                for value in (
                    self.profile.final_fit_reserve_seconds,
                    self.profile.native_policy,
                    self.profile.cpu_capacity,
                    self.wall_reserve_seconds,
                )
            ):
                raise ValueError(
                    "configurable profile requires protocol schema_version=2"
                )
            if seeds != ((42,) if self.profile.is_smoke else (11, 23, 42)):
                raise ValueError("legacy profile requires fixed seeds")
        else:
            if any(
                value is None
                for value in (
                    self.profile.final_fit_reserve_seconds,
                    self.profile.native_policy,
                    self.profile.cpu_capacity,
                )
            ):
                raise ValueError(
                    "v2 profile requires explicit final_fit_reserve_seconds, native_policy and cpu_capacity"
                )
            _integer(self.wall_reserve_seconds, "wall_reserve_seconds")
        if self.profile.is_smoke and seeds != (42,):
            raise ValueError("smoke profile requires the exact seed")
        datasets = _sequence(self.datasets, "datasets")
        if not datasets or any(
            not isinstance(item, DatasetBinding) for item in datasets
        ):
            raise ValueError("datasets must contain DatasetBinding")
        seen = {
            name: {}
            for name in (
                "dataset",
                "group",
                "source",
                "OpenML",
                "task",
                "native_source",
                "checksum",
            )
        }
        from fedotllm.agents.evolve.evaluation.smoke_data import SMOKE_IDENTITY

        for binding in datasets:
            if binding.descriptor.source == SMOKE_IDENTITY and not (
                self.mode == "engineering" and self.profile.is_smoke
            ):
                raise ValueError(
                    "smoke data requires the exact engineering smoke profile"
                )
            identifiers = {
                "dataset": binding.dataset_id,
                "group": binding.group_id,
                "source": binding.source_id,
                "task": binding.descriptor.task_id,
            }
            if binding.descriptor.data_sha256:
                identifiers["checksum"] = binding.descriptor.data_sha256
            if binding.descriptor.source == "openml_task":
                identifiers["OpenML"] = binding.descriptor.openml_data
            elif binding.descriptor.ts_dataset:
                identifiers["native_source"] = (
                    binding.descriptor.source,
                    binding.descriptor.ts_dataset,
                )
            for name, value in identifiers.items():
                previous_role = seen[name].get(value)
                if previous_role is not None and not (
                    self.schema_version == 2
                    and name == "group"
                    and previous_role == binding.role
                ):
                    raise ValueError(f"{name} reused across roles/groups")
                seen[name][value] = binding.role
            if binding.purpose == "guard" and not any(
                (guard.problem, guard.metric)
                == (binding.descriptor.problem, binding.descriptor.metric)
                for guard in self.policy.guards
            ):
                raise ValueError("guard dataset requires explicit metric loss policy")
        if not self.profile.is_smoke and {item.role for item in datasets} != ROLES:
            raise ValueError(
                "protocol requires calibration/dev/selection/final datasets"
            )
        if not self.profile.is_smoke:
            if {item.role for item in datasets if item.purpose == "primary"} != ROLES:
                raise ValueError(
                    "primary classification roster must cover all required roles"
                )
            for guard in self.policy.guards:
                guard_roles = {
                    item.role
                    for item in datasets
                    if item.purpose == "guard"
                    and (item.descriptor.problem, item.descriptor.metric)
                    == (guard.problem, guard.metric)
                }
                if guard_roles != ROLES:
                    raise ValueError("guard roster must cover all required roles")
        if self.profile.is_smoke:
            from fedotllm.agents.evolve.evaluation.smoke_data import smoke_registry

            if any(
                item.descriptor not in smoke_registry().datasets for item in datasets
            ):
                raise ValueError("native engineering requires exact smoke descriptors")
        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "datasets", datasets)
        if self.origin_path is not None:
            object.__setattr__(
                self, "origin_path", _absolute_path(self.origin_path, "protocol path")
            )

    def preliminary_for_slot(self, slot):
        asset = self.preliminary_hypotheses
        if asset is None:
            return None
        _integer(slot, "proposal slot", 1)
        if any(p.is_symlink() for p in (asset.path, *asset.path.parents)):
            raise ValueError("preliminary hypothesis asset is redirected")
        raw = asset.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != asset.sha256:
            raise ValueError("preliminary hypothesis hash mismatch")
        payload = json.loads(raw, object_pairs_hook=_unique_object)
        canonical_digest(payload)
        if (
            type(payload) is not dict
            or payload.get("status") != "not_measured"
            or payload.get("source_hash") != self.source_hash
            or type(payload.get("hypotheses")) is not list
            or len(payload["hypotheses"]) != self.portfolio_limits.proposals
            or slot > len(payload["hypotheses"])
        ):
            raise ValueError(
                "preliminary hypotheses differ from the study portfolio or source"
            )
        record = payload["hypotheses"][slot - 1]
        if (
            type(record) is not dict
            or record.get("status") != "not_measured"
            or record.get("source_hash") != self.source_hash
            or type(record.get("hypothesis")) is not dict
        ):
            raise ValueError("invalid preliminary hypothesis")
        context = record["source_context"]
        site = FrozenSourceSite(**context["opened_site"])
        site.related(context["related_sites"])
        if site.source_hash != self.source_hash:
            raise ValueError("preliminary source context mismatch")
        return record

    @property
    def portfolio_limits(self):
        return self.portfolio or PortfolioLimits(
            1, len(STUDY_REVISIONS), len(STUDY_REVISIONS)
        )

    def accepts_revision(self, revision_id):
        if not is_patch_revision_id(revision_id):
            return False
        return int(revision_id[1:]) <= self.portfolio_limits.dev_comparisons

    def _scientific_roster(self):
        # A unanimous sign test is the strongest possible evidence at a given n.
        roles = ("calibration", "dev", "selection", "final")
        groups = {
            role: len(
                {
                    binding.group_id
                    for binding in self.datasets
                    if binding.role == role and binding.purpose == "primary"
                }
            )
            for role in roles
        }
        # For a unanimous sign test p = 1 / 2**n and alpha = 1 / (80 * M).
        minimum = (80 * self.M - 1).bit_length()
        return groups, minimum

    def plan(self, *, max_parallel_pairs=None):
        """Bound native work by physical sides, serial phases and pair slots."""
        parallel = (
            self.profile.max_parallel_pairs
            if max_parallel_pairs is None
            else max_parallel_pairs
        )
        _integer(parallel, "max_parallel_pairs", 1)
        if parallel > self.profile.max_parallel_pairs:
            raise ValueError("scheduler exceeds the approved pair cap")
        counts = Counter(binding.role for binding in self.datasets)
        portfolio = self.portfolio_limits
        matrices = portfolio.dev_comparisons
        # Cases are held by one slot across both sides. Each revision runs as a
        # separate group and cannot share an unused slot with a later revision.
        phases = {
            "calibration": ("calibration", 1, 2),
            "dev_profile": ("dev", 1, 1),
            "dev": ("dev", matrices, 2),
            "selection": ("selection", portfolio.selection, 2),
            "final": ("final", 1, 2),
        }
        cases = {
            stage: len(self.seeds) * counts[role]
            for stage, (role, _, _) in phases.items()
        }
        sides = {
            stage: cases[stage] * runs * sides_per_case
            for stage, (_, runs, sides_per_case) in phases.items()
        }
        waves = {
            stage: ((cases[stage] + parallel - 1) // parallel) * runs * sides_per_case
            for stage, (_, runs, sides_per_case) in phases.items()
        }
        slots = {stage: min(parallel, count) for stage, count in cases.items()}
        total = sum(sides.values())
        worker_wall = sum(waves.values()) * self.profile.timeout_seconds
        watchdog_wall = sum(waves.values()) * self.profile.watchdog_seconds
        reserve = self.wall_reserve_seconds or 0
        partition_sides = {"nonfinal": total - sides["final"], "final": sides["final"]}
        partition_slots = {
            "nonfinal": max(
                count for stage, count in slots.items() if stage != "final"
            ),
            "final": slots["final"],
        }
        watchdog_margin = self.profile.watchdog_seconds - self.profile.timeout_seconds
        worker_budget = {
            partition: count * self.profile.timeout_seconds
            + partition_slots[partition] * watchdog_margin
            for partition, count in partition_sides.items()
        }
        attempt = self.limits.provider_attempt
        provider_request_budget = (
            self.limits.total.requests - self.limits.reserved_final.requests
        )
        provider_usd_micros_budget = (
            self.limits.total.usd_micros - self.limits.reserved_final.usd_micros
        )
        groups, minimum = self._scientific_roster()
        insufficient = [role for role, count in groups.items() if count < minimum]
        comparison_count_covered = self.M >= matrices
        equivalence_possible = self.policy.tol < self.policy.equivalence_margin
        return {
            "study_id": self.study_id,
            "mode": self.mode,
            "work_kind": self.work_kind,
            "protocol_hash": self.hash,
            "profile": self.profile.to_dict(),
            "profile_hash": self.profile.hash,
            "observation_policy": ARTIFACT_ONLY_OBSERVATIONS
            if self.schema_version >= 2
            else "legacy",
            "seeds": self.seeds,
            "comparison_counts": {
                "dev": matrices,
                "selection": portfolio.selection,
                "final": 1,
            },
            "family_comparison_cap": self.M,
            "dev_causal_check": {
                "funded_component_ablation_sides": 0,
                "component_or_undetermined": "ineligible_for_final",
            },
            "primary_groups": groups,
            "minimum_primary_groups": minimum,
            "scientific_feasibility": {
                "ready": (
                    self.can_confirm
                    and self.schema_version >= 2
                    and not insufficient
                    and comparison_count_covered
                    and equivalence_possible
                ),
                "insufficient_primary_roles": insufficient,
                "comparison_count_covered": comparison_count_covered,
                "calibration_equivalence_possible": equivalence_possible,
            },
            "physical_sides": sides,
            "side_waves": waves,
            "simultaneous_sides": slots,
            "side_count": total,
            "target_cpu": parallel * self.profile.n_jobs_per_job,
            "required_worker_budget_seconds": worker_budget,
            "watchdog_worker_budget_seconds": {
                partition: count * self.profile.watchdog_seconds
                for partition, count in partition_sides.items()
            },
            "provider_budget": {
                "minimum_targeted_requests": portfolio.proposals + 2 * matrices,
                "minimum_autonomous_requests": 2 * portfolio.proposals + 2 * matrices,
                "allowed_requests": provider_request_budget,
                "allowed_cost_usd_micros": provider_usd_micros_budget,
                "per_attempt": attempt.to_dict() if attempt else None,
            },
            "worker_wall_seconds": worker_wall,
            "watchdog_wall_seconds": watchdog_wall,
            "wall_reserve_seconds": reserve,
            "planned_wall_seconds": worker_wall + reserve,
            "planned_watchdog_wall_seconds": watchdog_wall + reserve,
            "side_timeout_hours": total * self.profile.timeout_seconds / 3600,
            "side_timeout_cpu_hours": total
            * self.profile.timeout_seconds
            * self.profile.n_jobs_per_job
            / 3600,
            "native_search_hours": total
            * self.profile.fedot_search_budget_seconds
            / 3600,
            "watchdog_worker_hours": total * self.profile.watchdog_seconds / 3600,
            "reserved_final": self.limits.reserved_final.to_dict(),
            "configured_limits": self.limits.total.to_dict(),
        }

    def check_scientific_roster(self, plan=None):
        if self.can_confirm:
            feasibility = (self.plan() if plan is None else plan)[
                "scientific_feasibility"
            ]
            if self.schema_version < 2:
                raise ValueError("scientific launches require an explicit v2 profile")
            if not feasibility["comparison_count_covered"]:
                raise ValueError(
                    "approved M does not cover planned selection comparisons"
                )
            if feasibility["insufficient_primary_roles"]:
                raise ValueError(
                    "insufficient independent primary groups: "
                    + ", ".join(feasibility["insufficient_primary_roles"])
                )
            if not feasibility["calibration_equivalence_possible"]:
                raise ValueError(
                    "approved policy cannot establish calibration equivalence"
                )

    @property
    def can_confirm(self) -> bool:
        return self.mode == "research" and not self.stop_after_dev


def _construct(cls, payload, **overrides):
    if type(payload) is not dict:
        raise ValueError(f"{cls.__name__} must be an object")
    allowed = {field.name for field in fields(cls)} - {"origin_path"}
    unknown = payload.keys() - allowed
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    try:
        return cls(**(payload | overrides))
    except TypeError as error:
        raise ValueError(f"invalid {cls.__name__}: {error}") from error


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_protocol(path: Path | str, *, verify_manifests=True) -> StudyProtocol:
    path = _absolute_path(Path(path).absolute(), "protocol path")
    payload = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
    )
    if type(payload) is not dict:
        raise ValueError("protocol must be an object")
    # Check JSON finiteness recursively, including ignored/unknown content.
    canonical_digest(payload)
    try:
        profile = _construct(RunProfile, payload["profile"])
        policy_payload = payload["policy"]
        if type(policy_payload) is not dict:
            raise ValueError("policy must be an object")
        if "guards" in policy_payload and type(policy_payload["guards"]) is not list:
            raise ValueError("policy.guards must be an array")
        policy = _construct(
            AnalysisPolicy,
            policy_payload,
            M=payload["M"],
            guards=tuple(
                _construct(GuardPolicy, guard)
                for guard in policy_payload.get("guards", ())
            ),
        )
        if "M" in policy_payload:
            _integer(policy_payload["M"], "policy.M", 1)
        if "M" in policy_payload and policy_payload["M"] != payload["M"]:
            raise ValueError("protocol and policy M disagree")
        limits = _construct(
            BudgetLimits,
            payload["limits"],
            **{
                key: _construct(BudgetAmount, payload["limits"][key])
                for key in ("total", "reserved_final")
            },
            provider_attempt=(
                _construct(ProviderAttemptLimits, payload["limits"]["provider_attempt"])
                if payload["limits"].get("provider_attempt") is not None
                else None
            ),
        )
        bindings = []
        if type(payload["datasets"]) is not list or type(payload["seeds"]) is not list:
            raise ValueError("datasets and seeds must be arrays")
        for row in payload["datasets"]:
            if type(row) is not dict:
                raise ValueError("dataset binding must be an object")
            if type(row["descriptor"]) is not dict:
                raise ValueError("dataset descriptor must be an object")
            if (
                "tags" in row["descriptor"]
                and type(row["descriptor"]["tags"]) is not list
            ):
                raise ValueError("descriptor.tags must be an array")
            descriptor = _construct(
                QualityDataset,
                row["descriptor"],
                tags=tuple(row["descriptor"].get("tags", ())),
            )
            binding = _construct(DatasetBinding, row, descriptor=descriptor)
            if verify_manifests:
                actual = hashlib.sha256(binding.manifest_path.read_bytes()).hexdigest()
                if actual != binding.manifest_sha256:
                    raise ValueError(f"manifest hash mismatch: {binding.manifest_path}")
            bindings.append(binding)
        protocol = _construct(
            StudyProtocol,
            payload,
            profile=profile,
            policy=policy,
            limits=limits,
            datasets=tuple(bindings),
            seeds=tuple(payload["seeds"]),
            origin_path=path,
            preliminary_hypotheses=(
                _construct(AssetReference, payload["preliminary_hypotheses"])
                if payload.get("preliminary_hypotheses") is not None
                else None
            ),
            portfolio=(
                _construct(PortfolioLimits, payload["portfolio"])
                if payload.get("portfolio") is not None
                else None
            ),
        )
        if verify_manifests and protocol.preliminary_hypotheses is not None:
            from .agents import PreliminaryHypothesisResponse

            for slot in range(1, protocol.portfolio_limits.proposals + 1):
                record = protocol.preliminary_for_slot(slot)
                PreliminaryHypothesisResponse.model_validate(record["hypothesis"])
        return protocol
    except (KeyError, TypeError) as error:
        raise ValueError(f"invalid protocol structure: {error}") from error


def require_resume_origin(inputs, controller_hash, *, cli=False):
    """Match the recorded release and client origin before opening mutable work."""
    saved_hash = inputs.get("controller_sha256")
    preset = inputs.get("client_preset")
    if saved_hash is None or "client_preset" not in inputs or (preset is None and cli):
        raise ValueError("study lacks its original controller release or preset")
    _digest(saved_hash, "controller release")
    if preset is not None:
        _text(preset, "client preset")
    if saved_hash != controller_hash:
        raise ValueError("controller release differs from the saved study")


@dataclass(frozen=True)
class ExperimentIdentity(_Record):
    kind: str
    study_id: str
    proposal_id: str | None
    revision_id: str | None
    protocol_hash: str
    role: str | None
    dataset_id: str | None
    group_id: str | None
    split_digest: str | None
    seed: int | None
    source_hash: str
    patch_hash: str | None
    checkout_hash: str | None
    environment_hash: str
    profile_hash: str
    fidelity: str
    side: str | None
    stage: str
    attempt: int

    def __post_init__(self):
        _choice(self.kind, {"llm", "fedot", "tests"}, "experiment kind")
        for name in ("study_id", "fidelity", "stage"):
            _text(getattr(self, name), name)
        for name in (
            "protocol_hash",
            "source_hash",
            "environment_hash",
            "profile_hash",
        ):
            _digest(getattr(self, name), name)
        _integer(self.attempt, "attempt", 1)
        for name in ("proposal_id", "revision_id", "dataset_id", "group_id"):
            if getattr(self, name) is not None:
                _text(getattr(self, name), name)
        for name in ("split_digest", "patch_hash", "checkout_hash"):
            if getattr(self, name) is not None:
                _digest(getattr(self, name), name)
        if self.seed is not None:
            _integer(self.seed, "seed")
        if self.role is not None:
            _choice(self.role, ROLES, "role")
        if self.side is not None:
            _choice(self.side, {"stock", "patch"}, "side")
        if self.kind == "fedot":
            for name in (
                "revision_id",
                "role",
                "dataset_id",
                "group_id",
                "split_digest",
                "seed",
                "patch_hash",
                "checkout_hash",
                "side",
            ):
                if getattr(self, name) is None:
                    raise ValueError(f"fedot identity requires {name}")


@dataclass(frozen=True)
class ResearchDecision(_Record):
    status: str
    mode: str
    study_id: str
    protocol_hash: str
    revision_id: str | None = None
    reason: str = ""
    proof_digest: str | None = None
    work_kind: str | None = dataclass_field(default=None, metadata={"omit_none": True})

    def __post_init__(self):
        _choice(
            self.status,
            {
                "not_evaluated",
                "regressed",
                "confirmed",
                "confirmed_fix",
                "no_effect",
                "inconclusive",
            },
            "decision",
        )
        _choice(self.mode, {"research", "engineering"}, "mode")
        if self.work_kind is not None:
            _choice(self.work_kind, {"research", "fix"}, "work_kind")
        if self.status == "confirmed" and self.work_kind == "fix":
            raise ValueError("fix cannot confirm an algorithmic research improvement")
        if self.status == "confirmed_fix" and self.work_kind != "fix":
            raise ValueError("confirmed_fix requires fix work_kind")
        _text(self.study_id, "study_id")
        _digest(self.protocol_hash, "protocol_hash")
        _optional_text(self.revision_id, "revision_id")
        _string(self.reason, "reason")
        if self.proof_digest is not None:
            _digest(self.proof_digest, "proof_digest")
        if self.mode == "engineering" and self.status in {"confirmed", "confirmed_fix"}:
            raise ValueError("engineering cannot confirm scientific quality")


@dataclass(frozen=True)
class AssetReference(_Record):
    name: str
    path: Path
    sha256: str

    def __post_init__(self):
        _text(self.name, "asset name")
        _digest(self.sha256, "asset sha256")
        object.__setattr__(self, "path", _absolute_path(self.path, "asset path"))


@dataclass(frozen=True)
class DataContract(_Record):
    protocol_path: Path
    protocol_hash: str
    binding_id: str
    role: str
    manifest_path: Path
    manifest_sha256: str
    split_digest: str
    descriptor: QualityDataset
    assets: tuple[AssetReference, ...]
    fit_row_ids: tuple[str, ...]
    evaluation_row_ids: tuple[str, ...]
    fit_content_hash: str
    evaluation_content_hash: str

    def __post_init__(self):
        for name in ("protocol_path", "manifest_path"):
            object.__setattr__(self, name, _absolute_path(getattr(self, name), name))
        for name in (
            "protocol_hash",
            "manifest_sha256",
            "split_digest",
            "fit_content_hash",
            "evaluation_content_hash",
        ):
            _digest(getattr(self, name), name)
        _text(self.binding_id, "binding_id")
        _choice(self.role, ROLES, "role")
        _validate_descriptor(self.descriptor)
        _typed_tuple(self, "assets", AssetReference)
        for name in ("fit_row_ids", "evaluation_row_ids"):
            _strings(self, name)
            rows = getattr(self, name)
            if not rows or len(set(rows)) != len(rows):
                raise ValueError(f"{name} must contain unique nonempty row IDs")
        if set(self.fit_row_ids) & set(self.evaluation_row_ids):
            raise ValueError("fit and evaluation row IDs overlap")


def _typed_tuple(record, name, cls):
    values = _sequence(getattr(record, name), name)
    if any(not isinstance(value, cls) for value in values):
        raise ValueError(f"{name} must contain {cls.__name__}")
    object.__setattr__(record, name, values)


def _strings(record, name):
    values = _sequence(getattr(record, name), name)
    for value in values:
        _text(value, name)
    object.__setattr__(record, name, values)


@dataclass(frozen=True)
class FrozenCandidate(_Record):
    """Snapshot after legacy Fixer/apply/test helpers have completed."""

    candidate_id: str
    file_path: str = ""
    old_code: str = ""
    new_code: str = ""
    rationale: str = ""
    hunks: tuple[tuple[str, str], ...] = ()
    edits: tuple = ()
    contract: str = ""
    behavior_probe: str = ""
    proposed_test_edits: tuple = ()

    def __post_init__(self):
        from fedotllm.agents.evolve.types import PatchEdit

        _text(self.candidate_id, "candidate_id")
        for name in (
            "file_path",
            "old_code",
            "new_code",
            "rationale",
            "contract",
            "behavior_probe",
        ):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"candidate.{name} must be a string")
        hunks = tuple(
            _sequence(hunk, "hunk") for hunk in _sequence(self.hunks, "hunks")
        )
        if any(
            len(hunk) != 2 or any(not isinstance(code, str) for code in hunk)
            for hunk in hunks
        ):
            raise ValueError("hunks require old/new code pairs")
        object.__setattr__(self, "hunks", hunks)
        for name in ("edits", "proposed_test_edits"):
            _typed_tuple(self, name, PatchEdit)
            for edit in getattr(self, name):
                for field_name in ("file_path", "old_code", "new_code"):
                    _string(getattr(edit, field_name), f"PatchEdit.{field_name}")


def is_patch_revision_id(value):
    return (
        isinstance(value, str) and re.fullmatch(r"r[1-9][0-9]{0,8}", value) is not None
    )


@dataclass(frozen=True)
class Revision(_Record):
    study_id: str
    proposal_id: str | None
    revision_id: str
    protocol_hash: str
    source_hash: str
    patch_hash: str
    checkout_hash: str
    checkout: Path
    source_checkout: Path
    kind: str
    candidate: FrozenCandidate | None
    # Complete modules actually supplied to the model before this revision.
    opened_files: tuple[str, ...] | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )
    parent_revision_id: str | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )

    def __post_init__(self):
        from fedotllm.agents.evolve.types import PatchCandidate

        _text(self.study_id, "study_id")
        _optional_text(self.proposal_id, "proposal_id")
        for name in ("protocol_hash", "source_hash", "patch_hash", "checkout_hash"):
            _digest(getattr(self, name), name)
        object.__setattr__(self, "checkout", _absolute_path(self.checkout, "checkout"))
        object.__setattr__(
            self,
            "source_checkout",
            _absolute_path(self.source_checkout, "source_checkout"),
        )
        _choice(self.kind, {"stock_control", "patch"}, "revision kind")
        if isinstance(self.candidate, PatchCandidate):
            object.__setattr__(
                self,
                "candidate",
                FrozenCandidate(
                    **{
                        field.name: getattr(self.candidate, field.name)
                        for field in fields(FrozenCandidate)
                    }
                ),
            )
        if self.opened_files is not None:
            _strings(self, "opened_files")
            if (
                self.kind != "patch"
                or len(set(self.opened_files)) != len(self.opened_files)
                or not isinstance(self.candidate, FrozenCandidate)
                or any(
                    edit.file_path not in self.opened_files
                    for edit in self.candidate.edits
                )
            ):
                raise ValueError("candidate targets outside opened source files")
        if self.kind == "stock_control":
            if self.checkout != self.source_checkout:
                raise ValueError("stock_control checkout must equal source_checkout")
            if (
                self.revision_id != "r0"
                or self.candidate is not None
                or self.parent_revision_id is not None
                or self.checkout_hash != self.source_hash
            ):
                raise ValueError(
                    "stock_control requires r0, candidate=None, unchanged source"
                )
        else:
            if not is_patch_revision_id(self.revision_id):
                raise ValueError("invalid applied revision ID")
            if self.parent_revision_id is not None and (
                not is_patch_revision_id(self.parent_revision_id)
                or int(self.parent_revision_id[1:]) >= int(self.revision_id[1:])
            ):
                raise ValueError("invalid parent revision ID")
            _text(self.proposal_id, "proposal_id")
            if (
                not isinstance(self.candidate, FrozenCandidate)
                or not self.candidate.edits
            ):
                raise ValueError("applied revision requires frozen candidate edits")


@dataclass(frozen=True)
class Ticket(_Record):
    ticket_id: str
    identity: ExperimentIdentity
    upper: BudgetAmount
    generation: int = 1
    state: str = "reserved"

    def __post_init__(self):
        _integer(self.generation, "generation", 1)
        _choice(
            self.state, {"reserved", "started", "complete", "unknown"}, "ticket state"
        )
        _text(self.ticket_id, "ticket_id")
        if not isinstance(self.identity, ExperimentIdentity) or not isinstance(
            self.upper, BudgetAmount
        ):
            raise ValueError("ticket requires full identity and upper BudgetAmount")


@dataclass(frozen=True)
class NativeLineTarget(_Record):
    file_path: str
    line: int

    def __post_init__(self):
        _text(self.file_path, "native target file")
        path = Path(self.file_path)
        if (
            path.is_absolute()
            or len(path.parts) < 2
            or path.parts[0] != "fedot"
            or path.suffix != ".py"
            or any(part in {"", ".", ".."} for part in self.file_path.split("/"))
        ):
            raise ValueError("native target requires a relative FEDOT Python file")
        _integer(self.line, "native target line", 1)


@dataclass(frozen=True)
class NativeLineCount(NativeLineTarget):
    hits: int

    def __post_init__(self):
        super().__post_init__()
        _integer(self.hits, "native trace hits")


def _mechanism_targets(record):
    values = record.mechanism_targets
    if values is None:
        return
    targets = tuple(
        _construct(NativeLineTarget, value) if type(value) is dict else value
        for value in _sequence(values, "mechanism_targets")
    )
    if any(type(value) is not NativeLineTarget for value in targets):
        raise ValueError("mechanism_targets must contain native line targets")
    if len(set(targets)) != len(targets):
        raise ValueError("mechanism_targets must be unique")
    object.__setattr__(record, "mechanism_targets", targets)


@dataclass(frozen=True)
class Receipt(_Record):
    identity: ExperimentIdentity
    result_path: Path
    result_sha256: str
    worker_log_path: Path
    worker_log_sha256: str
    metric: float | None
    search_ran: bool
    was_tuned: bool | None
    worker_seconds: int
    queue_seconds: float
    metric_valid: bool
    problem: str
    metric_name: str
    status: str = "ok"
    exposure_token: str | None = None
    native_trace: tuple[NativeLineCount, ...] | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )
    failure_kind: str | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )
    result_origin: str | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )

    def __post_init__(self):
        if (
            not isinstance(self.identity, ExperimentIdentity)
            or self.identity.kind != "fedot"
        ):
            raise ValueError("worker receipt requires FEDOT identity")
        if self.exposure_token is not None:
            if self.identity.role != "final":
                raise ValueError("only FINAL receipts may carry an exposure token")
            _text(self.exposure_token, "exposure_token")
        for name in ("result_path", "worker_log_path"):
            object.__setattr__(self, name, _absolute_path(getattr(self, name), name))
        for name in ("result_sha256", "worker_log_sha256"):
            _digest(getattr(self, name), name)
        if self.metric is not None:
            # Guard metrics can be negative; scientific metric range checks belong to analysis.
            if type(self.metric) not in (int, float) or not math.isfinite(self.metric):
                raise ValueError("metric must be finite or None")
        _boolean(self.metric_valid, "metric_valid")
        _text(self.problem, "problem")
        _text(self.metric_name, "metric_name")
        _boolean(self.search_ran, "search_ran")
        if self.was_tuned is not None or self.status == "ok" or self.metric_valid:
            _boolean(self.was_tuned, "was_tuned")
        _integer(self.worker_seconds, "worker_seconds")
        _number(self.queue_seconds, "queue_seconds")
        _text(self.status, "receipt status")
        _optional_text(self.failure_kind, "receipt failure_kind")
        if self.result_origin is not None:
            _choice(self.result_origin, {"native_parent"}, "result_origin")
            if self.metric is not None or self.metric_valid or self.status == "ok":
                raise ValueError("parent-only terminal evidence cannot attest a metric")
        if self.native_trace is not None:
            _typed_tuple(self, "native_trace", NativeLineCount)


@dataclass(frozen=True)
class PairedObservation(_Record):
    stock: Receipt
    patch: Receipt

    def __post_init__(self):
        if not isinstance(self.stock, Receipt) or not isinstance(self.patch, Receipt):
            raise ValueError("paired observations require receipts")
        if (self.stock.problem, self.stock.metric_name) != (
            self.patch.problem,
            self.patch.metric_name,
        ):
            raise ValueError("paired metric units mismatch")
        if self.stock.identity.side != "stock" or self.patch.identity.side != "patch":
            raise ValueError("paired receipt side mismatch")
        for name in (
            "study_id",
            "proposal_id",
            "revision_id",
            "protocol_hash",
            "role",
            "dataset_id",
            "group_id",
            "split_digest",
            "seed",
            "source_hash",
            "patch_hash",
            "environment_hash",
            "profile_hash",
            "fidelity",
            "stage",
        ):
            if getattr(self.stock.identity, name) != getattr(self.patch.identity, name):
                raise ValueError(f"paired identity mismatch: {name}")


@dataclass(frozen=True)
class TrainProfile(_Record):
    dataset_id: str
    n_train: int
    n_features: int
    n_classes: int = 0
    missing_fraction: float = 0.0
    categorical_features: int = 0
    constant_features: int = 0
    forecast_horizon: int = 0

    def __post_init__(self):
        _text(self.dataset_id, "dataset_id")
        for name in (
            "n_train",
            "n_features",
            "n_classes",
            "categorical_features",
            "constant_features",
            "forecast_horizon",
        ):
            _integer(getattr(self, name), name)
        _number(self.missing_fraction, "missing_fraction")
        if self.missing_fraction > 1:
            raise ValueError("missing_fraction exceeds 1")


@dataclass(frozen=True)
class DevEvidence(_Record):
    study_id: str
    proposal_id: str | None
    protocol_hash: str
    train_profile: tuple[TrainProfile, ...]
    baseline_results: tuple[Receipt, ...]
    active_revision_id: str | None
    observations: tuple[PairedObservation, ...]
    memory_digest: str

    def __post_init__(self):
        _text(self.study_id, "study_id")
        _digest(self.protocol_hash, "protocol_hash")
        _digest(self.memory_digest, "memory_digest")
        _optional_text(self.proposal_id, "proposal_id")
        _optional_text(self.active_revision_id, "active_revision_id")
        if self.active_revision_id is not None and self.proposal_id is None:
            raise ValueError("DEV active revision requires proposal_id")
        _typed_tuple(self, "train_profile", TrainProfile)
        _typed_tuple(self, "baseline_results", Receipt)
        _typed_tuple(self, "observations", PairedObservation)
        receipts = (
            *self.baseline_results,
            *(
                receipt
                for pair in self.observations
                for receipt in (pair.stock, pair.patch)
            ),
        )
        for receipt in receipts:
            identity = receipt.identity
            if (
                identity.role != "dev"
                or identity.study_id != self.study_id
                or identity.protocol_hash != self.protocol_hash
            ):
                raise ValueError("DEV evidence receipt has mismatched origin")
        for receipt in self.baseline_results:
            identity = receipt.identity
            if (
                identity.side != "stock"
                or identity.proposal_id is not None
                or identity.revision_id != "r0"
                or identity.stage != "profile_development"
                or identity.checkout_hash != identity.source_hash
            ):
                raise ValueError(
                    "baseline_results require preproposal r0 stock profiling identity"
                )
        for pair in self.observations:
            if (
                self.proposal_id is None
                or pair.stock.identity.proposal_id != self.proposal_id
            ):
                raise ValueError("DEV observation proposal mismatch")
            if pair.stock.identity.stage != "dev":
                raise ValueError("DEV observation stage mismatch")
        if self.observations and self.active_revision_id is None:
            raise ValueError("DEV observations require active_revision_id")
        if any(
            pair.stock.identity.revision_id != self.active_revision_id
            for pair in self.observations
        ):
            raise ValueError("DEV active revision mismatch")


@dataclass(frozen=True)
class FrozenSourceSite(_Record):
    file_path: str
    line: int
    source_text: str
    source_hash: str

    def __post_init__(self):
        _text(self.file_path, "file_path")
        path = Path(self.file_path)
        if (
            path.is_absolute()
            or len(path.parts) < 2
            or path.parts[0] != "fedot"
            or any(part in {".", ".."} for part in self.file_path.split("/"))
            or path.suffix not in {".py", ".json"}
            or path.as_posix() != self.file_path
        ):
            raise ValueError("invalid opened runtime source path")
        _integer(self.line, "line", 1)
        _text(self.source_text, "source_text")
        _digest(self.source_hash, "source_hash")

    def related(self, values):
        try:
            sites = tuple(
                FrozenSourceSite(**item) if isinstance(item, dict) else item
                for item in _sequence(values, "related_sites")
            )
        except TypeError as exc:
            raise ValueError("invalid related source site") from exc
        paths = {self.file_path}
        for site in sites:
            if (
                not isinstance(site, FrozenSourceSite)
                or site.source_hash != self.source_hash
                or site.file_path in paths
            ):
                raise ValueError("duplicate or mismatched related source site")
            paths.add(site.file_path)
        return sites


@dataclass(frozen=True)
class ResearchProposal(_Record):
    study_id: str
    proposal_id: str
    protocol_hash: str
    source_hash: str
    hypothesis: str
    mechanism: str
    intervention: str
    expected_effect: str
    scope_recommendation: tuple[str, ...]
    falsification: str
    observation: str
    conditions: tuple[str, ...]
    alternative: str
    revision_intents: tuple[str, ...]
    opened_site: FrozenSourceSite
    # None identifies legacy records whose edit scope was a single AST site.
    related_sites: tuple[FrozenSourceSite, ...] | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )

    claim_scope: str | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )

    def __post_init__(self):
        if self.claim_scope is not None:
            _choice(
                self.claim_scope,
                {"whole_revision", "component", "undetermined"},
                "claim_scope",
            )
        if type(self.opened_site) is dict:
            try:
                object.__setattr__(
                    self, "opened_site", FrozenSourceSite(**self.opened_site)
                )
            except TypeError as exc:
                raise ValueError("invalid opened source site") from exc
        if (
            not isinstance(self.opened_site, FrozenSourceSite)
            or self.opened_site.source_hash != self.source_hash
        ):
            raise ValueError("opened site source mismatch")
        if self.related_sites is not None:
            object.__setattr__(
                self, "related_sites", self.opened_site.related(self.related_sites)
            )
        _text(self.observation, "observation")
        _text(self.alternative, "alternative")
        _strings(self, "conditions")
        _strings(self, "revision_intents")
        if not self.conditions or not self.revision_intents:
            raise ValueError("conditions and revision intents required")
        for name in (
            "study_id",
            "proposal_id",
            "hypothesis",
            "mechanism",
            "intervention",
            "expected_effect",
            "falsification",
        ):
            _text(getattr(self, name), name)
        _digest(self.protocol_hash, "protocol_hash")
        _digest(self.source_hash, "source_hash")
        _strings(self, "scope_recommendation")


class InvalidDiagnosis(ValueError):
    """The Verifier response contains unusable diagnosis content."""


@dataclass(frozen=True)
class DevDiagnosis(_Record):
    study_id: str
    proposal_id: str
    protocol_hash: str
    revision_id: str
    evidence_digest: str
    outcome: str
    observations: tuple[str, ...]
    counterevidence: tuple[str, ...]
    next_check: str
    causal_check: str | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )
    causal_reason: str | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )
    mechanism_targets: tuple[NativeLineTarget, ...] | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )

    def __post_init__(self):
        for name in ("study_id", "proposal_id", "revision_id"):
            _text(getattr(self, name), name)
        _digest(self.protocol_hash, "protocol_hash")
        _digest(self.evidence_digest, "evidence_digest")
        try:
            self._validate_content()
        except ValueError as error:
            raise InvalidDiagnosis(str(error)) from error

    def _validate_content(self):
        _text(self.next_check, "next_check")
        _choice(self.outcome, {"support", "refute", "uncertain"}, "diagnosis outcome")
        _strings(self, "observations")
        _strings(self, "counterevidence")
        if any(
            value is not None
            for value in (self.causal_check, self.causal_reason, self.mechanism_targets)
        ):
            _choice(
                self.causal_check,
                {"whole_revision", "ablation_required", "undetermined"},
                "causal_check",
            )
            _text(self.causal_reason, "causal_reason")
            _mechanism_targets(self)
            if self.causal_check == "whole_revision" and not self.mechanism_targets:
                raise ValueError(
                    "whole-revision check requires declared mechanism targets"
                )


@dataclass(frozen=True)
class Assessment(_Record):
    signal: str
    group_deltas: tuple[float, ...] = ()
    gain_pvalue: float | None = None
    harm_pvalue: float | None = None
    equiv_lower_pvalue: float | None = None
    equiv_upper_pvalue: float | None = None
    guards_cleared: bool = False
    reason: str = ""

    def __post_init__(self):
        _choice(
            self.signal,
            {"gain", "harm", "equivalent", "inconclusive", "invalid"},
            "assessment signal",
        )
        object.__setattr__(
            self, "group_deltas", _sequence(self.group_deltas, "group_deltas")
        )
        for value in self.group_deltas:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("group deltas must be finite")
        for name in (
            "gain_pvalue",
            "harm_pvalue",
            "equiv_lower_pvalue",
            "equiv_upper_pvalue",
        ):
            value = getattr(self, name)
            if value is not None:
                _number(value, name)
                if value > 1:
                    raise ValueError("pvalue exceeds 1")
        _boolean(self.guards_cleared, "guards_cleared")
        _string(self.reason, "reason")


@dataclass(frozen=True)
class CalibrationReceipt(_Record):
    study_id: str
    protocol_hash: str
    profile_hash: str
    policy_hash: str
    observations_digest: str
    forward: Assessment
    reverse: Assessment

    def __post_init__(self):
        _text(self.study_id, "study_id")
        for name in (
            "protocol_hash",
            "profile_hash",
            "policy_hash",
            "observations_digest",
        ):
            _digest(getattr(self, name), name)
        if not isinstance(self.forward, Assessment) or not isinstance(
            self.reverse, Assessment
        ):
            raise ValueError("calibration requires directional assessments")


@dataclass(frozen=True)
class FrozenRevision(_Record):
    revision: Revision
    dev_journal_digest: str
    selection_digest: str
    exposure_token: str
    mechanism_targets: tuple[NativeLineTarget, ...] | None = dataclass_field(
        default=None, metadata={"omit_none": True}
    )

    def __post_init__(self):
        if not isinstance(self.revision, Revision) or self.revision.kind != "patch":
            raise ValueError("FINAL requires frozen applied revision")
        _digest(self.dev_journal_digest, "dev_journal_digest")
        _digest(self.selection_digest, "selection_digest")
        _text(self.exposure_token, "exposure_token")
        _mechanism_targets(self)
