"""Protocol boundaries: reject leakage, coercion, mutation, and ambiguous identities."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from fedotllm.agents.evolve.research.protocol import (
    AnalysisPolicy,
    BudgetAmount,
    BudgetLimits,
    ResearchDecision,
    canonical_digest,
    load_protocol,
)


def write_payload(payload, tmp_path):
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(payload))
    return path


def test_load_round_trip_is_immutable_and_preserves_origin(protocol_file):
    protocol = load_protocol(protocol_file)
    assert protocol.origin_path == protocol_file.resolve()
    assert protocol.seeds == (11, 23, 42)
    assert protocol.datasets[0].descriptor.tags == ()
    assert (
        load_protocol(write_payload(protocol.to_dict(), protocol_file.parent))
        == protocol
    )
    with pytest.raises(FrozenInstanceError):
        protocol.study_id = "other"
    with pytest.raises(FrozenInstanceError):
        protocol.datasets[0].descriptor.name = "other"


def test_json_order_does_not_change_hash_but_values_do(protocol_payload, tmp_path):
    first = load_protocol(write_payload(protocol_payload, tmp_path)).hash
    reordered = dict(reversed(list(protocol_payload.items())))
    assert load_protocol(write_payload(reordered, tmp_path)).hash == first
    reordered["study_id"] = "another-study"
    assert load_protocol(write_payload(reordered, tmp_path)).hash != first
    assert (
        canonical_digest({"a": 1})
        == "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862"
    )


def test_work_kind_is_frozen_without_relabeling_legacy_protocols(
    protocol_payload, tmp_path
):
    legacy = load_protocol(write_payload(protocol_payload, tmp_path))
    assert "work_kind" not in legacy.to_dict()
    research = load_protocol(
        write_payload(protocol_payload | {"work_kind": "research"}, tmp_path)
    )
    fix = load_protocol(
        write_payload(protocol_payload | {"work_kind": "fix"}, tmp_path)
    )
    assert len({legacy.hash, research.hash, fix.hash}) == 3
    assert research.plan()["work_kind"] == "research"
    assert fix.plan()["work_kind"] == "fix"
    with pytest.raises(ValueError, match="work_kind"):
        load_protocol(
            write_payload(protocol_payload | {"work_kind": "reproduction"}, tmp_path)
        )


def test_same_source_cannot_hide_behind_another_role(protocol_payload, tmp_path):
    protocol_payload["datasets"][-1]["group_id"] = protocol_payload["datasets"][0][
        "group_id"
    ]
    with pytest.raises(ValueError, match="group.*roles"):
        load_protocol(write_payload(protocol_payload, tmp_path))


@pytest.mark.parametrize("key", ["source_id", "dataset_id"])
def test_dataset_alias_cannot_cross_roles(protocol_payload, tmp_path, key):
    protocol_payload["datasets"][-1][key] = protocol_payload["datasets"][0][key]
    with pytest.raises(ValueError):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_openml_data_alias_is_not_an_independent_task(protocol_payload, tmp_path):
    protocol_payload["datasets"][-1]["descriptor"]["openml_data"] = 1000
    with pytest.raises(ValueError, match="OpenML"):
        load_protocol(write_payload(protocol_payload, tmp_path))


@pytest.mark.parametrize(
    "location,key,value",
    [
        ("root", "schema_version", True),
        ("root", "M", 0),
        ("root", "M", True),
        ("root", "seeds", []),
        ("root", "seeds", [11, 11, 42]),
        ("root", "seeds", [True, 23, 42]),
        ("root", "seeds", [11, 23]),
        ("policy", "gain_margin", float("nan")),
        ("policy", "max_pair_loss", float("inf")),
        ("policy", "equivalence_margin", 0),
        ("policy", "equivalence_margin", 0.02),
        ("policy", "max_pair_loss", -0.001),
        ("policy", "family_alpha", 0.1),
        ("profile", "n_jobs_per_job", True),
        ("profile", "timeout_seconds", 5400.0),
        ("root", "source_hash", "wrong"),
        ("root", "model", "fallback-model"),
        ("root", "unknown", 1),
        ("policy", "unknown", 1),
        ("profile", "unknown", 1),
    ],
)
def test_rejects_invalid_protocol_literals(
    protocol_payload, tmp_path, location, key, value
):
    target = protocol_payload if location == "root" else protocol_payload[location]
    target[key] = value
    with pytest.raises(ValueError):
        load_protocol(write_payload(protocol_payload, tmp_path))


@pytest.mark.parametrize(
    "key,value", [("sides", -1), ("sides", 201), ("requests", True)]
)
def test_final_reserve_is_nonnegative_and_within_total(
    protocol_payload, tmp_path, key, value
):
    protocol_payload["limits"]["reserved_final"][key] = value
    with pytest.raises(ValueError):
        load_protocol(write_payload(protocol_payload, tmp_path))


@pytest.mark.parametrize("key", ["policy", "limits"])
def test_policy_and_budget_are_mandatory(protocol_payload, tmp_path, key):
    del protocol_payload[key]
    with pytest.raises(ValueError):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_research_requires_fixed_profile(protocol_payload, tmp_path):
    protocol_payload["mode"] = "research"
    protocol_payload["profile"]["with_tuning"] = False
    with pytest.raises(ValueError, match="profile"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_research_accepts_at_most_seven_parallel_pairs(protocol_payload, tmp_path):
    protocol_payload["mode"] = "research"
    protocol_payload["profile"]["max_parallel_pairs"] = 2
    assert (
        load_protocol(
            write_payload(protocol_payload, tmp_path)
        ).profile.max_parallel_pairs
        == 2
    )
    protocol_payload["profile"]["max_parallel_pairs"] = 8
    with pytest.raises(ValueError):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_engineering_profile_cannot_confirm():
    with pytest.raises(ValueError, match="engineering"):
        ResearchDecision(
            status="confirmed", mode="engineering", study_id="s", protocol_hash="a" * 64
        )


def test_manifest_mutation_is_rejected_on_reload(protocol_file):
    protocol = load_protocol(protocol_file)
    protocol.datasets[0].manifest_path.write_text("changed")
    with pytest.raises(ValueError, match="manifest.*hash"):
        load_protocol(protocol_file)


def test_symlink_and_relative_manifest_paths_rejected(protocol_payload, tmp_path):
    first = protocol_payload["datasets"][0]
    link = tmp_path / "alias.json"
    link.symlink_to(first["manifest_path"])
    first["manifest_path"] = str(link)
    with pytest.raises(ValueError, match="symlink"):
        load_protocol(write_payload(protocol_payload, tmp_path))
    first["manifest_path"] = "manifest.json"
    with pytest.raises(ValueError, match="absolute"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_group_cannot_have_two_representatives_even_in_same_role(
    protocol_payload, tmp_path
):
    protocol_payload["datasets"][1]["group_id"] = protocol_payload["datasets"][0][
        "group_id"
    ]
    with pytest.raises(ValueError, match="group"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_final_requires_explicit_freshness_claim(protocol_payload, tmp_path):
    protocol_payload["datasets"][-1]["previously_exposed"] = True
    with pytest.raises(ValueError, match="exposed"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_guard_needs_explicit_metric_loss_policy(protocol_payload, tmp_path):
    protocol_payload["datasets"][10]["purpose"] = "guard"
    with pytest.raises(ValueError, match="guard"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_identity_digest_distinguishes_seed_side_attempt_and_checkout(identity_factory):
    identity = identity_factory()
    assert (
        len(
            {
                identity.hash,
                replace(identity, seed=23).hash,
                replace(identity, side="patch").hash,
                replace(identity, attempt=2).hash,
                replace(identity, checkout_hash="f" * 64).hash,
            }
        )
        == 5
    )
    for invalid in (
        {"seed": None},
        {"side": ""},
        {"dataset_id": ""},
        {"attempt": True},
    ):
        with pytest.raises(ValueError):
            identity_factory(**invalid)


def test_policy_and_budget_direct_construction_is_strict(policy):
    assert policy.test_alpha == 0.0125
    assert BudgetAmount() == BudgetAmount(0, 0, 0, 0)
    with pytest.raises(ValueError):
        BudgetAmount(requests=True)
    with pytest.raises(ValueError):
        BudgetLimits(total=BudgetAmount(sides=1), reserved_final=BudgetAmount(sides=2))
    with pytest.raises(ValueError):
        AnalysisPolicy(
            version="group-sign-v1",
            gain_margin=0.01,
            equivalence_margin=0.005,
            max_pair_loss=0.005,
            family_alpha=0.05,
            M=0,
            tol=1e-12,
        )


def test_policy_M_cannot_be_a_boolean_hidden_by_outer_M(protocol_payload, tmp_path):
    protocol_payload["policy"]["M"] = True
    with pytest.raises(ValueError):
        load_protocol(write_payload(protocol_payload, tmp_path))


@pytest.mark.parametrize("location", ["descriptor", "binding", "limits"])
def test_unknown_nested_fields_are_rejected(protocol_payload, tmp_path, location):
    target = (
        protocol_payload["limits"]
        if location == "limits"
        else protocol_payload["datasets"][0]
    )
    if location == "descriptor":
        target = target["descriptor"]
    target["unexpected"] = 1
    with pytest.raises(ValueError):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_duplicate_json_keys_are_rejected(protocol_file):
    protocol_file.write_text(
        protocol_file.read_text().replace('"M": 1', '"M": 1, "M": 2')
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_protocol(protocol_file)


def test_explicit_source_lineage_is_checked_even_for_named_timeseries(
    protocol_payload, tmp_path
):
    for binding in protocol_payload["datasets"][:2]:
        binding["descriptor"]["source"] = "fedot_local_ts"
        binding["descriptor"]["ts_dataset"] = binding["dataset_id"]
        binding["source_id"] = "shared-original-series"
    with pytest.raises(ValueError, match="source"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_revision_snapshots_mutable_fixer_candidate(protocol_file, tmp_path):
    from fedotllm.agents.evolve.research.protocol import Revision
    from fedotllm.agents.evolve.types import PatchCandidate, PatchEdit

    protocol = load_protocol(protocol_file)
    candidate = PatchCandidate(
        candidate_id="p1", edits=[PatchEdit("a.py", "before", "after")]
    )
    revision = Revision(
        study_id=protocol.study_id,
        proposal_id="p1",
        revision_id="r1",
        protocol_hash=protocol.hash,
        source_hash=protocol.source_hash,
        patch_hash="d" * 64,
        checkout_hash="e" * 64,
        checkout=tmp_path,
        source_checkout=tmp_path,
        kind="patch",
        candidate=candidate,
    )
    candidate.edits.clear()
    assert len(revision.candidate.edits) == 1
    with pytest.raises(FrozenInstanceError):
        revision.candidate.rationale = "mutated"
    with pytest.raises(ValueError):
        replace(revision, revision_id="r0", kind="stock_control")


def test_dev_records_only_accept_typed_dev_evidence(protocol_file, identity_factory):
    from fedotllm.agents.evolve.research.protocol import DevEvidence, Receipt

    protocol = load_protocol(protocol_file)
    receipt = Receipt(
        identity=identity_factory(
            proposal_id=None,
            revision_id="r0",
            stage="profile_development",
            checkout_hash=protocol.source_hash,
        ),
        result_path=protocol_file,
        result_sha256="a" * 64,
        worker_log_path=protocol_file,
        worker_log_sha256="b" * 64,
        metric=0.7,
        search_ran=True,
        was_tuned=True,
        worker_seconds=5,
        queue_seconds=0,
        metric_valid=True,
        problem="classification",
        metric_name="roc_auc",
    )
    evidence = DevEvidence(
        study_id=protocol.study_id,
        proposal_id=None,
        protocol_hash=protocol.hash,
        train_profile=(),
        baseline_results=[receipt],
        active_revision_id=None,
        observations=[],
        memory_digest="c" * 64,
    )
    assert evidence.baseline_results == (receipt,)
    assert evidence.observations == ()
    with pytest.raises(ValueError, match="DEV"):
        replace(
            evidence,
            baseline_results=(
                replace(receipt, identity=identity_factory(role="final")),
            ),
        )
    with pytest.raises(TypeError):
        DevEvidence(**(evidence.to_dict() | {"raw": "closed material"}))


def test_partial_native_smoke_protocol_is_component_only(protocol_payload, tmp_path):
    from dataclasses import asdict
    from fedotllm.agents.evolve.evaluation.smoke_data import smoke_registry

    protocol_payload["profile"].update(
        with_tuning=False,
        require_search_ran=False,
        fedot_search_budget_seconds=150,
        timeout_seconds=180,
        watchdog_seconds=600,
    )
    protocol_payload["seeds"] = [42]
    protocol_payload["datasets"] = protocol_payload["datasets"][:1]
    protocol_payload["datasets"][0]["descriptor"] = asdict(smoke_registry().datasets[0])
    protocol = load_protocol(write_payload(protocol_payload, tmp_path))
    assert protocol.can_confirm is False
    assert len(protocol.datasets) == 1
    protocol_payload["mode"] = "research"
    with pytest.raises(ValueError, match="profile"):
        load_protocol(write_payload(protocol_payload, tmp_path))


@pytest.mark.parametrize("mode", ["research", "engineering"])
def test_full_profile_requires_all_roles(protocol_payload, tmp_path, mode):
    protocol_payload["mode"] = mode
    protocol_payload["datasets"] = protocol_payload["datasets"][:10]
    with pytest.raises(ValueError, match="calibration/dev/selection/final"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_data_contract_disallows_row_overlap(protocol_file):
    from fedotllm.agents.evolve.research.protocol import AssetReference, DataContract

    protocol = load_protocol(protocol_file)
    binding = protocol.datasets[0]
    values = dict(
        protocol_path=protocol_file,
        protocol_hash=protocol.hash,
        binding_id=binding.dataset_id,
        role=binding.role,
        manifest_path=binding.manifest_path,
        manifest_sha256=binding.manifest_sha256,
        split_digest=binding.split_digest,
        descriptor=binding.descriptor,
        assets=[
            AssetReference("train", binding.manifest_path, binding.manifest_sha256)
        ],
        fit_row_ids=["train:0", "train:1"],
        evaluation_row_ids=["train:2"],
        fit_content_hash="a" * 64,
        evaluation_content_hash="b" * 64,
    )
    contract = DataContract(**values)
    assert contract.fit_row_ids == ("train:0", "train:1")
    values["evaluation_row_ids"] = ["train:1"]
    with pytest.raises(ValueError, match="overlap"):
        DataContract(**values)


def test_pair_receipts_reject_cross_seed_identity(protocol_file, identity_factory):
    from fedotllm.agents.evolve.research.protocol import PairedObservation, Receipt

    stock = Receipt(
        identity_factory(),
        protocol_file,
        "a" * 64,
        protocol_file,
        "b" * 64,
        0.7,
        True,
        True,
        5,
        0,
        metric_valid=True,
        problem="classification",
        metric_name="roc_auc",
    )
    patch = replace(stock, identity=identity_factory(side="patch"), metric=0.8)
    assert PairedObservation(stock, patch).patch.metric == 0.8
    with pytest.raises(ValueError, match="seed"):
        PairedObservation(
            stock, replace(patch, identity=identity_factory(side="patch", seed=23))
        )


@pytest.mark.parametrize("target", ["guards", "tags"])
def test_object_cannot_impersonate_a_protocol_array(protocol_payload, tmp_path, target):
    if target == "guards":
        protocol_payload["policy"]["guards"] = {}
    else:
        protocol_payload["datasets"][0]["descriptor"]["tags"] = {}
    with pytest.raises(ValueError, match="array"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_guard_roster_cannot_be_added_only_to_one_full_profile_role(
    protocol_payload, tmp_path
):
    protocol_payload["policy"]["guards"] = [
        {"problem": "regression", "metric": "rmse", "max_loss": 0.005},
    ]
    binding = protocol_payload["datasets"][10]
    binding["purpose"] = "guard"
    binding["descriptor"].update(
        problem="regression", metric="rmse", higher_is_better=False
    )
    with pytest.raises(ValueError, match="guard.*roles"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_unknown_source_cannot_bypass_openml_lineage(protocol_payload, tmp_path):
    protocol_payload["datasets"][-1]["descriptor"].update(
        source="renamed-openml", openml_data=1000
    )
    with pytest.raises(ValueError, match="source"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_full_profile_requires_primary_classification_in_each_role(
    protocol_payload, tmp_path
):
    protocol_payload["policy"]["guards"] = [
        {"problem": "classification", "metric": "roc_auc", "max_loss": 0.005},
    ]
    for binding in protocol_payload["datasets"]:
        binding["purpose"] = "guard"
    with pytest.raises(ValueError, match="primary"):
        load_protocol(write_payload(protocol_payload, tmp_path))


@pytest.mark.parametrize("mode", ["research", "engineering"])
def test_smoke_data_cannot_enter_a_full_profile(protocol_payload, tmp_path, mode):
    from dataclasses import asdict
    from fedotllm.agents.evolve.evaluation.smoke_data import smoke_registry

    protocol_payload["mode"] = mode
    protocol_payload["datasets"][-1]["descriptor"] = asdict(
        smoke_registry().datasets[0]
    )
    with pytest.raises(ValueError, match="smoke"):
        load_protocol(write_payload(protocol_payload, tmp_path))


@pytest.mark.parametrize("gain", [0.0001, 0.02])
def test_research_v1_fixes_primary_gain_margin(protocol_payload, tmp_path, gain):
    protocol_payload["mode"] = "research"
    protocol_payload["policy"].update(gain_margin=gain, equivalence_margin=0.00001)
    with pytest.raises(ValueError, match="gain_margin"):
        load_protocol(write_payload(protocol_payload, tmp_path))
    protocol_payload["mode"] = "engineering"
    assert (
        load_protocol(write_payload(protocol_payload, tmp_path)).policy.gain_margin
        == gain
    )


@pytest.fixture
def dev_receipt(protocol_file, identity_factory):
    from fedotllm.agents.evolve.research.protocol import Receipt

    return Receipt(
        identity_factory(),
        protocol_file,
        "a" * 64,
        protocol_file,
        "b" * 64,
        0.7,
        True,
        True,
        5,
        0,
        metric_valid=True,
        problem="classification",
        metric_name="roc_auc",
    )


@pytest.fixture
def baseline_evidence(protocol_file, identity_factory, dev_receipt):
    from fedotllm.agents.evolve.research.protocol import DevEvidence

    protocol = load_protocol(protocol_file)
    baseline = replace(
        dev_receipt,
        identity=identity_factory(
            proposal_id=None,
            revision_id="r0",
            stage="profile_development",
            checkout_hash=protocol.source_hash,
        ),
    )
    return DevEvidence(
        study_id=protocol.study_id,
        proposal_id=None,
        protocol_hash=protocol.hash,
        train_profile=(),
        baseline_results=(baseline,),
        active_revision_id=None,
        observations=(),
        memory_digest="c" * 64,
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"proposal_id": "p1"},
        {"revision_id": "r1"},
        {"stage": "dev"},
        {"checkout_hash": "e" * 64},
        {"side": "patch"},
    ],
)
def test_baseline_requires_preproposal_stock_profile_identity(
    baseline_evidence, overrides
):
    baseline = baseline_evidence.baseline_results[0]
    invalid = replace(baseline, identity=replace(baseline.identity, **overrides))
    with pytest.raises(ValueError, match="baseline"):
        replace(baseline_evidence, baseline_results=(invalid,))


def test_dev_observations_require_matching_proposal_and_stage(
    baseline_evidence, dev_receipt
):
    from fedotllm.agents.evolve.research.protocol import PairedObservation

    patch = replace(dev_receipt, identity=replace(dev_receipt.identity, side="patch"))
    pair = PairedObservation(dev_receipt, patch)
    evidence = replace(
        baseline_evidence,
        proposal_id="p1",
        active_revision_id="r1",
        observations=(pair,),
    )
    assert evidence.observations == (pair,)
    with pytest.raises(ValueError, match="proposal"):
        replace(evidence, proposal_id="another-proposal")
    with pytest.raises(ValueError, match="proposal"):
        replace(evidence, proposal_id=None)
    invalid_pair = PairedObservation(
        replace(dev_receipt, identity=replace(dev_receipt.identity, stage="selection")),
        replace(patch, identity=replace(patch.identity, stage="selection")),
    )
    with pytest.raises(ValueError, match="stage"):
        replace(evidence, observations=(invalid_pair,))


@pytest.mark.parametrize(
    "field,value",
    [
        ("reason", []),
        ("revision_id", []),
        ("revision_id", ""),
        ("proof_digest", []),
        ("proof_digest", "not-a-digest"),
    ],
)
def test_decision_rejects_mutable_or_invalid_optional_fields(field, value):
    values = dict(
        status="not_evaluated", mode="research", study_id="s", protocol_hash="a" * 64
    )
    with pytest.raises(ValueError):
        ResearchDecision(**(values | {field: value}))


@pytest.mark.parametrize("field", ["proposal_id", "active_revision_id"])
def test_dev_evidence_rejects_mutable_ids(baseline_evidence, field):
    with pytest.raises(ValueError):
        replace(baseline_evidence, **{field: []})


def test_assessment_rejects_mutable_reason():
    from fedotllm.agents.evolve.research.protocol import Assessment

    with pytest.raises(ValueError):
        Assessment(signal="invalid", reason=[])


@pytest.mark.parametrize("field", ["file_path", "old_code", "new_code"])
@pytest.mark.parametrize("collection", ["edits", "proposed_test_edits"])
def test_frozen_candidate_validates_nested_patch_edit_fields(field, collection):
    from fedotllm.agents.evolve.research.protocol import FrozenCandidate
    from fedotllm.agents.evolve.types import PatchEdit

    edit = PatchEdit(
        **(dict(file_path="a.py", old_code="old", new_code="new") | {field: []})
    )
    with pytest.raises(ValueError, match="PatchEdit"):
        FrozenCandidate(candidate_id="p1", **{collection: [edit]})


def test_stock_revision_rejects_mutable_proposal_id(protocol_file):
    from fedotllm.agents.evolve.research.protocol import Revision

    protocol = load_protocol(protocol_file)
    with pytest.raises(ValueError, match="proposal_id"):
        Revision(
            study_id=protocol.study_id,
            proposal_id=[],
            revision_id="r0",
            protocol_hash=protocol.hash,
            source_hash=protocol.source_hash,
            patch_hash="d" * 64,
            checkout_hash=protocol.source_hash,
            checkout=protocol_file.parent,
            source_checkout=protocol_file.parent,
            kind="stock_control",
            candidate=None,
        )


@pytest.mark.parametrize("collection", ["classification", {}])
def test_proposal_scope_requires_a_sequence_container(collection):
    from fedotllm.agents.evolve.research.protocol import ResearchProposal

    with pytest.raises(ValueError, match="sequence"):
        ResearchProposal(
            study_id="s",
            proposal_id="p1",
            protocol_hash="a" * 64,
            source_hash="b" * 64,
            hypothesis="h",
            mechanism="m",
            intervention="i",
            expected_effect="e",
            scope_recommendation=collection,
            falsification="f",
            observation="obs",
            conditions=("condition",),
            alternative="noise",
            revision_intents=("one", "two"),
            opened_site={
                "file_path": "fedot/x.py",
                "line": 1,
                "source_text": "x=1",
                "source_hash": "b" * 64,
            },
        )


@pytest.mark.parametrize("field", ["train_profile", "baseline_results", "observations"])
def test_typed_dev_collections_reject_empty_objects(baseline_evidence, field):
    with pytest.raises(ValueError, match="sequence"):
        replace(baseline_evidence, **{field: {}})


def test_policy_guards_rejects_empty_object(policy):
    with pytest.raises(ValueError, match="sequence"):
        replace(policy, guards={})


@pytest.mark.parametrize("value", [{}, ""])
def test_assessment_deltas_require_a_sequence_container(value):
    from fedotllm.agents.evolve.research.protocol import Assessment

    with pytest.raises(ValueError, match="sequence"):
        Assessment(signal="invalid", group_deltas=value)


@pytest.mark.parametrize("value", ["ab", ["ab"], {}])
def test_frozen_candidate_hunks_require_nested_sequences(value):
    from fedotllm.agents.evolve.research.protocol import FrozenCandidate

    with pytest.raises(ValueError, match="sequence"):
        FrozenCandidate(candidate_id="p1", hunks=value)


@pytest.mark.parametrize("target,value", [("binding", []), ("descriptor", [])])
def test_malformed_binding_shape_raises_value_error(
    protocol_payload, tmp_path, target, value
):
    if target == "binding":
        protocol_payload["datasets"][0] = value
    else:
        protocol_payload["datasets"][0]["descriptor"] = value
    with pytest.raises(ValueError, match="object"):
        load_protocol(write_payload(protocol_payload, tmp_path))


def test_ticket_launch_generation_and_state(identity_factory):
    import pytest
    from fedotllm.agents.evolve.research.protocol import BudgetAmount, Ticket

    ticket = Ticket(
        "ticket",
        identity_factory(),
        BudgetAmount(sides=1),
        generation=2,
        state="started",
    )
    assert ticket.generation == 2
    assert ticket.state == "started"
    for values in ({"generation": True}, {"generation": 0}, {"state": "anything"}):
        with pytest.raises(ValueError):
            Ticket("ticket", identity_factory(), BudgetAmount(), **values)


def test_stock_checkout_must_equal_immutable_source(protocol_file, tmp_path):
    from fedotllm.agents.evolve.research.protocol import Revision

    protocol = load_protocol(protocol_file)
    with pytest.raises(ValueError, match="source_checkout"):
        Revision(
            study_id=protocol.study_id,
            proposal_id=None,
            revision_id="r0",
            protocol_hash=protocol.hash,
            source_hash=protocol.source_hash,
            patch_hash="d" * 64,
            checkout_hash=protocol.source_hash,
            checkout=tmp_path,
            source_checkout=tmp_path / "other",
            kind="stock_control",
            candidate=None,
        )


def test_provider_attempt_limits_roundtrip_and_affect_protocol_hash(
    protocol_payload, tmp_path
):
    from fedotllm.agents.evolve.research.protocol import ProviderAttemptLimits

    before = load_protocol(write_payload(protocol_payload, tmp_path)).hash
    protocol_payload["limits"]["provider_attempt"] = {
        "max_output_tokens": 512,
        "max_cost_usd_micros": 100,
    }
    protocol = load_protocol(write_payload(protocol_payload, tmp_path))
    assert protocol.limits.provider_attempt == ProviderAttemptLimits(512, 100)
    assert protocol.hash != before
    assert protocol.to_dict()["limits"]["provider_attempt"]["max_output_tokens"] == 512


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1"])
def test_provider_attempt_limits_reject_invalid_values(value):
    from fedotllm.agents.evolve.research.protocol import ProviderAttemptLimits

    with pytest.raises(ValueError):
        ProviderAttemptLimits(value, 5)


def test_opened_source_site_rejects_invalid_paths_and_fingerprint():
    from fedotllm.agents.evolve.research.protocol import FrozenSourceSite

    for path in ("../fedot/x.py", "fedot/../outside.py", "fedot/x.txt", "/fedot/x.py"):
        with pytest.raises(ValueError):
            FrozenSourceSite(path, 1, "x = 1\n", "a" * 64)
    with pytest.raises(ValueError):
        FrozenSourceSite("fedot/x.py", True, "x = 1\n", "a" * 64)


def test_proposal_deserializes_exact_opened_site_and_rejects_unknown_fields():
    from fedotllm.agents.evolve.research.protocol import ResearchProposal

    site = {
        "file_path": "fedot/x.py",
        "line": 1,
        "source_text": "x=1\n",
        "source_hash": "b" * 64,
    }
    args = dict(
        study_id="s",
        proposal_id="p",
        protocol_hash="a" * 64,
        source_hash="b" * 64,
        hypothesis="h",
        mechanism="m",
        intervention="i",
        expected_effect="e",
        scope_recommendation=("classification",),
        falsification="f",
        observation="o",
        conditions=("c",),
        alternative="a",
        revision_intents=("one", "two"),
        opened_site=site,
    )
    proposal = ResearchProposal(**args)
    assert ResearchProposal(**proposal.to_dict()) == proposal
    with pytest.raises(ValueError):
        ResearchProposal(**(args | {"opened_site": site | {"unexpected": 1}}))
    with pytest.raises(ValueError):
        ResearchProposal(**(args | {"opened_site": site | {"source_hash": "c" * 64}}))


def compact_profile(payload):
    payload["schema_version"] = 2
    payload["mode"] = "research"
    payload["M"] = 2
    payload["policy"].pop("M", None)
    payload["seeds"] = [42]
    payload["wall_reserve_seconds"] = 1800
    payload["profile"].update(
        fedot_search_budget_seconds=150,
        timeout_seconds=210,
        watchdog_seconds=420,
        final_fit_reserve_seconds=40,
        native_policy="registered",
        cpu_capacity=32,
        n_jobs_per_job=3,
    )
    return payload


def test_compact_scientific_profile_is_explicit_and_hashes_each_resource(
    protocol_payload, tmp_path
):
    legacy = load_protocol(write_payload(protocol_payload, tmp_path))
    assert legacy.hash == canonical_digest(legacy.to_dict())
    assert "final_fit_reserve_seconds" not in legacy.profile.to_dict()
    assert "wall_reserve_seconds" not in legacy.to_dict()

    payload = compact_profile(protocol_payload)
    compact = load_protocol(write_payload(payload, tmp_path))
    assert compact.profile.is_research and not compact.profile.is_smoke
    assert compact.seeds == (42,)
    assert compact.profile.final_fit_reserve_seconds == 40
    assert compact.profile.hash != legacy.profile.hash
    for field, value in [
        ("n_jobs_per_job", 4),
        ("watchdog_seconds", 500),
        ("final_fit_reserve_seconds", 50),
    ]:
        modified = payload | {"profile": payload["profile"] | {field: value}}
        other = load_protocol(write_payload(modified, tmp_path))
        assert other.hash != compact.hash and other.profile.hash != compact.profile.hash
    new_seed = load_protocol(write_payload(payload | {"seeds": [43]}, tmp_path))
    assert new_seed.hash != compact.hash
    assert new_seed.profile.hash == compact.profile.hash


def test_plan_counts_phase_barriers_and_related_datasets_once(
    protocol_payload, tmp_path
):
    payload = compact_profile(protocol_payload)
    payload["datasets"] = [
        row
        for row in payload["datasets"]
        if row["role"] != "final" or row["dataset_id"].endswith(("-0", "-1"))
    ]
    calibration = [row for row in payload["datasets"] if row["role"] == "calibration"]
    calibration[0]["group_id"] = calibration[1]["group_id"]
    protocol = load_protocol(write_payload(payload, tmp_path))
    plan = protocol.plan(max_parallel_pairs=2)
    assert plan["primary_groups"] == {
        "calibration": 9,
        "dev": 2,
        "selection": 2,
        "final": 2,
    }
    assert plan["minimum_primary_groups"] == 8
    assert plan["comparison_counts"] == {"dev": 2, "selection": 2, "final": 1}
    assert plan["physical_sides"] == {
        "calibration": 20,
        "dev_profile": 2,
        "dev": 8,
        "selection": 8,
        "final": 4,
    }
    assert plan["side_waves"] == {
        "calibration": 10,
        "dev_profile": 1,
        "dev": 4,
        "selection": 4,
        "final": 2,
    }
    assert plan["worker_wall_seconds"] == 4410
    assert plan["watchdog_wall_seconds"] == 8820
    assert plan["wall_reserve_seconds"] == 1800
    assert plan["planned_wall_seconds"] == 6210
    assert plan["planned_watchdog_wall_seconds"] == 10620
    assert plan["target_cpu"] == 6
    assert plan["required_worker_budget_seconds"] == {"nonfinal": 8400, "final": 1260}
    assert plan["watchdog_worker_budget_seconds"] == {"nonfinal": 15960, "final": 1680}
    assert not plan["scientific_feasibility"]["ready"]
    assert plan["scientific_feasibility"]["insufficient_primary_roles"] == [
        "dev",
        "selection",
        "final",
    ]
    payload["datasets"][-1]["group_id"] = calibration[0]["group_id"]
    with pytest.raises(ValueError, match="group.*roles"):
        load_protocol(write_payload(payload, tmp_path))


def test_compact_profile_can_never_relabel_smoke(protocol_payload, tmp_path):
    payload = compact_profile(protocol_payload)
    payload["profile"].update(
        with_tuning=False,
        require_search_ran=False,
        timeout_seconds=180,
        watchdog_seconds=600,
        n_jobs_per_job=4,
        final_fit_reserve_seconds=0,
    )
    with pytest.raises(ValueError, match="profile"):
        load_protocol(write_payload(payload, tmp_path))


def test_scientific_plan_reports_unfunded_selection_comparisons(
    protocol_payload, tmp_path
):
    payload = compact_profile(protocol_payload)
    protocol = load_protocol(write_payload(payload | {"M": 1}, tmp_path))
    feasibility = protocol.plan()["scientific_feasibility"]
    assert not feasibility["ready"]
    assert not feasibility["comparison_count_covered"]


def test_cpu_capacity_is_frozen_and_caps_concurrent_assigned_cpus(
    protocol_payload, tmp_path
):
    payload = compact_profile(protocol_payload)
    payload["profile"].update(n_jobs_per_job=8, max_parallel_pairs=4, cpu_capacity=32)
    protocol = load_protocol(write_payload(payload, tmp_path))
    assert protocol.plan()["target_cpu"] == 32
    assert protocol.profile.cpu_capacity == 32
    payload["profile"].update(cpu_capacity=31)
    with pytest.raises(ValueError, match="CPU capacity"):
        load_protocol(write_payload(payload, tmp_path))


def test_conservative_m_requires_more_independent_groups(protocol_payload, tmp_path):
    payload = compact_profile(protocol_payload)
    payload["M"] = 4
    protocol = load_protocol(write_payload(payload, tmp_path))
    plan = protocol.plan()
    assert plan["scientific_feasibility"]["comparison_count_covered"]
    assert plan["minimum_primary_groups"] == 9
    assert not plan["scientific_feasibility"]["ready"]


def test_scientific_plan_preregisters_unfunded_component_checks(
    protocol_payload, tmp_path
):
    protocol = load_protocol(write_payload(compact_profile(protocol_payload), tmp_path))
    assert protocol.plan()["dev_causal_check"] == {
        "funded_component_ablation_sides": 0,
        "component_or_undetermined": "ineligible_for_final",
    }
