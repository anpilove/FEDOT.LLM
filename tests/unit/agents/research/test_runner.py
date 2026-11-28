"""The runner must send a real case registry to every physical side."""

from fedotllm.agents.evolve.research.protocol import load_protocol


def test_registry_locks_native_seed_and_profile(protocol_file, monkeypatch):
    from dataclasses import asdict
    from fedotllm.agents.evolve.research.runner import registry_for_case
    from fedotllm.agents.evolve.research import runner
    from fedotllm.agents.evolve.evaluation.quality_registry import (
        load_quality_registry,
        job_spec,
    )
    from tests.unit.agents.research.data_utils import digest
    from dataclasses import replace

    baseline = load_quality_registry()
    protocol = replace(
        load_protocol(protocol_file), baseline_registry_hash=digest(asdict(baseline))
    )
    monkeypatch.setattr(runner, "load_quality_registry", lambda: baseline)
    binding = protocol.datasets[10]
    for seed in (11, 23, 42):
        registry = registry_for_case(protocol, binding, seed)
        spec = job_spec(binding.descriptor, registry=registry)
        assert spec["seed"] == seed
        assert spec["n_jobs"] == 4
        assert spec["fedot_search_budget_seconds"] == 4500
        assert spec["timeout_seconds"] == 5400
        assert registry.watchdog_seconds == 10800
        assert registry.datasets == (binding.descriptor,)


# The external boundary writes a complete scripted artifact; it never claims native acceptance.
import pytest  # noqa: E402


@pytest.fixture
def prepared_fold():
    from tests.unit.agents.research.data_utils import prepared_fold

    return prepared_fold()


@pytest.fixture
def protocol_binding(protocol_payload, tmp_path, monkeypatch, prepared_fold):
    from tests.unit.agents.research.data_utils import bind_protocol

    return bind_protocol(protocol_payload, tmp_path, monkeypatch, prepared_fold)


class RecordingStore:
    """Test-only plan/receipt recorder; Task4 owns artifact authentication."""

    def __init__(self, workspace):
        self.workspace = workspace
        self.plans = {}
        self.receipts = []
        self.profiles = []

    def check_lineage(self):
        pass  # This recorder has no persisted cross-workspace exposure.

    def plan_side(self, identity, *, worker_paths, ticket, queue_seconds):
        self.plans[identity.hash] = (worker_paths, ticket, queue_seconds)

    def acknowledge_side(self, identity, outcome):
        paths, _, _ = self.plans[identity.hash]
        assert (
            outcome.metric_observations["worker_invocation_id"]
            == paths["worker_invocation_id"]
        )

    def record_side(self, identity, result_path):
        import hashlib
        from pathlib import Path
        from fedotllm.agents.evolve.research.protocol import Receipt

        paths, _, queue = self.plans[identity.hash]
        result, log = Path(result_path), Path(paths["worker_log_path"])
        receipt = Receipt(
            identity,
            result,
            hashlib.sha256(result.read_bytes()).hexdigest(),
            log,
            hashlib.sha256(log.read_bytes()).hexdigest(),
            0.8,
            True,
            True,
            1,
            queue,
            metric_valid=True,
            problem="classification",
            metric_name="roc_auc",
        )
        self.receipts.append(receipt)
        return receipt

    def recover_worker_accounting(self, ledger):
        return {}

    def checked_train_profile(self):
        return {profile.dataset_id: profile for profile in self.profiles}

    def record_train_profile(self, profile):
        self.profiles.append(profile)


def runner_case(protocol_binding, tmp_path):
    import json
    from dataclasses import asdict
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.evaluation.quality_registry import load_quality_registry
    from tests.unit.agents.research.data_utils import digest

    protocol, _ = protocol_binding
    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot" / "module.py").write_text("value = 0\n")
    (source / "fedot" / "api").mkdir()
    (source / "fedot" / "api" / "main.py").write_text("# controlled API source\n")
    payload = protocol.to_dict() | {
        "source_hash": source_fingerprint(source),
        "baseline_registry_hash": digest(asdict(load_quality_registry())),
    }
    path = tmp_path / "runner-protocol.json"
    path.write_text(json.dumps(payload))
    return load_protocol(path), source


def scripted_runner(executed, scheduler):
    def side_runner(
        dataset,
        *,
        checkout,
        side,
        registry,
        n_jobs,
        use_stock_cache,
        research_data_contract,
        evaluation_identity,
        artifact_root,
        worker_paths,
        proposal_id,
        attempt,
    ):
        import json
        from pathlib import Path
        from fedotllm.agents.evolve.evaluation.quality_registry import job_spec
        from fedotllm.agents.evolve.evaluation._fedot_quality_worker import (
            load_worker_fold,
        )

        assert scheduler.active_pair_slots >= 1
        assert use_stock_cache is False
        assert n_jobs == registry.n_jobs_per_job
        spec = job_spec(dataset, registry=registry, n_jobs=n_jobs) | {
            "research_data_contract": research_data_contract.to_dict(),
            "evaluation_identity": evaluation_identity,
            "side": side,
            "registry_identity": registry.identity,
            "worker_invocation_id": worker_paths["worker_invocation_id"],
        }
        if registry.identity.startswith("research-v2:"):
            spec["observation_policy"] = "artifact-only-v1"
        import sys

        sys.modules["fedot.api.main"].__file__ = str(
            checkout / "fedot" / "api" / "main.py"
        )
        _, fold = load_worker_fold(spec)
        Path(worker_paths["worker_spec_path"]).parent.mkdir(parents=True)
        Path(worker_paths["worker_spec_path"]).write_text(json.dumps(spec))
        Path(worker_paths["worker_result_path"]).write_text(
            json.dumps({"score": 0.8, "n_train": fold["n_train"]})
        )
        Path(worker_paths["worker_log_path"]).write_text("scripted external boundary\n")
        executed.append((evaluation_identity, worker_paths, spec, checkout))
        from fedotllm.agents.evolve.types import ScoreResult

        return ScoreResult(
            dataset.task_id,
            "ok",
            0.8,
            seed=spec["seed"],
            metric_observations={
                "worker_invocation_id": worker_paths["worker_invocation_id"]
            },
        )

    return side_runner


def test_aa_two_physical_sides_order_and_paths(protocol_binding, tmp_path, monkeypatch):
    from fedotllm.agents.evolve.research import runner
    from fedotllm.agents.evolve.research.budget import BudgetLedger
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler

    protocol, source = runner_case(protocol_binding, tmp_path)
    revision = runner.stock_control_revision(protocol, source)
    assert revision.candidate is None
    assert revision.source_checkout == revision.checkout == source
    scheduler = SharedPairScheduler(1)
    store = RecordingStore(tmp_path / "store")
    ledger = BudgetLedger(tmp_path / "control", protocol)
    executed = []
    prepared = []
    original_prepare = runner.prepare_data_contract

    def record_prepare(protocol, binding):
        prepared.append(binding.dataset_id)
        return original_prepare(protocol, binding)

    monkeypatch.setattr(runner, "prepare_data_contract", record_prepare)
    monkeypatch.setattr(
        runner, "run_quality_side", scripted_runner(executed, scheduler)
    )
    try:
        pairs = runner.evaluate_pairs(
            protocol=protocol,
            revision=revision,
            role="calibration",
            scheduler=scheduler,
            ledger=ledger,
            store=store,
        )
    finally:
        scheduler.shutdown()
    assert len(prepared) == len(set(prepared)) == 10
    assert len(pairs) == 30
    assert len(executed) == 60
    assert len({x[1]["worker_invocation_id"] for x in executed}) == 60
    assert len({x[1]["worker_result_path"] for x in executed}) == 60
    assert all(
        p.stock.identity.checkout_hash
        == p.patch.identity.checkout_hash
        == protocol.source_hash
        for p in pairs
    )
    order = [
        tuple(x[0]["side"] for x in executed[i : i + 2])
        for i in range(0, len(executed), 2)
    ]
    assert set(order) == {("stock", "patch"), ("patch", "stock")}
    assert abs(order.count(("stock", "patch")) - order.count(("patch", "stock"))) <= 1
    for _, _, spec, _ in executed:
        assert spec["seed"] in (11, 23, 42)
        assert (
            spec["n_jobs"],
            spec["fedot_search_budget_seconds"],
            spec["timeout_seconds"],
        ) == (4, 4500, 5400)
    assert ledger.snapshot()["spent"]["sides"] == 60


def test_profiling_only_dev_stock_before_any_proposal(
    protocol_binding, tmp_path, monkeypatch
):
    from fedotllm.agents.evolve.research import runner
    from fedotllm.agents.evolve.research.budget import BudgetLedger
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler

    protocol, source = runner_case(protocol_binding, tmp_path)
    scheduler = SharedPairScheduler(2)
    store = RecordingStore(tmp_path / "store")
    ledger = BudgetLedger(tmp_path / "control", protocol)
    executed = []
    monkeypatch.setattr(
        runner, "run_quality_side", scripted_runner(executed, scheduler)
    )
    try:
        assert (
            runner.profile_development(
                protocol=protocol,
                source=source,
                scheduler=scheduler,
                ledger=ledger,
                store=store,
            )
            is None
        )
    finally:
        scheduler.shutdown()
    assert len(executed) == 6
    assert len(store.profiles) == 2
    assert all(p.n_train == 80 for p in store.profiles)
    assert {x[0]["seed"] for x in executed} == {11, 23, 42}
    assert all(
        x[0]["role"] == "dev"
        and x[0]["side"] == "stock"
        and x[0]["stage"] == "profile_development"
        and x[0]["revision_id"] == "r0"
        and x[0]["proposal_id"] is None
        for x in executed
    )


def test_worker_rejects_seed_tamper(protocol_binding):
    import pytest
    from fedotllm.agents.evolve.research.data import (
        prepare_data_contract,
        data_contract_from_spec,
    )

    # Independent worker must compare actual spec to protocol, not trust seed in identity.
    protocol, binding = protocol_binding
    contract = prepare_data_contract(protocol, binding)
    identity = {
        "study_id": protocol.study_id,
        "protocol_hash": protocol.hash,
        "role": binding.role,
        "dataset_id": binding.dataset_id,
        "group_id": binding.group_id,
        "split_digest": binding.split_digest,
        "source_hash": protocol.source_hash,
        "environment_hash": protocol.environment_hash,
        "profile_hash": protocol.profile.hash,
        "seed": 11,
    }
    identity["side"] = "stock"
    with pytest.raises(ValueError, match="worker profile"):
        data_contract_from_spec(
            {
                "research_data_contract": contract.to_dict(),
                "evaluation_identity": identity,
                "source_dataset": binding.descriptor.task_id,
                "seed": 999,
                "side": "stock",
            },
            physical_worker=True,
        )


def test_native_worker_fits_only_bound_train_and_scores_bound_evaluation(
    protocol_binding, tmp_path, monkeypatch
):
    import json
    import logging
    import sys
    from dataclasses import asdict, replace
    from types import ModuleType, SimpleNamespace
    from fedotllm.agents.evolve.research import runner
    from fedotllm.agents.evolve.research.data import prepare_data_contract
    from fedotllm.agents.evolve.evaluation import _fedot_quality_worker as worker
    from fedotllm.agents.evolve.evaluation.quality_registry import (
        load_quality_registry,
        job_spec,
    )
    from tests.unit.agents.research.data_utils import digest

    protocol, binding = protocol_binding
    baseline = replace(
        load_quality_registry(),
        fedot_cache_policy="isolated-worker-v1",
        candidate_dispatcher="golem-joblib-v1",
        tuning_evaluation_policy="legacy",
    )
    payload = protocol.to_dict() | {"baseline_registry_hash": digest(asdict(baseline))}
    path = tmp_path / "worker-protocol.json"
    path.write_text(json.dumps(payload))
    protocol = load_protocol(path)
    binding = next(b for b in protocol.datasets if b.dataset_id == binding.dataset_id)
    monkeypatch.setattr(runner, "load_quality_registry", lambda: baseline)
    contract = prepare_data_contract(protocol, binding)
    observed = []

    class FedotBoundary:
        def __init__(self, **kwargs):
            observed.append({"kwargs": kwargs})
            self.api_composer = SimpleNamespace(was_optimised=True, was_tuned=True)
            self.history = SimpleNamespace(generations=[1, 2])

        def fit(self, *, features, target):
            observed[-1]["fit_ids"] = features["a"].tolist()
            observed[-1]["target"] = target.tolist()

        def predict_proba(self, features):
            observed[-1]["evaluation_ids"] = features["a"].tolist()
            self.prediction = features["a"].to_numpy() % 2

    module = ModuleType("fedot.api.main")
    module.Fedot = FedotBoundary
    module.__file__ = sys.modules["fedot.api.main"].__file__
    monkeypatch.setitem(sys.modules, "fedot.api.main", module)
    monkeypatch.setattr(worker, "configure_worker_runtime", lambda out: {})
    logger = logging.getLogger()
    before_handlers, before_level = list(logger.handlers), logger.level
    try:
        for seed in (11, 23, 42):
            spec = job_spec(
                binding.descriptor,
                registry=runner.registry_for_case(protocol, binding, seed),
            )
            spec.update(
                research_data_contract=contract.to_dict(),
                side="stock",
                evaluation_identity={
                    "study_id": protocol.study_id,
                    "protocol_hash": protocol.hash,
                    "role": "dev",
                    "dataset_id": binding.dataset_id,
                    "group_id": binding.group_id,
                    "split_digest": binding.split_digest,
                    "source_hash": protocol.source_hash,
                    "environment_hash": protocol.environment_hash,
                    "profile_hash": protocol.profile.hash,
                    "checkout_hash": protocol.source_hash,
                    "seed": seed,
                    "side": "stock",
                },
            )
            spec_path, result_path = (
                tmp_path / f"native-{seed}.json",
                tmp_path / f"result-{seed}.json",
            )
            spec_path.write_text(json.dumps(spec))
            rc = worker.main(["--spec-json", str(spec_path), "--out", str(result_path)])
            result = json.loads(result_path.read_text())
            assert rc == 0, result.get("detail")
            assert result["score"] == 1.0
            assert result["n_train"] == 80
    finally:
        logger.handlers[:] = before_handlers
        logger.setLevel(before_level)
    assert [o["kwargs"]["seed"] for o in observed] == [11, 23, 42]
    for o in observed:
        assert (
            o["kwargs"]["n_jobs"],
            o["kwargs"]["timeout"],
            o["kwargs"]["preset"],
            o["kwargs"]["with_tuning"],
        ) == (4, 75.0, "best_quality", True)
        assert set(o["fit_ids"]).isdisjoint(o["evaluation_ids"])
        assert set(o["fit_ids"] + o["evaluation_ids"]) == set(range(100))
        assert all(row < 100 for row in o["evaluation_ids"])


def test_patch_pairs_execute_checkout_and_reject_r0_outside_calibration(
    protocol_binding, tmp_path, monkeypatch
):
    import pytest
    from dataclasses import replace
    from fedotllm.agents.evolve.research import runner
    from fedotllm.agents.evolve.research.protocol import FrozenCandidate
    from fedotllm.agents.evolve.types import PatchEdit
    from fedotllm.agents.evolve.execution.checkout import source_fingerprint
    from fedotllm.agents.evolve.research.budget import BudgetLedger
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler

    protocol, source = runner_case(protocol_binding, tmp_path)
    revision = runner.stock_control_revision(protocol, source)
    checkout = tmp_path / "patch"
    (checkout / "fedot").mkdir(parents=True)
    (checkout / "fedot" / "module.py").write_text("value = 1\n")
    (checkout / "fedot" / "api").mkdir()
    (checkout / "fedot" / "api" / "main.py").write_text("# controlled API source\n")
    patched = replace(
        revision,
        proposal_id="p1",
        revision_id="r1",
        kind="patch",
        checkout=checkout,
        checkout_hash=source_fingerprint(checkout),
        patch_hash="d" * 64,
        candidate=FrozenCandidate(
            "candidate", edits=(PatchEdit("fedot/module.py", "value = 0", "value = 1"),)
        ),
    )
    scheduler = SharedPairScheduler(1)
    store, ledger = (
        RecordingStore(tmp_path / "store"),
        BudgetLedger(tmp_path / "control", protocol),
    )
    executed = []
    monkeypatch.setattr(
        runner, "run_quality_side", scripted_runner(executed, scheduler)
    )
    try:
        with pytest.raises(ValueError, match="calibration"):
            runner.evaluate_pairs(
                protocol=protocol,
                revision=revision,
                role="dev",
                scheduler=scheduler,
                ledger=ledger,
                store=store,
            )
        pairs = runner.evaluate_pairs(
            protocol=protocol,
            revision=patched,
            role="dev",
            scheduler=scheduler,
            ledger=ledger,
            store=store,
        )
    finally:
        scheduler.shutdown()
    assert len(pairs) == 6
    assert all(
        path == (source if identity["side"] == "stock" else checkout)
        for identity, _, _, path in executed
    )
    assert all(
        p.stock.identity.checkout_hash == protocol.source_hash
        and p.patch.identity.checkout_hash == patched.checkout_hash
        for p in pairs
    )


def test_real_quality_side_validates_contract_before_creating_spec(
    protocol_binding, tmp_path, monkeypatch
):
    import pytest
    from fedotllm.agents.evolve.research import runner
    from fedotllm.agents.evolve.research.data import prepare_data_contract
    from fedotllm.agents.evolve.evaluation import fedot_quality

    protocol, source = runner_case(protocol_binding, tmp_path)
    binding = next(b for b in protocol.datasets if b.role == "dev")
    revision = runner.stock_control_revision(protocol, source)
    identity = runner._identity(
        protocol, revision, binding, 11, "stock", "profile_development"
    )
    contract = prepare_data_contract(protocol, binding)
    monkeypatch.setattr(
        fedot_quality,
        "job_spec",
        lambda *a, **kw: pytest.fail("must reject before spec"),
    )
    kwargs = dict(
        checkout=source,
        side="stock",
        registry=runner.registry_for_case(protocol, binding, 11),
        n_jobs=4,
        research_data_contract=contract,
        evaluation_identity=identity.to_dict(),
    )
    with pytest.raises(ValueError, match="cache reuse"):
        fedot_quality.run_quality_side(
            binding.descriptor, **kwargs, use_stock_cache=True
        )
    with pytest.raises(ValueError, match="contract"):
        fedot_quality.run_quality_side(
            binding.descriptor,
            **(
                kwargs
                | {
                    "research_data_contract": contract.to_dict()
                    | {"protocol_hash": "f" * 64}
                }
            ),
            use_stock_cache=False,
        )


def test_real_quality_side_copies_contract_and_seed_into_physical_spec(
    protocol_binding, tmp_path, monkeypatch
):
    import json
    import sys
    from pathlib import Path
    from fedotllm.agents.evolve.research import runner
    from fedotllm.agents.evolve.research.data import prepare_data_contract
    from fedotllm.agents.evolve.evaluation import fedot_quality
    from fedotllm.agents.evolve.execution.process import WorkerOutcome

    protocol, source = runner_case(protocol_binding, tmp_path)
    binding = next(b for b in protocol.datasets if b.role == "dev")
    revision = runner.stock_control_revision(protocol, source)
    contract = prepare_data_contract(protocol, binding)
    monkeypatch.setattr(
        fedot_quality, "interpreter_identity", lambda *a, **kw: "fixture-python"
    )
    seen = []

    def external_worker(
        cmd, *, cwd, env, timeout, watchdog_timeout, log_path, **kwargs
    ):
        spec = json.loads(Path(cmd[cmd.index("--spec-json") + 1]).read_text())
        seen.append(spec)
        assert 0 < timeout <= 5400
        assert watchdog_timeout == 10800
        output = {
            key: spec[key]
            for key in (
                "side",
                "attempt",
                "attempt_id",
                "registry_identity",
                "evaluation_identity",
                "worker_invocation_id",
            )
        }
        output.update(
            task_id=binding.descriptor.task_id,
            seed=spec["seed"],
            status="ok",
            score=0.8,
            metric_observations={
                "metric_valid": True,
                "search_ran": True,
                "was_tuned": True,
            },
        )
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(output))
        Path(log_path).write_text("scripted worker\n")
        return WorkerOutcome(0, "", "")

    monkeypatch.setattr(fedot_quality, "run_worker", external_worker)
    for seed in (11, 23, 42):
        identity = runner._identity(
            protocol, revision, binding, seed, "stock", "profile_development"
        )
        result = fedot_quality.run_quality_side(
            binding.descriptor,
            checkout=source,
            side="stock",
            n_jobs=4,
            registry=runner.registry_for_case(protocol, binding, seed),
            python_executable=sys.executable,
            use_stock_cache=False,
            research_data_contract=contract,
            evaluation_identity=identity.to_dict(),
            artifact_root=tmp_path / "attempts",
            stock_cache_root=tmp_path / "stock-cache",
        )
        assert result.status == "ok", result.detail
        assert result.score == 0.8
    assert [s["seed"] for s in seen] == [11, 23, 42]
    assert all(
        s["research_data_contract"] == contract.to_dict()
        and s["n_jobs"] == 4
        and s["with_tuning"] is True
        and s["require_search_ran"] is True
        for s in seen
    )
    assert len({s["worker_invocation_id"] for s in seen}) == 3


def test_compact_profile_native_budget_for_both_sides(
    protocol_binding, tmp_path, monkeypatch
):
    import json
    from fedotllm.agents.evolve.research import runner
    from fedotllm.agents.evolve.research.budget import BudgetLedger
    from fedotllm.agents.evolve.evaluation.pair_scheduler import SharedPairScheduler
    from tests.unit.agents.research.test_protocol import compact_profile

    protocol, source = runner_case(protocol_binding, tmp_path)
    options = compact_profile(protocol.to_dict())
    options["mode"] = "engineering"
    protocol.origin_path.write_text(json.dumps(options))
    protocol = load_protocol(protocol.origin_path)
    revision = runner.stock_control_revision(protocol, source)
    store = RecordingStore(tmp_path / "compact")
    ledger = BudgetLedger(tmp_path / "compact-control", protocol)
    scheduler = SharedPairScheduler(2)
    launched = []
    original = scripted_runner(launched, scheduler)

    def native_stub(dataset, **kwargs):
        # Physical worker must receive the declared CPU instead of the legacy default.
        assert kwargs["n_jobs"] == 3
        return original(dataset, **kwargs)

    monkeypatch.setattr(runner, "run_quality_side", native_stub)
    try:
        pairs = runner.evaluate_pairs(
            protocol=protocol,
            revision=revision,
            role="calibration",
            scheduler=scheduler,
            ledger=ledger,
            store=store,
        )
    finally:
        scheduler.shutdown()
    assert len(pairs) == 10
    assert {i["side"] for i, _, _, _ in launched} == {"stock", "patch"}
    for identity, _, spec, _ in launched:
        assert identity["profile_hash"] == protocol.profile.hash
        assert identity["fidelity"] == "full"
        assert tuple(
            spec[key]
            for key in (
                "seed",
                "n_jobs",
                "cpu_limit",
                "fedot_search_budget_seconds",
                "timeout_seconds",
                "watchdog_seconds",
                "final_fit_reserve_seconds",
            )
        ) == (42, 3, 3, 150, 210, 420, 40)
        assert spec["with_tuning"] and spec["require_search_ran"]


def test_frozen_upstream_policy_uses_stock_supported_options(
    protocol_binding, tmp_path, monkeypatch
):
    import json
    from fedotllm.agents.evolve.evaluation.quality_registry import job_spec
    from fedotllm.agents.evolve.research.runner import registry_for_case
    from tests.unit.agents.research.test_protocol import compact_profile

    previous, _ = runner_case(protocol_binding, tmp_path)
    raw = compact_profile(previous.to_dict())
    raw["profile"].update(native_policy="upstream", final_fit_reserve_seconds=0)
    previous.origin_path.write_text(json.dumps(raw))
    protocol = load_protocol(previous.origin_path)
    binding = protocol.datasets[0]
    spec = job_spec(
        binding.descriptor, registry=registry_for_case(protocol, binding, 42)
    )
    assert spec["with_tuning"] and spec["require_search_ran"]
    assert spec["candidate_dispatcher"] == "golem-joblib-v1"
    assert spec["tuning_evaluation_policy"] == "legacy"
    assert spec["fedot_timeout_policy"] == "legacy"
    assert spec["final_fit_reserve_seconds"] == 0
    assert spec["fedot_cache_policy"] == "disabled-sqlite-v1"
    raw["profile"]["final_fit_reserve_seconds"] = 20
    previous.origin_path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="upstream.*reserve"):
        load_protocol(previous.origin_path)


def test_changed_line_targets_exclude_import_and_definition_sites(tmp_path):
    from types import SimpleNamespace
    from fedotllm.agents.evolve.research.runner import revision_trace_targets

    template = (
        "import {module}\n"
        "LOOKUP = tuple(\n"
        "    x for x in range(8)\n"
        "    if x > {limit}\n"
        ")\n"
        "class Evaluation:\n"
        "    DEFAULT = tuple(\n"
        "        x for x in range(8)\n"
        "        if x > {limit}\n"
        "    )\n"
        "    async def {name}(self):\n"
        "        return tuple(\n"
        "            x for x in self.DEFAULT\n"
        "            if x > {limit}\n"
        "        )\n"
    )
    files = {
        "stock": template.format(module="math", name="original", limit=3),
        "patch": template.format(module="time", name="changed", limit=5),
    }
    for side, text in files.items():
        (tmp_path / side / "fedot").mkdir(parents=True)
        (tmp_path / side / "fedot" / "module.py").write_text(text)
    revision = SimpleNamespace(
        source_checkout=tmp_path / "stock",
        checkout=tmp_path / "patch",
        candidate=SimpleNamespace(edits=[SimpleNamespace(file_path="fedot/module.py")]),
    )
    for side in files:
        assert revision_trace_targets(revision, side) == {"fedot/module.py": [14]}


def test_pure_insertion_traces_both_sides(tmp_path):
    from types import SimpleNamespace

    from fedotllm.agents.evolve.evaluation.python_line_trace import count_native_lines
    from fedotllm.agents.evolve.research.runner import revision_trace_targets

    filename = "fedot/module.py"
    stock = (
        "import sys\ndef evaluate():\n    return sys._getframe().f_trace is not None\n"
    )
    edits = [SimpleNamespace(file_path=filename)]
    revision = SimpleNamespace(
        source_checkout=tmp_path / "stock",
        checkout=tmp_path / "patch",
        candidate=SimpleNamespace(edits=edits),
    )
    patched = stock.replace("    return", "    marker = 1\n    return")
    cases = {
        "stock": (revision.source_checkout, stock, []),
        "patch": (revision.checkout, patched, [3]),
    }
    for root, source, _ in cases.values():
        path = root / filename
        path.parent.mkdir(parents=True)
        path.write_text(source, encoding="utf-8")
    for side, (root, source, lines) in cases.items():
        targets = revision_trace_targets(revision, side)
        assert targets == {filename: lines}
        counts = {
            name: dict.fromkeys(map(str, targets), 0)
            for name, targets in targets.items()
        }
        namespace = {}
        exec(compile(source, str(root / filename), "exec"), namespace)
        with count_native_lines(root, counts):
            assert namespace["evaluate"](), side
        assert counts == {filename: dict.fromkeys(map(str, lines), 1)}
