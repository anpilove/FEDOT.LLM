from types import SimpleNamespace

import pytest

from fedotllm import llm
from fedotllm.agents.evolve.research import budget
from fedotllm.agents.evolve.research.protocol import BudgetAmount, load_protocol
from fedotllm.configs.schema import CachingConfig, LLMConfig


@pytest.fixture
def client():
    return llm.AIInference(
        LLMConfig(
            provider="z-ai",
            model_name="glm-5.3-flash",
            api_key="test",
            caching=CachingConfig(enabled=False),
            completion_params={"max_tokens": 100},
        )
    )


def test_known_raw_cost_is_charged(
    tmp_path, protocol_file, identity_factory, client, monkeypatch
):
    ledger = budget.BudgetLedger(tmp_path / "ledger", load_protocol(protocol_file))
    response = SimpleNamespace(
        usage={"cost": 0.0000011, "prompt_tokens": 4},
        _hidden_params={},
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
    )
    monkeypatch.setattr(llm.litellm, "completion", lambda **kwargs: response)
    identity = identity_factory(kind="llm", side=None)
    with budget.ProviderBudgetBridge(
        [client],
        ledger=ledger,
        upper=BudgetAmount(requests=1, usd_micros=100),
        max_output_tokens=100,
        identity_factory=lambda client: identity,
    ):
        assert client.query("hello") == "ok"
    assert ledger.snapshot()["spent"]["usd_micros"] == 2


def _response(usage=None, hidden=None):
    return SimpleNamespace(
        usage=usage,
        _hidden_params=hidden,
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
    )


def _bridge(tmp_path, protocol_file, identity_factory, client):
    ledger = budget.BudgetLedger(tmp_path / "ledger", load_protocol(protocol_file))
    counter = iter(range(1, 100))
    return ledger, budget.ProviderBudgetBridge(
        [client, client],
        ledger=ledger,
        upper=BudgetAmount(requests=1, usd_micros=100),
        max_output_tokens=100,
        identity_factory=lambda _: identity_factory(
            kind="llm", side=None, attempt=next(counter)
        ),
    )


@pytest.mark.parametrize(
    ("provider", "model_name", "params", "fallback", "accepted"),
    [
        ("openrouter", "z-ai/glm-5.3-flash", {}, "", True),
        ("other", "z-ai/glm-5.3-flash", {}, "", False),
        ("openrouter/z-ai", "glm-5.3-flash", {}, "", False),
        ("openrouter", "glm-5.3-flash", {}, "", False),
        ("openrouter", "z-ai/glm-5.3-flash", {}, "other/model", False),
        (
            "openrouter",
            "z-ai/glm-5.3-flash",
            {"custom_llm_provider": "other"},
            "",
            False,
        ),
        ("openrouter", "z-ai/glm-5.3-flash", {"fallbacks": ["other/model"]}, "", False),
    ],
)
def test_fixed_openrouter_route(
    tmp_path,
    protocol_file,
    identity_factory,
    monkeypatch,
    provider,
    model_name,
    params,
    fallback,
    accepted,
):
    routed = llm.AIInference(
        LLMConfig(
            provider=provider,
            model_name=model_name,
            api_key="fixture",
            base_url="https://openrouter.ai/api/v1",
            fallback_models=fallback,
            caching=CachingConfig(enabled=False),
            completion_params={"max_tokens": 100, **params},
        )
    )
    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, routed)
    observed = []

    def transport(**kwargs):
        observed.append(kwargs["model"])
        return _response({"cost": 0})

    monkeypatch.setattr(llm.litellm, "completion", transport)
    with bridge:
        if accepted:
            assert routed.query("fixture") == "ok"
        else:
            with pytest.raises(budget.ProviderBridgeError):
                routed.query("fixture")
    assert observed == (["openrouter/z-ai/glm-5.3-flash"] if accepted else [])
    assert ledger.snapshot()["physical_starts"] == int(accepted)


@pytest.mark.parametrize(
    ("usage", "hidden", "expected", "reserved"),
    [
        ({"cost": 0}, {}, 0, 0),
        ({}, {"response_cost": 0.000003}, 3, 0),
        ({}, {}, 0, 100),
        ({"cost": "bad"}, {"response_cost": 0}, 0, 100),
        ({"cost": float("nan")}, {}, 0, 100),
    ],
)
def test_cost_evidence_controls_reservation(
    tmp_path,
    protocol_file,
    identity_factory,
    client,
    monkeypatch,
    usage,
    hidden,
    expected,
    reserved,
):
    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    monkeypatch.setattr(llm.litellm, "completion", lambda **_: _response(usage, hidden))
    with bridge:
        assert client.query("hello") == "ok"
    snap = ledger.snapshot()
    assert snap["spent"]["usd_micros"] == expected
    assert snap["reserved"]["usd_micros"] == reserved
    assert bridge.observations[0]["cost_present"] == (
        "cost" in usage or "response_cost" in hidden
    )


def test_timeout_occupies_reservation_and_does_not_retry(
    tmp_path, protocol_file, identity_factory, client, monkeypatch
):
    import threading

    event = threading.Event()
    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    client.completion_params["timeout"] = 0.01
    calls = []

    def raw(**_):
        calls.append(1)
        event.wait(2)
        return _response({"cost": 0})

    monkeypatch.setattr(llm.litellm, "completion", raw)
    try:
        with bridge, pytest.raises(budget.ProviderAttemptUnknown):
            client.query("hello")
        assert len(calls) == 1
        assert ledger.snapshot()["reserved"]["usd_micros"] == 100
        assert bridge.observations[0]["error"] == "LLMRequestTimeout"
    finally:
        event.set()


@pytest.mark.parametrize("mutation", ["cap", "fallback", "model"])
def test_refuses_unsafe_configuration_before_ticket(
    tmp_path, protocol_file, identity_factory, client, monkeypatch, mutation
):
    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    if mutation == "cap":
        client.completion_params["max_tokens"] = 101
    if mutation == "fallback":
        client.config.fallback_models = "other"
    if mutation == "model":
        client.config.model_name = "other"
    monkeypatch.setattr(
        llm.litellm, "completion", lambda **_: pytest.fail("provider called")
    )
    with bridge, pytest.raises(budget.ProviderBridgeError):
        client.query("hello")
    assert ledger.snapshot()["physical_starts"] == 0


def test_restores_wrappers_and_transport_on_exception(
    tmp_path, protocol_file, identity_factory, client
):
    _, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    transport = llm.completion_with_timeout
    with pytest.raises(RuntimeError):
        with bridge:
            raise RuntimeError("stop")
    assert "_complete" not in client.__dict__
    assert llm.completion_with_timeout is transport


def test_each_call_has_its_own_ticket_and_tokens(
    tmp_path, protocol_file, identity_factory, client, monkeypatch
):
    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    monkeypatch.setattr(
        llm.litellm,
        "completion",
        lambda **_: _response(
            {
                "cost": 0.000001,
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 1},
            }
        ),
    )
    with bridge:
        client.query("a")
        client.query("b")
    assert ledger.snapshot()["physical_starts"] == 2
    assert [o["identity"].attempt for o in bridge.observations] == [1, 2]
    assert bridge.observations[0]["cached_tokens"] == 1


def test_parallel_calls_capture_their_own_raw_responses(
    tmp_path, protocol_file, identity_factory, client, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    barrier = threading.Barrier(2)

    def raw(*, messages, **_):
        barrier.wait(timeout=5)
        return _response(
            {"cost": 0.000001 if messages[0]["content"] == "a" else 0.000004}
        )

    monkeypatch.setattr(llm.litellm, "completion", raw)
    with bridge, ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(client.query, ["a", "b"])) == ["ok", "ok"]
    assert ledger.snapshot()["spent"]["usd_micros"] == 5
    assert sorted(x["usd_micros"] for x in bridge.observations) == [1, 4]


def test_conflicting_bridge_does_not_damage_first_owner(
    tmp_path, protocol_file, identity_factory, client
):
    _, first = _bridge(tmp_path, protocol_file, identity_factory, client)
    _, second = _bridge(tmp_path, protocol_file, identity_factory, client)
    transport = llm.completion_with_timeout
    with first:
        with pytest.raises(budget.ProviderBridgeError):
            with second:
                pass
        assert llm.completion_with_timeout is not transport
    assert llm.completion_with_timeout is transport


def test_empty_structured_response_retry_gets_distinct_ticket(
    tmp_path, protocol_file, identity_factory, client, monkeypatch
):
    from pydantic import BaseModel

    class Answer(BaseModel):
        answer: int

    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    responses = iter(["", '{"answer": 7}'])

    def raw(**_):
        response = _response({"cost": 0})
        response.choices[0].message.content = next(responses)
        return response

    monkeypatch.setattr(llm.litellm, "completion", raw)
    with bridge:
        assert client.create("hello", Answer).answer == 7
    assert ledger.snapshot()["physical_starts"] == 2
    assert [item["identity"].attempt for item in bridge.observations] == [1, 2]


def test_provider_exception_keeps_reservation(
    tmp_path, protocol_file, identity_factory, client, monkeypatch
):
    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)

    def raw(**_):
        raise ConnectionError("transport unavailable")

    monkeypatch.setattr(llm.litellm, "completion", raw)
    with bridge, pytest.raises(budget.ProviderAttemptUnknown):
        client.query("hello")
    assert ledger.snapshot()["physical_starts"] == 1
    assert ledger.snapshot()["reserved"]["usd_micros"] == 100


@pytest.mark.parametrize(
    "upper,cap",
    [
        (BudgetAmount(requests=1, usd_micros=0), 100),
        (BudgetAmount(requests=1, usd_micros=1), 0),
        (BudgetAmount(requests=1, usd_micros=1), True),
    ],
)
def test_fixed_positive_limits_are_mandatory(
    tmp_path, protocol_file, identity_factory, client, upper, cap
):
    ledger = budget.BudgetLedger(tmp_path / "ledger", load_protocol(protocol_file))
    with pytest.raises(budget.ProviderBridgeError):
        budget.ProviderBudgetBridge(
            [client],
            ledger=ledger,
            upper=upper,
            max_output_tokens=cap,
            identity_factory=lambda _: identity_factory(kind="llm"),
        )


def test_alternate_output_limit_cannot_bypass_cap(
    tmp_path, protocol_file, identity_factory, client, monkeypatch
):
    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    client.completion_params["max_completion_tokens"] = 1000
    monkeypatch.setattr(
        llm.litellm, "completion", lambda **_: pytest.fail("provider called")
    )
    with bridge, pytest.raises(budget.ProviderBridgeError):
        client.query("hello")
    assert ledger.snapshot()["physical_starts"] == 0


def test_process_cap_rejects_before_durable_start(
    tmp_path, protocol_file, identity_factory, client, monkeypatch
):
    from fedotllm.agents.evolve.storage.run_budget import (
        EvolveBudgetExhausted,
        EvolveRunBudget,
    )

    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    monkeypatch.setattr(llm.litellm, "completion", lambda **_: _response({"cost": 0}))
    with bridge, EvolveRunBudget({"planner": client}, max_queries=1, max_cost_usd=1):
        client.query("first")
        with pytest.raises(EvolveBudgetExhausted):
            client.query("second")
    assert ledger.snapshot()["physical_starts"] == 1


def test_existing_unknown_wrapper_is_not_assumed_one_provider_attempt(
    tmp_path, protocol_file, identity_factory, client
):
    _, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)

    def existing(messages):
        return "unsafe"

    client._complete = existing
    with pytest.raises(budget.ProviderBridgeError):
        with bridge:
            pass
    assert client._complete is existing


@pytest.mark.parametrize(
    "failure",
    ["none", "after_reserve", "after_start", "after_response", "unknown_cost"],
)
def test_reopens_paid_structured_response_without_transport(
    tmp_path, protocol_file, identity_factory, client, monkeypatch, failure
):
    from pydantic import BaseModel

    class Answer(BaseModel):
        answer: int

    calls = []

    def transport(**params):
        calls.append(params["caching"])
        response = _response({} if failure == "unknown_cost" else {"cost": 0.000002})
        response.id = "gen-original"
        response.choices[0].message.content = '{"answer": 7}'
        return response

    monkeypatch.setattr(llm.litellm, "completion", transport)
    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    boundary = {
        "after_reserve": "reserve",
        "after_start": "start",
        "after_response": "publish_provider_response",
    }.get(failure)
    if boundary:
        original = getattr(ledger, boundary)

        def interrupt(*args, **kwargs):
            original(*args, **kwargs)
            raise KeyboardInterrupt

        with monkeypatch.context() as scoped:
            scoped.setattr(ledger, boundary, interrupt)
            with bridge, pytest.raises(KeyboardInterrupt):
                client.create("hello", Answer)
    else:
        with bridge:
            assert client.create("hello", Answer).answer == 7

    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    if failure == "after_start":
        with pytest.raises(budget.ProviderAttemptUnknown):
            ledger.check_provider_recovery()
        with bridge, pytest.raises(budget.ProviderAttemptUnknown):
            client.create("hello", Answer)
        assert calls == []
        return
    with bridge:
        assert client.create("hello", Answer).answer == 7
    assert calls == [False]
    snapshot = ledger.snapshot()
    assert snapshot["physical_starts"] == 1
    assert snapshot["spent"]["usd_micros"] == (0 if failure == "unknown_cost" else 2)
    assert snapshot["reserved"]["usd_micros"] == (
        100 if failure == "unknown_cost" else 0
    )
    assert "gen-original" in next((ledger.root / "provider").glob("*.json")).read_text()

    _, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    with bridge, pytest.raises(budget.LedgerError, match="configuration differs"):
        client.create("changed prompt", Answer)
    assert calls == [False]

    if failure == "unknown_cost":
        from dataclasses import replace

        response_path = next((ledger.root / "provider").glob("*.json"))
        original_response = response_path.read_bytes()
        record = next(iter(snapshot["tickets"].values()))
        binding = {
            "request_digest": record["request_digest"],
            "response_digest": record["response_digest"],
            "provider_id": "gen-original",
            "usd_micros": 3,
        }
        ticket = ledger.reserve(
            identity_factory(kind="llm", side=None),
            BudgetAmount(requests=1, usd_micros=100),
            request_digest=binding["request_digest"],
        )
        for invalid in (
            {"request_digest": "b" * 64},
            {"response_digest": "c" * 64},
            {"provider_id": "gen-other"},
        ):
            with pytest.raises(budget.LedgerError):
                ledger.reconcile_provider_cost(ticket, **(binding | invalid))
        with pytest.raises(budget.LedgerError):
            ledger.reconcile_provider_cost(replace(ticket, generation=99), **binding)
        assert ledger.snapshot() == snapshot
        with pytest.raises(budget.LedgerError):
            ledger.complete(ticket, BudgetAmount(requests=1, usd_micros=3))
        ledger.reconcile_provider_cost(ticket, **binding)
        ledger.reconcile_provider_cost(ticket, **binding)
        with pytest.raises(budget.LedgerError):
            ledger.reconcile_provider_cost(ticket, **(binding | {"usd_micros": 4}))
        ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
        ledger.check_provider_recovery()
        with bridge:
            assert client.create("hello", Answer).answer == 7
        assert calls == [False]
        settled = ledger.snapshot()
        assert settled["spent"]["requests"] == settled["physical_starts"] == 1
        assert settled["spent"]["usd_micros"] == 3
        assert settled["reserved"]["usd_micros"] == 0
        assert response_path.read_bytes() == original_response


def test_provider_seal_blocks_new_physical_requests(
    tmp_path, protocol_file, identity_factory, client, monkeypatch
):
    ledger, bridge = _bridge(tmp_path, protocol_file, identity_factory, client)
    monkeypatch.setattr(
        llm.litellm, "completion", lambda **_: pytest.fail("provider called")
    )
    ledger.seal_provider()
    with bridge, pytest.raises(budget.TicketStateError, match="sealed"):
        client.query("hello")
    assert ledger.snapshot()["physical_starts"] == 0
