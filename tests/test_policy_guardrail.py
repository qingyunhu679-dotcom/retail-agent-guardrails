"""Offline protocol tests with fixed model replies and real in-memory Retail tools.

Run with PYTHON_DOTENV_DISABLED=1 so upstream imports do not load credentials.
These fixtures are unit-test inputs, not benchmark conversations or scores.
"""

import importlib
import json
from copy import deepcopy
from functools import wraps
from pathlib import Path

import pytest

from tau2.agent import llm_agent, policy_guardrail
from tau2.agent.base_agent import AgentError
from tau2.agent.policy_guardrail import (
    PolicyGuardrailAgent,
    PolicyGuardrailError,
    PromptOnlyAgent,
)
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import TerminationReason
from tau2.domains.retail.environment import get_environment, get_tasks
from tau2.domains.retail.tools import RetailTools
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.user.user_simulator_base import HalfDuplexUser, UserState


def reply(content=None, calls=None):
    """Create a fixed model reply with explicit test-only usage."""
    return AssistantMessage(
        role="assistant",
        content=content,
        tool_calls=calls,
        usage={"prompt_tokens": 10, "completion_tokens": 2},
        cost=0.0,
    )


def lookup(call_id="lookup"):
    return ToolCall(
        id=call_id, name="get_order_details", arguments={"order_id": "#W2378156"}
    )


def exchange(call_id="exchange"):
    return ToolCall(
        id=call_id,
        name="exchange_delivered_order_items",
        arguments={
            "order_id": "#W2378156",
            "item_ids": ["4983901480"],
            "new_item_ids": ["7747408585"],
            "payment_method_id": "credit_card_9513926",
        },
    )


@pytest.fixture(autouse=True)
def no_live_completion(monkeypatch):
    """Fail immediately if a test escapes its fixed model stub."""
    import litellm

    def forbidden(*args, **kwargs):
        raise AssertionError("This unit test must not call a live model")

    monkeypatch.setattr(litellm, "completion", forbidden)
    monkeypatch.setattr(litellm, "acompletion", forbidden)
    monkeypatch.setattr(llm_agent, "generate", forbidden)
    monkeypatch.setattr(policy_guardrail, "generate", forbidden)


@pytest.fixture
def fixed_model(monkeypatch):
    def install(*responses):
        pending = iter(responses)
        calls = []

        def generate(**kwargs):
            calls.append(
                {
                    "call_name": kwargs["call_name"],
                    "messages": deepcopy(kwargs["messages"]),
                }
            )
            try:
                candidate = next(pending)
            except StopIteration as exc:
                raise AssertionError("Agent exceeded fixed model call budget") from exc
            if isinstance(candidate, Exception):
                raise candidate
            return deepcopy(candidate)

        monkeypatch.setattr(policy_guardrail, "generate", generate)
        monkeypatch.setattr(llm_agent, "generate", generate)
        return calls

    return install


@pytest.fixture
def retail_environment():
    return get_environment()


@pytest.fixture
def agent(retail_environment):
    return PolicyGuardrailAgent(
        tools=retail_environment.get_tools(),
        domain_policy=retail_environment.get_policy(),
        llm="offline-test-model",
    )


@pytest.mark.parametrize(
    "candidate", [reply("How can I help?"), reply(calls=[lookup("accepted-id")])]
)
def test_legal_reply_is_accepted_without_retry(agent, fixed_model, candidate):
    calls = fixed_model(candidate)
    incoming = UserMessage(role="user", content="Please check my order.")
    accepted, state = agent.generate_next_message(incoming, agent.get_init_state())
    assert len(calls) == 1
    assert calls[0]["call_name"] == "agent_response"
    assert accepted.content == candidate.content
    assert accepted.tool_calls == candidate.tool_calls
    assert state.messages == [incoming, accepted]
    assert len(agent.decision_events[-1]["attempts"]) == 1
    assert not agent.decision_events[-1]["attempts"][0]["violation_codes"]


@pytest.mark.parametrize(
    "rejected",
    [
        reply("I will check.", [lookup("mixed-rejected")]),
        reply(calls=[lookup("multi-a"), lookup("multi-b")]),
        reply("Checking both.", [lookup("both-a"), lookup("both-b")]),
        reply(),
        reply(" \n\t"),
    ],
    ids=["mixed", "multi", "mixed-and-multi", "empty", "blank"],
)
def test_invalid_reply_gets_exactly_one_correction(agent, fixed_model, rejected):
    calls = fixed_model(rejected, reply("Please confirm your request."))
    incoming = UserMessage(role="user", content="Check my order.")
    accepted, state = agent.generate_next_message(incoming, agent.get_init_state())
    assert len(calls) == 2
    assert calls[1]["call_name"] == "policy_guardrail_correction"
    assert accepted.content == "Please confirm your request."
    assert state.messages == [incoming, accepted]
    attempts = agent.decision_events[-1]["attempts"]
    assert len(attempts) == 2
    assert attempts[0]["violation_codes"]
    assert not attempts[1]["violation_codes"]


def test_still_invalid_raises_agent_error_after_two_attempts(agent, fixed_model):
    calls = fixed_model(reply(calls=[lookup("a"), lookup("b")]), reply())
    state = agent.get_init_state()
    incoming = UserMessage(role="user", content="Check my order.")
    with pytest.raises(PolicyGuardrailError) as caught:
        agent.generate_next_message(incoming, state)
    assert isinstance(caught.value, AgentError)
    assert caught.value.reason == "protocol_retry_exhausted"
    assert caught.value.attempt_count == 2
    assert len(calls) == 2
    assert state.messages == [incoming]
    assert agent.decision_events[-1]["accepted"] is None
    assert len(agent.decision_events[-1]["attempts"]) == 2


def test_retry_keeps_history_once_and_drops_rejected_tool_ids(agent, fixed_model):
    prior = [
        UserMessage(role="user", content="Earlier request."),
        reply("Earlier answer."),
    ]
    state = agent.get_init_state(message_history=prior)
    original_system = deepcopy(state.system_messages)
    calls = fixed_model(
        reply("Invalid mixed answer.", [lookup("never-send-this-id")]),
        reply(calls=[lookup("accepted-and-preserved")]),
        reply("Your order has been delivered."),
    )
    incoming = UserMessage(role="user", content="Current request.")
    accepted, state = agent.generate_next_message(incoming, state)
    retry_history = json.dumps([m.model_dump() for m in calls[1]["messages"]])
    assert "never-send-this-id" not in retry_history
    assert retry_history.count("Current request.") == 1
    assert state.system_messages == original_system
    assert [m.content for m in state.messages[:-1]] == [
        "Earlier request.",
        "Earlier answer.",
        "Current request.",
    ]
    assert accepted.tool_calls[0].id == "accepted-and-preserved"
    tool_result = ToolMessage(
        id="accepted-and-preserved", role="tool", content='{"status":"delivered"}'
    )
    final, state = agent.generate_next_message(tool_result, state)
    assert state.messages[-2:] == [tool_result, final]
    assert sum(m is tool_result for m in state.messages) == 1
    next_history = json.dumps([m.model_dump() for m in calls[2]["messages"]])
    assert "never-send-this-id" not in next_history
    assert "accepted-and-preserved" in next_history


@pytest.mark.parametrize("accept_write", [False, True], ids=["no-write", "one-write"])
def test_rejected_retail_write_has_no_side_effects(
    monkeypatch, retail_environment, fixed_model, accept_write
):
    original = RetailTools.exchange_delivered_order_items
    writes = []

    @wraps(original)
    def spy(self, *args, **kwargs):
        writes.append((args, kwargs))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RetailTools, "exchange_delivered_order_items", spy)
    agent = PolicyGuardrailAgent(
        tools=retail_environment.get_tools(),
        domain_policy=retail_environment.get_policy(),
        llm="offline-test-model",
    )
    initial_hash = retail_environment.get_db_hash()
    correction = (
        reply(calls=[exchange("accepted-write")])
        if accept_write
        else reply("No write.")
    )
    calls = fixed_model(
        reply(
            "Not allowed together.",
            [exchange("rejected-write"), lookup("rejected-read")],
        ),
        correction,
    )
    accepted, _ = agent.generate_next_message(
        UserMessage(role="user", content="Yes, exchange only the thermostat."),
        agent.get_init_state(),
    )
    assert len(calls) == 2
    assert writes == []
    assert retail_environment.get_db_hash() == initial_hash
    if accept_write:
        result = retail_environment.get_response(accepted.tool_calls[0])
        assert not result.error
        assert result.id == "accepted-write"
        assert len(writes) == 1
        assert (
            retail_environment.tools.db.orders["#W2378156"].status
            == "exchange requested"
        )
        assert retail_environment.get_db_hash() != initial_hash


def test_provider_exception_is_not_misclassified_as_protocol_retry(agent, fixed_model):
    calls = fixed_model(RuntimeError("offline provider error"))
    with pytest.raises(RuntimeError, match="offline provider error"):
        agent.generate_next_message(
            UserMessage(role="user", content="Hello."), agent.get_init_state()
        )
    assert len(calls) == 1


def test_attempt_ledger_preserves_raw_usage_without_double_counting(agent, fixed_model):
    rejected = reply("Mixed.", [lookup("rejected")]).model_copy(
        update={"cost": 0.01, "generation_time_seconds": 0.5}
    )
    corrected = reply("Corrected.").model_copy(
        update={"cost": 0.02, "generation_time_seconds": 0.75}
    )
    fixed_model(rejected, corrected)
    accepted, _ = agent.generate_next_message(
        UserMessage(role="user", content="Hello."), agent.get_init_state()
    )
    event = agent.decision_events[-1]
    assert [a["candidate"]["cost"] for a in event["attempts"]] == [0.01, 0.02]
    assert [a["candidate"]["usage"]["prompt_tokens"] for a in event["attempts"]] == [
        10,
        10,
    ]
    assert accepted.cost == pytest.approx(0.03)
    assert accepted.usage == {"prompt_tokens": 20, "completion_tokens": 4}
    assert accepted.generation_time_seconds == pytest.approx(1.25)


def test_unknown_usage_and_cost_stay_unknown(agent, fixed_model):
    unknown = reply("Mixed.", [lookup("rejected")]).model_copy(
        update={"cost": None, "usage": None}
    )
    fixed_model(unknown, reply("Corrected."))
    accepted, _ = agent.generate_next_message(
        UserMessage(role="user", content="Hello."), agent.get_init_state()
    )
    assert accepted.cost is None
    assert accepted.usage is None
    assert agent.decision_events[-1]["attempts"][0]["candidate"]["usage"] is None


def test_correction_exception_keeps_partial_audit(agent, fixed_model, tmp_path):
    token = policy_guardrail.llm_log_dir.set(tmp_path)
    fixed_model(
        reply("Mixed.", [lookup("never-execute")]), RuntimeError("offline timeout")
    )
    try:
        with pytest.raises(RuntimeError, match="offline timeout"):
            agent.generate_next_message(
                UserMessage(role="user", content="Hello."), agent.get_init_state()
            )
    finally:
        policy_guardrail.llm_log_dir.reset(token)
    files = list((tmp_path / "policy_guardrail").glob("*.json"))
    assert len(files) == 1
    event = json.loads(files[0].read_text(encoding="utf-8"))
    assert event["status"] == "generation_error"
    assert event["failed_phase"] == "correction"
    assert len(event["attempts"]) == 1
    assert event["attempts"][0]["candidate"]["tool_calls"][0]["id"] == "never-execute"
    assert event["accepted"] is None


def test_prompt_only_ablation_does_not_silently_apply_output_guard(
    retail_environment, fixed_model
):
    candidate = reply("I will look up both.", [lookup("prompt-a"), lookup("prompt-b")])
    calls = fixed_model(candidate)
    agent = PromptOnlyAgent(
        tools=retail_environment.get_tools(),
        domain_policy=retail_environment.get_policy(),
        llm="offline-test-model",
    )
    accepted, _ = agent.generate_next_message(
        UserMessage(role="user", content="Please check."), agent.get_init_state()
    )
    assert len(calls) == 1
    assert accepted.content == candidate.content
    assert accepted.tool_calls == candidate.tool_calls


class FixedRetailUser(HalfDuplexUser):
    """One locally scripted confirmation; no model or external tool access."""

    def get_init_state(self, message_history=None):
        return UserState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message, state):
        answer = UserMessage(
            role="user",
            content="Yes, exchange only the thermostat using my original card.",
        )
        state.messages.append(answer)
        return answer, state


@pytest.mark.parametrize("first_legal_write", [False, True])
def test_orchestrator_failure_preserves_dispatch_boundary_and_original_zero_score(
    monkeypatch, retail_environment, fixed_model, first_legal_write
):
    original = RetailTools.exchange_delivered_order_items
    writes = []

    @wraps(original)
    def spy(self, *args, **kwargs):
        writes.append((args, kwargs))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RetailTools, "exchange_delivered_order_items", spy)
    agent = PolicyGuardrailAgent(
        tools=retail_environment.get_tools(),
        domain_policy=retail_environment.get_policy(),
        llm="offline-test-model",
    )
    responses = (
        [reply(calls=[exchange("first-accepted-write")])] if first_legal_write else []
    )
    responses += [
        reply("Rejected narration.", [exchange("rejected-original")]),
        reply(
            calls=[exchange("rejected-correction-a"), exchange("rejected-correction-b")]
        ),
    ]
    calls = fixed_model(*responses)
    initial_hash = retail_environment.get_db_hash()
    task = get_tasks()[1]
    simulation = Orchestrator(
        domain="retail",
        agent=agent,
        user=FixedRetailUser(),
        environment=retail_environment,
        task=task,
        max_steps=4 if first_legal_write else 2,
    ).run()
    assert simulation.termination_reason == TerminationReason.AGENT_ERROR
    assert (
        simulation.info["policy_guardrail_failure"]["reason"]
        == "protocol_retry_exhausted"
    )
    assert len(calls) == 2 + first_legal_write
    assert len(writes) == int(first_legal_write)
    assert (retail_environment.get_db_hash() != initial_hash) == first_legal_write
    actual_ids = [
        call.id
        for message in simulation.messages
        for call in getattr(message, "tool_calls", None) or []
    ]
    assert actual_ids == (["first-accepted-write"] if first_legal_write else [])
    assert "rejected-" not in json.dumps([m.model_dump() for m in simulation.messages])
    reward = evaluate_simulation(
        simulation=simulation,
        task=task,
        evaluation_type=EvaluationType.ALL,
        solo_mode=False,
        domain="retail",
        communicate_scoring=CommunicateScoring(),
    )
    assert reward.reward == 0.0
    assert "prematurely" in reward.info["note"]


@pytest.mark.parametrize("correction_succeeds", [False, True])
def test_offline_metrics_use_raw_audits_once_and_keep_failed_attempt_cost(
    monkeypatch, agent, fixed_model, tmp_path, correction_succeeds
):
    """Unit fixtures test accounting; these are not benchmark observations."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    metrics = importlib.import_module("retail_guardrail_metrics")
    debug = tmp_path / "artifacts/task_unit/sim_unit/llm_debug"
    token = policy_guardrail.llm_log_dir.set(debug)
    incoming = UserMessage(role="user", content="Unit-test request.")
    fixed_model(
        reply("Mixed.", [lookup("rejected")]),
        reply("Corrected.") if correction_succeeds else reply(),
    )
    accepted = None
    try:
        if correction_succeeds:
            accepted, _ = agent.generate_next_message(incoming, agent.get_init_state())
        else:
            with pytest.raises(PolicyGuardrailError):
                agent.generate_next_message(incoming, agent.get_init_state())
    finally:
        policy_guardrail.llm_log_dir.reset(token)
    sim = {
        "id": "unit",
        "task_id": "unit",
        "trial": 0,
        "duration": 1.0,
        "termination_reason": "user_stop" if correction_succeeds else "agent_error",
        "reward_info": {"reward": float(correction_succeeds)},
        "messages": [incoming.model_dump()]
        + ([accepted.model_dump()] if accepted else []),
    }
    row, agent_ledger, user_ledger = metrics.analyze(
        sim, "unit-test-fixture", 0, tmp_path, "E2"
    )
    assert row["initial"]["decisions"] == row["initial"]["violation_union"] == 1
    assert row["raw_all"]["decisions"] == 2
    assert row["final_executable"]["decisions"] == int(correction_succeeds)
    assert row["final_executable"]["violation_union"] == 0
    assert row["correction_triggers"] == row["extra_returned_model_calls"] == 1
    assert row["correction_accepted"] == int(correction_succeeds)
    assert row["agent_consumption"]["prompt_tokens_known_sum"] == 20
    assert row["agent_consumption"]["completion_tokens_known_sum"] == 4
    assert row["agent_consumption"]["estimated_fee_usd"] is None
    assert row["success"] == correction_succeeds
    summary = metrics.summarize([row], agent_ledger, user_ledger)
    assert summary["initial"]["record_denominator"] == 1
    assert summary["initial"]["records_with_violation"] == 1
    assert summary["final_executable"]["record_denominator"] == int(correction_succeeds)
    assert summary["protocol_retry_exhausted_records"] == int(not correction_succeeds)


def test_infra_artifact_fallback_never_guesses_or_counts_one_folder_twice(
    monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    metrics = importlib.import_module("retail_guardrail_metrics")
    sim = {
        "task_id": "unit",
        "id": "replacement-id",
        "termination_reason": "infrastructure_error",
    }
    first = tmp_path / "artifacts/task_unit/sim_original/llm_debug"
    first.mkdir(parents=True)
    claims = set()
    chosen, info = metrics.resolve_artifact(sim, tmp_path, claims)
    assert chosen == first and info["artifact_id_mismatch"]
    assert info["artifact_resolution"] == "single_infrastructure_fallback"
    chosen, info = metrics.resolve_artifact(sim, tmp_path, claims)
    assert not chosen.exists() and info["resolved_artifact_source"] is None
    assert info["artifact_resolution"] == "already_accounted_artifact"
    second = tmp_path / "artifacts/task_unit/sim_other/llm_debug"
    second.mkdir(parents=True)
    chosen, info = metrics.resolve_artifact(sim, tmp_path, set())
    assert not chosen.exists() and info["resolved_artifact_source"] is None
    assert info["artifact_resolution"] == "ambiguous_multiple_artifacts"
    assert len(info["ambiguous_artifact_sources"]) == 2
