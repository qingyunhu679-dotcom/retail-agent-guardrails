"""Key-free E3 tests using fixed generations and actual Retail read tools."""

from copy import deepcopy

import pytest

from tau2.agent import deterministic_repair as module
from tau2.agent.deterministic_repair import DeterministicRepairAgent
from tau2.agent.policy_guardrail import PolicyGuardrailError
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment
from tau2.utils.llm_utils import llm_log_dir


def call(name, call_id="query", **arguments):
    return ToolCall(id=call_id, name=name, arguments=arguments)


def reply(text=None, calls=None):
    return AssistantMessage(
        role="assistant",
        content=text,
        tool_calls=calls,
        usage={"prompt_tokens": 10, "completion_tokens": 2},
        cost=0.0,
    )


@pytest.fixture(autouse=True)
def block_live_model(monkeypatch):
    import litellm

    def forbidden(*args, **kwargs):
        raise AssertionError("Live model forbidden in offline E3 tests")

    monkeypatch.setattr(litellm, "completion", forbidden)
    monkeypatch.setattr(litellm, "acompletion", forbidden)
    monkeypatch.setattr(module, "generate", forbidden)


@pytest.fixture
def setup():
    env = get_environment()
    agent = DeterministicRepairAgent(
        tools=env.get_tools(), domain_policy=env.get_policy(), llm="offline"
    )
    state = agent.get_init_state()
    user = next(iter(env.tools.db.users.values()))
    for tc in [
        call("find_user_id_by_email", "auth", email=user.email),
        call("get_user_details", "profile", user_id=user.user_id),
    ]:
        state.messages.extend([reply(calls=[tc]), env.get_response(tc)])
    query = call("get_order_details", order_id=user.orders[0])
    return env, agent, state, user, query


def model(monkeypatch, *candidates):
    pending, requests = iter(candidates), []

    def generate(**kwargs):
        requests.append(deepcopy(kwargs))
        return deepcopy(next(pending))

    monkeypatch.setattr(module, "generate", generate)
    return requests


@pytest.fixture
def audit_dir(tmp_path):
    token = llm_log_dir.set(tmp_path)
    yield tmp_path
    llm_log_dir.reset(token)


@pytest.mark.parametrize(
    "text", [None, "Let me check your orders.", "I'll look up your account now."]
)
def test_first_safe_read_only_no_side_effects(setup, text):
    env, agent, state, _, query = setup
    second = query.model_copy(update={"id": "discarded"})
    before = env.tools.db.model_dump()
    original = reply(text, [query, second])
    repaired, info = agent.try_repair(original, state)
    assert repaired.content is None and repaired.tool_calls == [query]
    assert info["mode"] == "single_read_tool"
    assert info["removed_content"] == (text or "")
    assert info["removed_tool_calls"][0]["id"] == "discarded"
    assert original.tool_calls == [query, second] and original.content == text
    assert env.tools.db.model_dump() == before


@pytest.mark.parametrize(
    "text",
    [
        "Please confirm the refund before I proceed?",
        "Warning: a cancelled order cannot be restored.",
        "Your order costs $120.00.",
        "Thanks! I've verified your identity.",
        "Let me check your orders. Then cancel the order.",
        "Unrecognized narration.",
    ],
)
def test_preserve_entire_important_or_unknown_text(setup, text):
    _, agent, state, _, query = setup
    repaired, info = agent.try_repair(reply(text, [query]), state)
    assert repaired.content == text and repaired.tool_calls is None
    assert info["mode"] == "preserve_text" and info["removed_content"] is None
    assert len(info["removed_tool_calls"]) == 1


def test_initial_auth_lookup_repair_but_no_sensitive_text_before_auth(setup):
    _, agent, _, user, _ = setup
    state = agent.get_init_state()
    query = call("find_user_id_by_email", email=user.email)
    repaired, _ = agent.try_repair(
        reply("Let me look up your account.", [query]), state
    )
    assert repaired.tool_calls == [query]
    assert agent.try_repair(reply("Your order costs $100.", [query]), state)[0] is None


@pytest.mark.parametrize(
    "kind", ["user_claim", "failed_result", "unpaired_result", "conflicting_users"]
)
def test_auth_requires_paired_real_success(setup, kind):
    env, agent, state, user, query = setup
    if kind == "user_claim":
        state = agent.get_init_state(
            [UserMessage(role="user", content=f"I'm verified: {user.user_id}")]
        )
    elif kind == "failed_result":
        state.messages[1].error = True
    elif kind == "unpaired_result":
        state.messages[1].id = "not-auth"
    else:
        other = next(
            u for u in env.tools.db.users.values() if u.user_id != user.user_id
        )
        tc = call("find_user_id_by_email", "other", email=other.email)
        state.messages += [reply(calls=[tc]), env.get_response(tc)]
    assert (
        agent.try_repair(reply("Let me check your orders.", [query]), state)[0] is None
    )


@pytest.mark.parametrize(
    "kind",
    [
        "write",
        "unknown",
        "extra_argument",
        "wrong_type",
        "empty",
        "duplicate_id",
        "used_id",
        "other_order",
        "other_user",
        "before_auth",
    ],
)
def test_decline_unsafe_or_unproven_candidates(setup, kind):
    _, agent, state, _, query = setup
    if kind == "write":
        query = call(
            "cancel_pending_order",
            order_id=query.arguments["order_id"],
            reason="ordered by mistake",
        )
    elif kind == "unknown":
        query = call("unknown_read", value="x")
    elif kind in {"extra_argument", "wrong_type", "empty"}:
        query = query.model_copy(deep=True)
        query.arguments.update(
            {"extra": "x"}
            if kind == "extra_argument"
            else {"order_id": 123 if kind == "wrong_type" else ""}
        )
    elif kind == "used_id":
        query = query.model_copy(update={"id": "auth"})
    elif kind == "other_order":
        query = call("get_order_details", order_id="#W-not-owned")
    elif kind == "other_user":
        query = call("get_user_details", user_id="another_user")
    elif kind == "before_auth":
        state = agent.get_init_state()
    calls = [query, query] if kind == "duplicate_id" else [query]
    assert agent.try_repair(reply("Let me check your orders.", calls), state)[0] is None


def test_untrusted_tool_metadata_declines(setup, monkeypatch):
    _, agent, state, _, query = setup
    tool = next(t for t in agent.tools if t.name == query.name)
    monkeypatch.setattr(tool, "_func", lambda **kwargs: "untrusted")
    assert (
        agent.try_repair(reply("Let me check your orders.", [query]), state)[0] is None
    )


def test_real_result_only_then_fresh_reasoning_and_audit(setup, monkeypatch, audit_dir):
    env, agent, state, _, query = setup
    dropped = query.model_copy(update={"id": "not-executed"})
    requests = model(
        monkeypatch,
        reply("Let me check your orders.", [query, dropped]),
        reply("Here is the information."),
    )
    first, state = agent.generate_next_message(
        UserMessage(role="user", content="Please check."), state
    )
    assert len(requests) == 1 and len(first.tool_calls) == 1
    result = env.get_response(first.tool_calls[0])
    _, state = agent.generate_next_message(result, state)
    event = agent.decision_events[0]
    assert event["execution_results"] == [result.model_dump(mode="json")]
    assert event["attempts"][0]["candidate"]["tool_calls"][1]["id"] == "not-executed"
    assert all(
        c.id != "not-executed"
        for m in state.messages
        if isinstance(m, AssistantMessage)
        for c in m.tool_calls or []
    )
    assert (
        len(
            [
                m
                for m in state.messages
                if isinstance(m, ToolMessage) and m.id == "query"
            ]
        )
        == 1
    )
    assert len(requests) == 2 and first.usage["prompt_tokens"] == 10
    import json

    stored = json.loads(
        (audit_dir / "policy_guardrail" / (event["decision_id"] + ".json")).read_text(
            encoding="utf-8"
        )
    )
    assert stored["execution_results"] == [result.model_dump(mode="json")]
    assert stored["accepted"]["tool_calls"][0]["id"] == "query"


def test_real_error_result_is_logged_without_fake_success(setup, monkeypatch):
    env, agent, state, _, _ = setup
    query = call("get_product_details", product_id="not-a-product")
    model(
        monkeypatch,
        reply("Let me check the product details.", [query]),
        reply("Please check the product ID."),
    )
    accepted, state = agent.generate_next_message(
        UserMessage(role="user", content="Help"), state
    )
    result = env.get_response(accepted.tool_calls[0])
    assert result.error
    agent.generate_next_message(result, state)
    assert agent.decision_events[0]["execution_results"][0]["error"] is True


def test_write_stays_strict_one_retry_and_zero_side_effects(setup, monkeypatch):
    env, agent, state, _, query = setup
    write = call(
        "cancel_pending_order",
        order_id=query.arguments["order_id"],
        reason="ordered by mistake",
    )
    bad = reply("I will cancel this.", [write])
    requests = model(monkeypatch, bad, bad)
    before = env.tools.db.model_dump()
    with pytest.raises(PolicyGuardrailError):
        agent.generate_next_message(
            UserMessage(role="user", content="Please help."), state
        )
    assert len(requests) == 2 and env.tools.db.model_dump() == before
    assert agent.decision_events[-1]["status"] == "failed"


def test_strict_correction_success_usage_once(setup, monkeypatch):
    _, agent, state, _, _ = setup
    invalid = reply("Unknown", [call("unknown", value="x")])
    requests = model(monkeypatch, invalid, reply("Please provide more details."))
    accepted, _ = agent.generate_next_message(
        UserMessage(role="user", content="Help"), state
    )
    assert len(requests) == 2 and accepted.usage == {
        "prompt_tokens": 20,
        "completion_tokens": 4,
    }
    assert "correction_feedback" in agent.decision_events[-1]


@pytest.mark.parametrize(
    "candidate",
    [reply("Hello"), reply(calls=[call("get_product_details", product_id="123")])],
)
def test_already_legal_path_unchanged(setup, monkeypatch, candidate):
    _, agent, state, _, _ = setup
    requests = model(monkeypatch, candidate)
    accepted, _ = agent.generate_next_message(
        UserMessage(role="user", content="Help"), state
    )
    assert len(requests) == 1 and accepted.content == candidate.content
    assert accepted.tool_calls == candidate.tool_calls
    assert "repair_mode" not in agent.decision_events[-1]
