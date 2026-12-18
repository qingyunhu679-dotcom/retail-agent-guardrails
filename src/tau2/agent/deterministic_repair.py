"""E3: conservative read-action repair, with frozen E2 as the fallback."""

import json
import re
from uuid import uuid4

from pydantic import ValidationError

from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgentState
from tau2.agent.policy_guardrail import (
    PROTOCOL_INSTRUCTION,
    PolicyGuardrailAgent,
    PolicyGuardrailError,
    _create,
    _totals,
)
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolMessage,
    UserMessage,
)
from tau2.environment.toolkit import ToolType
from tau2.utils.llm_utils import generate

READ_ONLY_TOOLS = frozenset(
    {
        "find_user_id_by_email",
        "find_user_id_by_name_zip",
        "get_user_details",
        "get_order_details",
        "get_product_details",
    }
)
AUTH_TOOLS = frozenset({"find_user_id_by_email", "find_user_id_by_name_zip"})
# Whole-message grammar: no facts, names, numbers, questions, warnings or promises.
NARRATION_WORDS = frozenset(
    "the your both available details of for on account accounts product products "
    "order orders item items option options each replacement and now first "
    "information".split()
)


def is_disposable_narration(text: str) -> bool:
    """Recognize only a short, generic query announcement; unknown text stays."""
    match = re.fullmatch(
        r"(?:now )?(?:let me|i'll|i will) "
        r"(?:look up|check|retrieve|fetch|pull up|look at) ([a-z ]+)[.]?",
        text.strip().lower(),
    )
    return bool(match and set(match[1].split()) <= NARRATION_WORDS)


def identity_context(messages):
    """Use paired successful runtime results, never user claims or hidden tasks."""
    calls, identities, profiles = {}, set(), []
    for message in messages:
        if isinstance(message, AssistantMessage):
            calls.update({call.id: call for call in message.tool_calls or []})
        elif isinstance(message, ToolMessage):
            call = calls.pop(message.id, None)
            if not call or message.error or message.execution_status != "executed":
                continue
            try:
                value = json.loads(message.content)
            except (ValueError, TypeError):
                value = message.content
            if call.name in AUTH_TOOLS and isinstance(value, str):
                if re.fullmatch(r"[A-Za-z0-9_]+", value):
                    identities.add(value)
            elif call.name == "get_user_details" and isinstance(value, dict):
                profiles.append((call.arguments.get("user_id"), value))
    if len(identities) != 1:
        return None, set(), len(identities) > 1
    uid = next(iter(identities))
    orders = {
        order
        for requested, profile in profiles
        if requested == profile.get("user_id") == uid
        for order in profile.get("orders", [])
        if isinstance(order, str)
    }
    return uid, orders, False


class DeterministicRepairAgent(PolicyGuardrailAgent):
    """Repair eligible read-only violations before using E2's bounded retry."""

    def try_repair(self, candidate, state) -> tuple[AssistantMessage | None, dict]:
        """Produce one legal action or decline; never execute a proposed tool."""
        details = {"mode": "not_repaired", "reason": "ineligible"}
        calls = candidate.tool_calls or []
        tools = {tool.name: tool for tool in self.tools}
        used_ids = {
            call.id
            for message in state.messages
            if isinstance(message, AssistantMessage)
            for call in message.tool_calls or []
        }
        ids = [call.id for call in calls]
        if (
            not calls
            or len(set(ids)) != len(ids)
            or any(not call_id.strip() or call_id in used_ids for call_id in ids)
        ):
            return None, {**details, "reason": "invalid_or_reused_call_ids"}
        uid, orders, conflict = identity_context(state.messages)
        if conflict:
            return None, {**details, "reason": "conflicting_authenticated_users"}
        for call in calls:
            tool = tools.get(call.name)
            function = getattr(tool, "_func", None)
            if (
                call.name not in READ_ONLY_TOOLS
                or call.requestor != "assistant"
                or getattr(function, "__tool_type__", None) != ToolType.READ
                or getattr(function, "__mutates_state__", None) is not False
            ):
                return None, {**details, "reason": "not_whitelisted_nonmutating_read"}
            try:
                if set(call.arguments) != set(tool.params.model_fields):
                    raise ValueError("Unexpected/missing fields")
                tool.params.model_validate(call.arguments, strict=True)
                if any(
                    not isinstance(v, str) or not v.strip()
                    for v in call.arguments.values()
                ):
                    raise ValueError("Empty/non-string argument")
            except (ValidationError, ValueError, TypeError):
                return None, {**details, "reason": "invalid_tool_arguments"}
            if call.name in AUTH_TOOLS:
                eligible = uid is None and len(calls) == 1
            elif call.name == "get_user_details":
                eligible = uid is not None and call.arguments["user_id"] == uid
            elif call.name == "get_order_details":
                eligible = uid is not None and call.arguments["order_id"] in orders
            else:
                eligible = uid is not None
            if not eligible:
                return None, {**details, "reason": "identity_or_order_scope_not_proven"}
        text = candidate.content or ""
        if not text.strip() or is_disposable_narration(text):
            accepted = candidate.model_copy(
                deep=True, update={"content": None, "tool_calls": [calls[0]]}
            )
            details = {
                "mode": "single_read_tool",
                "reason": "generic_narration_or_no_text_first_safe_read_only",
                "removed_content": text,
                "removed_tool_calls": [call.model_dump() for call in calls[1:]],
            }
        else:
            if uid is None:
                return None, {
                    **details,
                    "reason": "substantive_text_requires_authenticated_context",
                }
            accepted = candidate.model_copy(deep=True, update={"tool_calls": None})
            details = {
                "mode": "preserve_text",
                "reason": "substantive_or_unknown_text_kept_queries_not_executed",
                "removed_content": None,
                "removed_tool_calls": [call.model_dump() for call in calls],
            }
        assert not self.validate_candidate(accepted)
        return accepted, details

    def _record_results(self, messages):
        """Attach real incoming tool results to the accepted decision's audit."""
        for message in messages:
            if not isinstance(message, ToolMessage):
                continue
            for event in reversed(self.decision_events):
                accepted = event.get("accepted") or {}
                if any(c["id"] == message.id for c in accepted.get("tool_calls") or []):
                    results = event.setdefault("execution_results", [])
                    if not any(r["id"] == message.id for r in results):
                        results.append(message.model_dump(mode="json"))
                    self._save_event(event)
                    break

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentState
    ) -> tuple[AssistantMessage, LLMAgentState]:
        """E2's loop is local to E3 so archived E2 source/behavior stays intact."""
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("DeterministicRepairAgent supports text input only")
        incoming = (
            message.tool_messages
            if isinstance(message, MultiToolMessage)
            else [message]
        )
        self._record_results(incoming)
        state.messages.extend(incoming)
        event = {
            "decision_id": uuid4().hex,
            "status": "pending",
            "attempts": [],
            "accepted": None,
            "accepted_totals_include_attempts": True,
            "execution_results": [],
            "strategy": "E3",
        }
        self.decision_events.append(event)
        candidates = []
        try:
            for attempt in range(2):
                systems = [m.model_copy(deep=True) for m in state.system_messages]
                if attempt:
                    codes = ", ".join(event["attempts"][-1]["violation_codes"])
                    feedback = (
                        f"Your previous candidate was rejected: {codes}; "
                        f"tool_call_count={len(candidates[-1].tool_calls or [])}. "
                        "No proposed tools were executed or narration delivered. "
                        + PROTOCOL_INSTRUCTION
                    )
                    event["correction_feedback"] = feedback
                    systems[-1].content += "\n\n" + feedback
                candidate = generate(
                    model=self.llm,
                    tools=self.tools,
                    messages=systems + state.messages,
                    call_name="policy_guardrail_correction"
                    if attempt
                    else "agent_response",
                    **self.llm_args,
                )
                candidates.append(candidate)
                codes = self.validate_candidate(candidate)
                repaired, details = (
                    self.try_repair(candidate, state) if codes else (None, None)
                )
                event["attempts"].append(
                    {
                        "phase": "correction" if attempt else "original",
                        "violation_codes": codes,
                        "candidate": candidate.model_dump(mode="json"),
                        "deterministic_repair": details,
                    }
                )
                event["totals"] = _totals(candidates)
                self._save_event(event)
                if not codes or repaired is not None:
                    accepted = (repaired or candidate).model_copy(
                        deep=True, update={**event["totals"]}
                    )
                    accepted.tool_calls = accepted.tool_calls or None
                    assert not self.validate_candidate(accepted)
                    event.update(
                        status="accepted", accepted=accepted.model_dump(mode="json")
                    )
                    if repaired is not None:
                        event["repair_mode"] = details["mode"]
                    state.messages.append(accepted)
                    return accepted, state
            event.update(status="failed", reason="protocol_retry_exhausted")
            raise PolicyGuardrailError(event)
        except PolicyGuardrailError:
            raise
        except Exception as exc:
            event.update(
                status="generation_error",
                error_type=type(exc).__name__,
                failed_phase="correction" if attempt else "original",
            )
            raise
        finally:
            try:
                self._save_event(event)
            except OSError as exc:
                event["audit_error_type"] = type(exc).__name__
                if event["status"] != "generation_error":
                    raise


def create_deterministic_repair_agent(tools, domain_policy, **kwargs):
    """Standard factory, without access to hidden task/evaluation answers."""
    return _create(DeterministicRepairAgent, tools, domain_policy, kwargs)
