"""Local Retail protocol experiments; upstream LLMAgent remains the E0 control."""

import json
import os
from pathlib import Path
from uuid import uuid4

from tau2.agent.base_agent import AgentError, ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    SystemMessage,
    UserMessage,
)
from tau2.environment.tool import Tool
from tau2.utils.llm_utils import generate, llm_log_dir

PROTOCOL_INSTRUCTION = (
    "For each turn choose exactly one output mode: non-empty user-facing text "
    "with no tool calls, OR exactly one tool call with no text or narration. "
    "Never bundle tool calls, even for independent read-only queries."
)


class PolicyGuardrailError(AgentError):
    """A bounded protocol correction failed; no rejected calls were executed."""

    def __init__(self, event: dict):
        self.reason = "protocol_retry_exhausted"
        self.decision_id = event["decision_id"]
        self.violation_codes = event["attempts"][-1]["violation_codes"]
        self.attempt_count = len(event["attempts"])
        self.accounting = event["totals"]
        self.event = event
        super().__init__(f"{self.reason}: {', '.join(self.violation_codes)}")


class PromptOnlyAgent(LLMAgent):
    """E1 changes only the initial system prompt; no runtime correction."""

    @property
    def system_prompt(self) -> str:
        return super().system_prompt + "\n\n" + PROTOCOL_INSTRUCTION


def _totals(candidates: list[AssistantMessage]) -> dict:
    """Aggregate attempts without turning unknown usage or cost into zero."""

    def total(field):
        values = [getattr(item, field) for item in candidates]
        return sum(values) if values and all(v is not None for v in values) else None

    usages = [item.usage for item in candidates]
    usage = None
    if usages and all(item is not None for item in usages):
        keys = set().union(*(item.keys() for item in usages))
        usage = {
            key: sum(item[key] for item in usages)
            for key in keys
            if all(isinstance(item.get(key), (int, float)) for item in usages)
        }
    return {
        "cost": total("cost"),
        "usage": usage,
        "generation_time_seconds": total("generation_time_seconds"),
    }


class PolicyGuardrailAgent(LLMAgent):
    """E2 validates before dispatch, with the E0 prompt and one repair attempt."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: str,
        llm_args: dict | None = None,
        additional_stop_tool_names: frozenset[str] = frozenset(),
    ):
        super().__init__(
            tools, domain_policy, llm, llm_args, additional_stop_tool_names
        )
        self.decision_events: list[dict] = []

    @staticmethod
    def validate_candidate(candidate: AssistantMessage) -> list[str]:
        """Return the observed Retail protocol violations, without executing tools."""
        text, count = candidate.has_text_content(), len(candidate.tool_calls or [])
        codes = []
        if text and count:
            codes.append("MIXED_CONTENT_AND_TOOL_CALLS")
        if count > 1:
            codes.append("MULTIPLE_TOOL_CALLS")
        if not text and not count:
            codes.append("EMPTY_MESSAGE")
        return codes

    def _save_event(self, event: dict) -> None:
        """Write one audit per decision; original attempt values stay unaggregated."""
        directory = llm_log_dir.get()
        if directory is None:
            return
        directory = Path(directory) / "policy_guardrail"
        if os.name == "nt" and not str(directory).startswith("\\\\?\\"):
            directory = Path("\\\\?\\" + str(directory.resolve()))
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"{event['decision_id']}.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentState
    ) -> tuple[AssistantMessage, LLMAgentState]:
        """Append input once; only accepted outputs enter the conversation history."""
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("PolicyGuardrailAgent supports text input only")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        event = {
            "decision_id": uuid4().hex,
            "status": "pending",
            "attempts": [],
            "accepted": None,
            "accepted_totals_include_attempts": True,
        }
        self.decision_events.append(event)
        candidates = []
        try:
            for attempt in range(2):
                systems = [item.model_copy(deep=True) for item in state.system_messages]
                if attempt:
                    codes = ", ".join(event["attempts"][-1]["violation_codes"])
                    # Plain-text feedback cannot introduce dangling tool_call IDs.
                    feedback = (
                        f"Your previous candidate was rejected: {codes}; "
                        f"tool_call_count={len(candidates[-1].tool_calls or [])}. "
                        "No proposed tools were executed or narration delivered. "
                        + PROTOCOL_INSTRUCTION
                    )
                    event["correction_feedback"] = feedback
                    if systems:
                        systems[-1].content += "\n\n" + feedback
                    else:
                        systems = [SystemMessage(role="system", content=feedback)]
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
                event["attempts"].append(
                    {
                        "phase": "correction" if attempt else "original",
                        "violation_codes": codes,
                        "candidate": candidate.model_dump(mode="json"),
                    }
                )
                event["totals"] = _totals(candidates)
                self._save_event(event)
                if not codes:
                    accepted = candidate.model_copy(
                        deep=True,
                        update={
                            **event["totals"],
                            "tool_calls": candidate.tool_calls or None,
                        },
                    )
                    event.update(
                        status="accepted", accepted=accepted.model_dump(mode="json")
                    )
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


def _create(agent_class, tools, domain_policy, kwargs):
    return agent_class(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        additional_stop_tool_names=kwargs.get(
            "additional_stop_tool_names", frozenset()
        ),
    )


def create_policy_guardrail_agent(tools, domain_policy, **kwargs):
    """Create E2 without consuming hidden task or evaluation metadata."""
    return _create(PolicyGuardrailAgent, tools, domain_policy, kwargs)


def create_policy_prompt_agent(tools, domain_policy, **kwargs):
    """Create the E1 prompt-only control under the standard factory contract."""
    return _create(PromptOnlyAgent, tools, domain_policy, kwargs)
