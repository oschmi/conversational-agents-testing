from __future__ import annotations

from typing import Annotated, Any, Callable, Literal

from pydantic import BaseModel, Field


class TurnResult(BaseModel):
    turn_index: int
    human_message: str
    agent_response: str
    history: list[dict]  # full message array sent in the request


class ConversationResult(BaseModel):
    scenario_name: str
    turns: list[TurnResult]
    session_id: str
    trace_url: str | None = None  # Langfuse trace URL, set after execution


class MetricAssertion(BaseModel):
    type: Literal["metric"] = "metric"
    name: str  # registry key or display name for failure messages
    metric: Any  # any deepeval BaseMetric instance
    threshold: float
    scope: Literal["turn", "conversation"]


class CallableAssertion(BaseModel):
    type: Literal["callable"] = "callable"
    name: str  # registry key or display name for failure messages
    fn: Callable[[TurnResult | ConversationResult], tuple[bool, str]]
    scope: Literal["turn", "conversation"]

    model_config = {"arbitrary_types_allowed": True}


Assertion = Annotated[
    MetricAssertion | CallableAssertion,
    Field(discriminator="type"),
]


class HumanTurn(BaseModel):
    message: str
    assertions: list[Assertion] = []


class Scenario(BaseModel):
    name: str
    turns: list[HumanTurn]
    assertions: list[Assertion] = []  # conversation-scoped
