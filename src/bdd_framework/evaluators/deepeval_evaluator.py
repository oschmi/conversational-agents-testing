from __future__ import annotations

import asyncio

from deepeval.test_case import ConversationalTestCase, LLMTestCase, Turn

from bdd_framework.models import (
    CallableAssertion,
    ConversationResult,
    MetricAssertion,
    TurnResult,
)
from bdd_framework.settings import BDDSettings


class JudgeConnectionError(Exception):
    pass


AssertionResult = tuple[str, bool, str]  # (name, passed, reason)


class DeepEvalEvaluator:
    def __init__(self, settings: BDDSettings) -> None:
        self._settings = settings

    async def evaluate_turn(
        self,
        turn_result: TurnResult,
        assertions: list[MetricAssertion | CallableAssertion],
    ) -> list[AssertionResult]:
        results: list[AssertionResult] = []
        for assertion in assertions:
            if assertion.scope != "turn":
                continue
            results.append(await self._evaluate_one(assertion, turn_result))
        return results

    async def evaluate_conversation(
        self,
        conv_result: ConversationResult,
        assertions: list[MetricAssertion | CallableAssertion],
    ) -> list[AssertionResult]:
        results: list[AssertionResult] = []
        for assertion in assertions:
            if assertion.scope != "conversation":
                continue
            results.append(await self._evaluate_one(assertion, conv_result))
        return results

    async def _evaluate_one(
        self,
        assertion: MetricAssertion | CallableAssertion,
        result: TurnResult | ConversationResult,
    ) -> AssertionResult:
        if isinstance(assertion, CallableAssertion):
            passed, reason = assertion.fn(result)
            return assertion.name, passed, reason

        # MetricAssertion — build the appropriate deepeval test case
        # metric.measure() is synchronous and blocking; run in a thread to avoid
        # blocking the asyncio event loop during Ollama LLM calls.
        try:
            metric = assertion.metric
            if assertion.scope == "turn" and isinstance(result, TurnResult):
                test_case = LLMTestCase(
                    input=result.human_message,
                    actual_output=result.agent_response,
                )
                await asyncio.to_thread(metric.measure, test_case)
            else:
                # Conversation-scoped: build ConversationalTestCase from full history
                assert isinstance(result, ConversationResult)
                turns = [
                    Turn(role=msg["role"], content=msg["content"])
                    for turn in result.turns
                    for msg in [
                        {"role": "user", "content": turn.human_message},
                        {"role": "assistant", "content": turn.agent_response},
                    ]
                ]
                test_case = ConversationalTestCase(turns=turns)
                await asyncio.to_thread(metric.measure, test_case)
        except Exception as exc:
            if "connection" in str(exc).lower() or "timeout" in str(exc).lower():
                raise JudgeConnectionError(
                    f"deepeval judge unreachable for assertion '{assertion.name}': {exc}"
                ) from exc
            raise

        passed = metric.score >= assertion.threshold
        reason = metric.reason or ""
        if not passed:
            reason = f"scored {metric.score:.2f}, threshold {assertion.threshold:.2f}: {reason}"
        return assertion.name, passed, reason
