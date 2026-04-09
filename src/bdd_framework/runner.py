from __future__ import annotations

import asyncio

from bdd_framework.agent_client import AgentClient
from bdd_framework.evaluators.deepeval_evaluator import AssertionResult, DeepEvalEvaluator
from bdd_framework.evaluators.langfuse_evaluator import make_langfuse_evaluator
from bdd_framework.models import ConversationResult, Scenario
from bdd_framework.settings import BDDSettings


class ScenarioRunner:
    def __init__(self, settings: BDDSettings) -> None:
        self._settings = settings
        self._deepeval = DeepEvalEvaluator(settings)
        self._langfuse = make_langfuse_evaluator(settings)

    async def execute(self, scenario: Scenario, session_id: str | None = None) -> ConversationResult:
        client = AgentClient(self._settings)
        await self._langfuse.open_trace(scenario.name, session_id=session_id)

        failures: list[tuple[str, AssertionResult]] = []  # (scope_label, result)
        turn_results = []

        for index, turn in enumerate(scenario.turns):
            turn_result = await client.send_turn(turn.message, index)
            turn_results.append(turn_result)

            await self._langfuse.open_span(turn_result)

            scope_label = f"turn {index + 1}"
            de_results, lf_results = await asyncio.gather(
                self._deepeval.evaluate_turn(turn_result, turn.assertions),
                self._langfuse.evaluate_turn(turn_result, turn.assertions),
            )

            for name, passed, reason in de_results + lf_results:
                if not passed:
                    failures.append((scope_label, (name, passed, reason)))

            await self._langfuse.close_span()

        conv_result = ConversationResult(
            scenario_name=scenario.name,
            turns=turn_results,
            session_id=client.session_id or "",
        )

        de_conv, lf_conv = await asyncio.gather(
            self._deepeval.evaluate_conversation(conv_result, scenario.assertions),
            self._langfuse.evaluate_conversation(conv_result, scenario.assertions),
        )

        for name, passed, reason in de_conv + lf_conv:
            if not passed:
                failures.append(("conversation", (name, passed, reason)))

        await self._langfuse.close_trace()
        conv_result = conv_result.model_copy(update={"trace_url": self._langfuse.trace_url})

        if failures:
            raise AssertionError(self._format_failures(failures, conv_result.trace_url))

        return conv_result

    def _format_failures(
        self,
        failures: list[tuple[str, AssertionResult]],
        trace_url: str | None,
    ) -> str:
        lines = [
            f"[{scope}] {name}: {reason}"
            for scope, (name, _passed, reason) in failures
        ]
        if trace_url:
            lines.append(f"Langfuse trace: {trace_url}")
        return "\n".join(lines)
