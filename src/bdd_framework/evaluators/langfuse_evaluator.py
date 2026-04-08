from __future__ import annotations

from langfuse import Langfuse
from langfuse.model import InitialScore

from bdd_framework.models import (
    CallableAssertion,
    ConversationResult,
    MetricAssertion,
    TurnResult,
)
from bdd_framework.settings import BDDSettings

AssertionResult = tuple[str, bool, str]  # (name, passed, reason)


class _NoOpEvaluator:
    """Returned when Langfuse is not configured. All methods are no-ops."""

    async def open_trace(self, scenario_name: str) -> None:
        pass

    async def open_span(self, turn_result: TurnResult) -> None:
        pass

    async def close_span(self) -> None:
        pass

    async def evaluate_turn(self, turn_result: TurnResult, assertions: list) -> list:
        return []

    async def evaluate_conversation(self, conv_result: ConversationResult, assertions: list) -> list:
        return []

    async def close_trace(self) -> None:
        pass

    @property
    def trace_url(self) -> str | None:
        return None


class _LangfuseEvaluator:
    def __init__(self, settings: BDDSettings) -> None:
        self._settings = settings
        self._client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        self._trace = None
        self._span = None

    async def open_trace(self, scenario_name: str) -> None:
        self._trace = self._client.trace(name=scenario_name)

    async def open_span(self, turn_result: TurnResult) -> None:
        if self._trace is None:
            return
        self._span = self._trace.span(
            name=f"turn_{turn_result.turn_index}",
            input=turn_result.human_message,
            output=turn_result.agent_response,
        )

    async def close_span(self) -> None:
        if self._span is not None:
            self._span.end()
            self._span = None

    async def evaluate_turn(
        self,
        turn_result: TurnResult,
        assertions: list[MetricAssertion | CallableAssertion],
    ) -> list[AssertionResult]:
        results: list[AssertionResult] = []
        for assertion in assertions:
            if assertion.scope != "turn":
                continue
            result = await self._evaluate_one(assertion, turn_result)
            results.append(result)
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
            result = await self._evaluate_one(assertion, conv_result)
            results.append(result)
        return results

    async def _evaluate_one(
        self,
        assertion: MetricAssertion | CallableAssertion,
        result: TurnResult | ConversationResult,
    ) -> AssertionResult:
        if isinstance(assertion, CallableAssertion):
            passed, reason = assertion.fn(result)
            return assertion.name, passed, reason

        # MetricAssertion — run Langfuse LLM-as-a-judge
        assert isinstance(assertion, MetricAssertion)
        prompt = self._build_judge_prompt(assertion, result)

        generation = self._trace.generation(
            name=f"judge_{assertion.name}",
            model=self._settings.langfuse_judge_model,
            model_parameters={"temperature": 0},
            input=prompt,
        ) if self._trace else None

        response = await self._call_ollama(prompt)
        score, reason = self._parse_judge_response(response, assertion.threshold)

        if generation:
            generation.end(output=response)

        if self._trace:
            self._trace.score(
                name=assertion.name,
                value=score,
                comment=reason,
            )

        passed = score >= assertion.threshold
        if not passed:
            reason = f"scored {score:.2f}, threshold {assertion.threshold:.2f}: {reason}"
        return assertion.name, passed, reason

    def _build_judge_prompt(
        self,
        assertion: MetricAssertion,
        result: TurnResult | ConversationResult,
    ) -> str:
        if isinstance(result, TurnResult):
            return (
                f"Evaluate the following assistant response on the criterion: "
                f"{assertion.metric.__class__.__name__}.\n\n"
                f"User: {result.human_message}\n"
                f"Assistant: {result.agent_response}\n\n"
                f"Score from 0.0 to 1.0. Reply with: SCORE: <float>\\nREASON: <one sentence>"
            )
        conversation = "\n".join(
            f"User: {t.human_message}\nAssistant: {t.agent_response}"
            for t in result.turns
        )
        return (
            f"Evaluate the following conversation on the criterion: "
            f"{assertion.metric.__class__.__name__}.\n\n"
            f"{conversation}\n\n"
            f"Score from 0.0 to 1.0. Reply with: SCORE: <float>\\nREASON: <one sentence>"
        )

    async def _call_ollama(self, prompt: str) -> str:
        import httpx

        payload = {
            "model": self._settings.langfuse_judge_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self._settings.langfuse_judge_base_url}/api/generate",
                json=payload,
            )
        response.raise_for_status()
        return response.json().get("response", "")

    def _parse_judge_response(self, response: str, threshold: float) -> tuple[float, str]:
        score = threshold  # fallback: assume passing
        reason = ""
        for line in response.splitlines():
            if line.startswith("SCORE:"):
                try:
                    score = float(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            if line.startswith("REASON:"):
                reason = line.split(":", 1)[1].strip()
        return score, reason

    async def close_trace(self) -> None:
        if self._trace:
            self._client.flush()

    @property
    def trace_url(self) -> str | None:
        if self._trace and self._settings.langfuse_host:
            return f"{self._settings.langfuse_host}/trace/{self._trace.id}"
        return None


def make_langfuse_evaluator(settings: BDDSettings) -> _LangfuseEvaluator | _NoOpEvaluator:
    if settings.langfuse_enabled:
        return _LangfuseEvaluator(settings)
    return _NoOpEvaluator()
