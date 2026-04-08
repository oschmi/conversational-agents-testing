from __future__ import annotations

from deepeval.metrics import AnswerRelevancyMetric, ConversationalGEval
from deepeval.metrics.knowledge_retention.knowledge_retention import KnowledgeRetentionMetric
from deepeval.models import OllamaModel

from bdd_framework.models import MetricAssertion, TurnResult
from bdd_framework.registry import register_assertion, register_metric
from bdd_framework.settings import BDDSettings

_settings = BDDSettings()
_judge = OllamaModel(
    model=_settings.deepeval_judge_model,
    base_url=_settings.deepeval_judge_base_url,
    generation_kwargs={"think": False},
)


@register_metric("contextual_relevancy")
def _():
    return MetricAssertion(
        name="contextual_relevancy",
        metric=AnswerRelevancyMetric(model=_judge),
        threshold=0.7,
        scope="turn",
    )


@register_metric("knowledge_retention")
def _():
    return MetricAssertion(
        name="knowledge_retention",
        metric=KnowledgeRetentionMetric(model=_judge),
        threshold=0.8,
        scope="conversation",
    )


@register_metric("coherence")
def _():
    return MetricAssertion(
        name="coherence",
        metric=ConversationalGEval(
            name="Coherence",
            criteria="The assistant maintains a coherent and consistent tone throughout the conversation.",
            evaluation_steps=[
                "Check that the assistant does not contradict itself across turns.",
                "Verify that responses are contextually grounded in prior turns.",
            ],
            model=_judge,
        ),
        threshold=0.75,
        scope="conversation",
    )


@register_assertion("no_apology")
def assert_no_apology(result: TurnResult) -> tuple[bool, str]:
    passed = "sorry" not in result.agent_response.lower()
    return passed, "Agent should not apologise in this context."
