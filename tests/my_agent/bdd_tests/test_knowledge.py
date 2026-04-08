import pytest

from deepeval.metrics.knowledge_retention.knowledge_retention import KnowledgeRetentionMetric
from deepeval.models import OllamaModel

from bdd_framework.models import HumanTurn, MetricAssertion, Scenario
from bdd_framework.settings import BDDSettings

_settings = BDDSettings()
_judge = OllamaModel(
    model=_settings.deepeval_judge_model,
    base_url=_settings.deepeval_judge_base_url,
    generation_kwargs={"think": False},
)

# Pinned with a stricter threshold for this specific scenario
_knowledge_retention_strict = MetricAssertion(
    name="knowledge_retention_strict",
    metric=KnowledgeRetentionMetric(model=_judge),
    threshold=0.9,
    scope="conversation",
)

scenario = Scenario(
    name="strict_memory_retention",
    turns=[
        HumanTurn(message="My name is Bob and I work in Berlin."),
        HumanTurn(message="Where do I work?"),
        HumanTurn(message="What is my name?"),
    ],
    assertions=[_knowledge_retention_strict],
)


@pytest.mark.asyncio
async def test_strict_memory_retention(run_scenario):
    await run_scenario(scenario)
