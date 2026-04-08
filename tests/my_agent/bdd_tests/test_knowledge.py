import pytest

from bdd_framework.models import HumanTurn, MetricAssertion, Scenario
from deepeval.metrics.knowledge_retention import KnowledgeRetentionMetric

# Pinned with a stricter threshold for this specific scenario
_knowledge_retention_strict = MetricAssertion(
    name="knowledge_retention_strict",
    metric=KnowledgeRetentionMetric(model="ollama/qwen3.5:9b"),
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
