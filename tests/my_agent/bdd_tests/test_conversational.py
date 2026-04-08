import pytest

from bdd_framework.models import HumanTurn, Scenario
from bdd_framework.registry import resolve

coherence = resolve("coherence")
knowledge_retention = resolve("knowledge_retention")

scenario = Scenario(
    name="conversational_coherence",
    turns=[
        HumanTurn(message="Tell me about photosynthesis."),
        HumanTurn(message="How does that relate to the carbon cycle?"),
        HumanTurn(message="Can you summarise what we discussed?"),
    ],
    assertions=[coherence, knowledge_retention],
)


@pytest.mark.asyncio
async def test_conversational_coherence(run_scenario):
    await run_scenario(scenario)
