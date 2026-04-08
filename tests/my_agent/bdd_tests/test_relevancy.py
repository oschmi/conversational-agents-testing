import pytest

from bdd_framework.models import HumanTurn, Scenario
from tests.my_agent.bdd_tests.metrics.registry import (  # noqa: F401 — ensure registered
    assert_no_apology,
)
from bdd_framework.registry import resolve

contextual_relevancy = resolve("contextual_relevancy")
no_apology = resolve("no_apology")

scenario = Scenario(
    name="product_faq_relevancy_python",
    turns=[
        HumanTurn(
            message="What is your return policy?",
            assertions=[contextual_relevancy, no_apology],
        ),
        HumanTurn(
            message="Does that apply to sale items?",
            assertions=[contextual_relevancy],
        ),
    ],
)


@pytest.mark.asyncio
async def test_product_faq_relevancy(run_scenario):
    await run_scenario(scenario)
