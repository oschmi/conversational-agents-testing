import pytest

# Import registry to ensure all metrics and assertions are registered
# before YAML scenarios are collected.
import tests.my_agent.bdd_tests.metrics.registry  # noqa: F401

from bdd_framework.settings import BDDSettings


@pytest.fixture(scope="session")
def bdd_settings() -> BDDSettings:
    return BDDSettings()
