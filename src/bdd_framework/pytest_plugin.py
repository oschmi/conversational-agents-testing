from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from bdd_framework.models import Scenario
from bdd_framework.registry import RegistryKeyError
from bdd_framework.runner import ScenarioRunner
from bdd_framework.settings import BDDSettings
from bdd_framework.yaml_loader import YAMLSchemaError, load_scenario


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def bdd_settings() -> BDDSettings:
    return BDDSettings()


@pytest.fixture
def run_scenario(bdd_settings: BDDSettings):
    async def _run(scenario: Scenario):
        runner = ScenarioRunner(settings=bdd_settings)
        return await runner.execute(scenario)

    return _run


# ---------------------------------------------------------------------------
# YAML auto-discovery
# ---------------------------------------------------------------------------

def pytest_collect_file(parent: Any, file_path: Path):
    if file_path.suffix == ".yaml" and "bdd_tests" in str(file_path):
        return YamlScenarioFile.from_parent(parent, path=file_path)


class YamlScenarioFile(pytest.File):
    def collect(self):
        try:
            scenario = load_scenario(self.path)
        except (YAMLSchemaError, RegistryKeyError) as exc:
            raise pytest.UsageError(str(exc)) from exc
        yield YamlScenarioItem.from_parent(self, name=scenario.name, scenario=scenario)


class YamlScenarioItem(pytest.Item):
    def __init__(self, *, scenario: Scenario, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._scenario = scenario

    def runtest(self) -> None:
        settings = BDDSettings()
        runner = ScenarioRunner(settings=settings)
        asyncio.get_event_loop().run_until_complete(runner.execute(self._scenario))

    def repr_failure(self, excinfo: Any) -> str:
        return str(excinfo.value)

    def reportinfo(self):
        return self.path, None, f"scenario: {self._scenario.name}"
