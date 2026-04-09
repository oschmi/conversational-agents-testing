from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import pytest

from bdd_framework.models import Scenario
from bdd_framework.registry import RegistryKeyError
from bdd_framework.runner import ScenarioRunner
from bdd_framework.settings import BDDSettings
from bdd_framework.yaml_loader import YAMLSchemaError, load_scenario

# One session ID shared across the entire pytest invocation.
_pytest_session_id: str | None = None


def pytest_sessionstart(session: Any) -> None:
    global _pytest_session_id
    _pytest_session_id = str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def bdd_settings() -> BDDSettings:
    return BDDSettings()


@pytest.fixture(scope="session")
def bdd_session_id() -> str:
    return _pytest_session_id or str(uuid.uuid4())


@pytest.fixture
def run_scenario(bdd_settings: BDDSettings, bdd_session_id: str):
    async def _run(scenario: Scenario):
        runner = ScenarioRunner(settings=bdd_settings)
        return await runner.execute(scenario, session_id=bdd_session_id)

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
        asyncio.run(runner.execute(self._scenario, session_id=_pytest_session_id))

    def repr_failure(self, excinfo: Any) -> str:
        return str(excinfo.value)

    def reportinfo(self):
        return self.path, None, f"scenario: {self._scenario.name}"
