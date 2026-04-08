from __future__ import annotations

from pathlib import Path

import yaml

from bdd_framework.models import Assertion, HumanTurn, Scenario
from bdd_framework.registry import RegistryKeyError, resolve


class YAMLSchemaError(ValueError):
    pass


def load_scenario(path: Path) -> Scenario:
    with path.open() as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise YAMLSchemaError(f"{path}: expected a YAML mapping at the top level.")
    if "name" not in data:
        raise YAMLSchemaError(f"{path}: missing required field 'name'.")
    if "turns" not in data or not isinstance(data["turns"], list):
        raise YAMLSchemaError(f"{path}: missing or invalid 'turns' list.")

    turns = [_parse_turn(t, path) for t in data["turns"]]
    assertions = [_resolve_key(k, path) for k in data.get("assertions", [])]

    return Scenario(name=data["name"], turns=turns, assertions=assertions)


def _parse_turn(turn_data: dict, path: Path) -> HumanTurn:
    if "message" not in turn_data:
        raise YAMLSchemaError(f"{path}: a turn is missing the required 'message' field.")
    assertions = [_resolve_key(k, path) for k in turn_data.get("assertions", [])]
    return HumanTurn(message=turn_data["message"], assertions=assertions)


def _resolve_key(key: str, path: Path) -> Assertion:
    try:
        return resolve(key)
    except RegistryKeyError as exc:
        raise RegistryKeyError(f"{path}: {exc}") from exc
