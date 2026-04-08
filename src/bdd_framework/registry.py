from __future__ import annotations

from typing import Callable

from bdd_framework.models import CallableAssertion, ConversationResult, MetricAssertion, TurnResult

_metric_registry: dict[str, MetricAssertion] = {}
_assertion_registry: dict[str, CallableAssertion] = {}


class RegistryKeyError(KeyError):
    pass


class DuplicateRegistryKeyError(KeyError):
    pass


def register_metric(name: str):
    """Decorator that registers a MetricAssertion factory under a string key."""

    def decorator(fn: Callable[[], MetricAssertion]) -> Callable[[], MetricAssertion]:
        if name in _metric_registry:
            raise DuplicateRegistryKeyError(f"Metric '{name}' is already registered.")
        assertion = fn()
        assertion = assertion.model_copy(update={"name": name})
        _metric_registry[name] = assertion
        return fn

    return decorator


def register_assertion(name: str):
    """Decorator that registers a callable assertion under a string key."""

    def decorator(
        fn: Callable[[TurnResult | ConversationResult], tuple[bool, str]],
    ) -> Callable[[TurnResult | ConversationResult], tuple[bool, str]]:
        if name in _assertion_registry:
            raise DuplicateRegistryKeyError(f"Assertion '{name}' is already registered.")
        _assertion_registry[name] = CallableAssertion(name=name, fn=fn, scope="turn")
        return fn

    return decorator


def resolve(key: str) -> MetricAssertion | CallableAssertion:
    """Resolve a registry key to an Assertion. Raises RegistryKeyError if not found."""
    if key in _metric_registry:
        return _metric_registry[key]
    if key in _assertion_registry:
        return _assertion_registry[key]
    raise RegistryKeyError(
        f"Registry key '{key}' not found. "
        f"Available metrics: {list(_metric_registry)}. "
        f"Available assertions: {list(_assertion_registry)}."
    )
