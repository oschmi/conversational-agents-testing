# bdd-testing

A pytest-compatible BDD testing framework for agentic, multi-turn conversational applications that expose an OpenAI-compatible `/v1/responses` API.

Scenarios are defined in Python (Pydantic) or YAML. Evaluation is performed by two independent LLM-as-a-judge pipelines — **deepeval** and **Langfuse** — both backed by Ollama.

---

## How it works

1. You define a **Scenario**: a list of human turns, each optionally carrying turn-scoped assertions, plus optional conversation-scoped assertions evaluated after all turns complete.
2. The framework drives your agent turn-by-turn over HTTP, chaining the session via `X-Session-Id` and sending the full message history in every request.
3. After each turn (and again after the full conversation), **deepeval** and **Langfuse** evaluate independently. Either pipeline failing the assertion fails the test.
4. On failure, the pytest output includes the assertion name, score, threshold, reason, and — if Langfuse is configured — a direct link to the trace.

---

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally (or remote)
- A conversational agent exposing `POST /v1/responses`
- Optionally: a [Langfuse](https://langfuse.com) instance for tracing

---

## Installation

```bash
pip install -e .
```

---

## Configuration

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

```env
AGENT_BASE_URL=http://localhost:8000
AGENT_MODEL=qwen3.5:9b

DEEPEVAL_JUDGE_BASE_URL=http://localhost:11434
DEEPEVAL_JUDGE_MODEL=qwen3.5:9b

LANGFUSE_JUDGE_BASE_URL=http://localhost:11434
LANGFUSE_JUDGE_MODEL=qwen3.5:9b
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=http://localhost:3000
```

Langfuse tracing is enabled only when all three of `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_SECRET_KEY` are set. If any is absent, Langfuse is silently disabled.

**Precedence**: `.env` < environment variables < `conftest.py` constructor arguments.

---

## Writing scenarios

### Python

```python
# tests/my_agent/bdd_tests/test_example.py
import pytest
from bdd_framework.models import HumanTurn, MetricAssertion, Scenario
from bdd_framework.registry import resolve

contextual_relevancy = resolve("contextual_relevancy")

scenario = Scenario(
    name="product_faq",
    turns=[
        HumanTurn(
            message="What is your return policy?",
            assertions=[contextual_relevancy],
        ),
        HumanTurn(
            message="Does that apply to sale items?",
            assertions=[contextual_relevancy],
        ),
    ],
)

@pytest.mark.asyncio
async def test_product_faq(run_scenario):
    await run_scenario(scenario)
```

### YAML

Place `.yaml` files anywhere inside a `bdd_tests/` directory. pytest discovers them automatically — no Python test file needed.

```yaml
# tests/my_agent/bdd_tests/scenarios/yaml/product_faq.yaml
name: product_faq_relevancy
turns:
  - message: "What is your return policy?"
    assertions:
      - contextual_relevancy
      - no_apology
  - message: "Does that apply to sale items?"
    assertions:
      - contextual_relevancy
assertions:
  - knowledge_retention
```

Assertion values are string keys that resolve to entries in the metric registry.

---

## Registering metrics and assertions

Define named entries in your `metrics/registry.py`. Import this file in `conftest.py` before YAML collection starts.

```python
# tests/my_agent/bdd_tests/metrics/registry.py
from deepeval.metrics import ContextualRelevancyMetric
from bdd_framework.models import MetricAssertion, TurnResult
from bdd_framework.registry import register_metric, register_assertion

@register_metric("contextual_relevancy")
def _():
    return MetricAssertion(
        name="contextual_relevancy",
        metric=ContextualRelevancyMetric(model="ollama/qwen3.5:9b"),
        threshold=0.7,
        scope="turn",
    )

@register_assertion("no_apology")
def assert_no_apology(result: TurnResult) -> tuple[bool, str]:
    passed = "sorry" not in result.agent_response.lower()
    return passed, "Agent should not apologise in this context."
```

```python
# tests/my_agent/bdd_tests/conftest.py
import pytest
import tests.my_agent.bdd_tests.metrics.registry  # noqa: F401

from bdd_framework.settings import BDDSettings

@pytest.fixture(scope="session")
def bdd_settings() -> BDDSettings:
    return BDDSettings()
```

To pin a stricter threshold for one scenario, instantiate a `MetricAssertion` inline:

```python
from deepeval.metrics.knowledge_retention import KnowledgeRetentionMetric

strict = MetricAssertion(
    name="knowledge_retention_strict",
    metric=KnowledgeRetentionMetric(model="ollama/qwen3.5:9b"),
    threshold=0.9,
    scope="conversation",
)
```

---

## Assertion scopes

| Scope | When evaluated | Input to judge |
|---|---|---|
| `"turn"` | After each individual turn | `TurnResult` (single input + response) |
| `"conversation"` | Once, after all turns complete | `ConversationResult` (full transcript) |

---

## Running tests

```bash
# Run all BDD tests
pytest tests/my_agent/bdd_tests/

# Run a specific scenario by name
pytest tests/my_agent/bdd_tests/ -k product_faq

# Run only YAML scenarios
pytest tests/my_agent/bdd_tests/scenarios/yaml/

# Run only Python test files
pytest tests/my_agent/bdd_tests/test_*.py

# Show verbose output
pytest tests/my_agent/bdd_tests/ -v
```

---

## Failure output

```
FAILED tests/my_agent/bdd_tests/scenarios/yaml/product_faq.yaml::product_faq_relevancy
AssertionError: [turn 2] contextual_relevancy: scored 0.45, threshold 0.70: response did not address the question context.
Langfuse trace: http://localhost:3000/trace/abc123
```

All failures from both pipelines are collected before raising, so a single test run surfaces every failing assertion.

---

## Project structure

```
src/
  bdd_framework/
    models.py              # Pydantic domain models
    settings.py            # BDDSettings (Pydantic BaseSettings)
    registry.py            # @register_metric / @register_assertion decorators
    agent_client.py        # HTTP client — session chaining, history management
    runner.py              # ScenarioRunner — orchestrates turns and evaluation
    yaml_loader.py         # YAML → Scenario via registry resolution
    pytest_plugin.py       # pytest fixtures and YAML auto-discovery hook
    evaluators/
      deepeval_evaluator.py
      langfuse_evaluator.py

tests/
  my_agent/
    bdd_tests/
      conftest.py
      metrics/
        registry.py        # register all metrics and assertions here
      scenarios/
        yaml/              # YAML scenarios (auto-discovered)
      test_knowledge.py
      test_relevancy.py
      test_conversational.py
```

---

## Documentation

- [PRD](src/docs/specs/prd.md)
- [Specification](src/docs/specs/specification.md)
- [Architecture (arc42)](src/docs/arc42/architecture.md)
