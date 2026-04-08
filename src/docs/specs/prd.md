# PRD: BDD Testing Framework for Agentic Multi-Turn Conversational Applications

## Overview

A pytest-compatible BDD testing framework for evaluating agentic, multi-turn conversational applications that expose an OpenAI-compatible `/v1/responses` API. Scenarios are defined in Python using Pydantic data structures. Evaluation is performed by two independent LLM-as-a-judge pipelines — deepeval and Langfuse — both backed by Ollama endpoints.

---

## Goals

- Enable deterministic, non-flaky BDD scenario tests for conversational agents.
- Support evaluation of single turns and full conversations via independent assertions.
- Run deepeval and Langfuse evaluations in parallel; each independently determines pass/fail.
- Provide reusable, composable metric definitions pinnable to specific scenarios.
- Integrate naturally with pytest: fixtures, conftest, parametrize, markers.

## Non-Goals

- Mocking or simulating agent state (framework only observes HTTP responses).
- Comparing deepeval vs Langfuse scores to produce a combined verdict.
- Supporting non-Ollama judge backends in the initial version.

---

## Core Concepts

| Concept | Description |
|---|---|
| **Scenario** | A named multi-turn conversation with a list of human turns and a list of assertions. |
| **HumanTurn** | A single user message sent to the agent. |
| **TurnResult** | The agent's response to a single turn, including full conversation history up to that point. |
| **ConversationResult** | The complete transcript of all turns in a scenario. |
| **Assertion** | A binding of a metric (deepeval or Langfuse) or a callable to a scope (`turn` or `conversation`). |
| **Metric** | A reusable deepeval metric instance or Langfuse evaluator config, with a score threshold. |
| **Session** | An agent session tracked via `X-Session-Id` header; state is opaque to the framework. |

---

## Data Model

```python
# Reusable metric wrapper
class MetricAssertion(BaseModel):
    metric: Any                  # any deepeval BaseMetric instance
    threshold: float             # minimum passing score
    scope: Literal["turn", "conversation"]

# Custom callable assertion
class CallableAssertion(BaseModel):
    fn: Callable[[TurnResult | ConversationResult], tuple[bool, str]]
    scope: Literal["turn", "conversation"]

Assertion = MetricAssertion | CallableAssertion

# A single human turn
class HumanTurn(BaseModel):
    message: str
    assertions: list[Assertion] = []   # turn-scoped assertions for this specific turn

# Top-level scenario
class Scenario(BaseModel):
    name: str
    turns: list[HumanTurn]
    assertions: list[Assertion] = []   # conversation-scoped assertions evaluated after all turns
```

### TurnResult and ConversationResult

```python
class TurnResult(BaseModel):
    turn_index: int
    human_message: str
    agent_response: str
    history: list[dict]              # full message array sent in the request

class ConversationResult(BaseModel):
    scenario_name: str
    turns: list[TurnResult]
    session_id: str
```

---

## Agent Protocol

The framework drives the agent over HTTP:

- **Endpoint**: `POST /v1/responses` (configurable via settings)
- **Session chaining**: The agent returns an `X-Session-Id` header on the first turn; the framework sends it back on all subsequent turns.
- **Message history**: The framework maintains the full message array and includes it in every request body, regardless of session state.
- **Request shape** (OpenAI-compatible):

```json
{
  "model": "<model>",
  "input": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "<current turn>"}
  ]
}
```

---

## Evaluation Flow

For each scenario:

1. Execute turns sequentially, chaining via `X-Session-Id` and accumulated message history.
2. After each turn, collect `TurnResult`.
3. Run all `turn`-scoped assertions for that turn (deepeval and Langfuse independently).
4. After all turns, build `ConversationResult`.
5. Run all `conversation`-scoped assertions (deepeval and Langfuse independently).
6. Each assertion produces `(passed: bool, reason: str)`.
7. pytest marks the test failed if **any** assertion from either pipeline fails.

Deepeval and Langfuse evaluations run concurrently (asyncio). Their verdicts are independent — a failure in either pipeline fails the test.

---

## Non-Flakiness Strategy

- All judge LLMs (deepeval and Langfuse) called with `temperature=0`.
- All `MetricAssertion` thresholds are explicit floats (no implicit defaults).
- No retries on judge calls; deterministic by construction.

---

## Configuration

Configuration follows a strict precedence: `.env` → Pydantic Settings → `conftest.py` overrides.

```env
# .env
AGENT_BASE_URL=http://localhost:11434
AGENT_MODEL=qwen3.5:9b

DEEPEVAL_JUDGE_BASE_URL=http://localhost:11434
DEEPEVAL_JUDGE_MODEL=qwen3.5:9b

LANGFUSE_BASE_URL=http://localhost:11434
LANGFUSE_JUDGE_MODEL=qwen3.5:9b
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=http://localhost:3000

DEFAULT_SCORE_THRESHOLD=0.7
```

```python
# Pydantic Settings model
class BDDSettings(BaseSettings):
    agent_base_url: str
    agent_model: str
    deepeval_judge_base_url: str
    deepeval_judge_model: str
    langfuse_base_url: str
    langfuse_judge_model: str
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_host: str
    default_score_threshold: float = 0.7

    model_config = SettingsConfigDict(env_file=".env")
```

```python
# conftest.py — override for a specific test module
@pytest.fixture(scope="session")
def bdd_settings():
    return BDDSettings(agent_model="mistral")  # override one field
```

---

## Folder Structure

```
tests/
  my_agent/
    bdd_tests/
      conftest.py              # fixtures: bdd_settings, agent_client, judge_clients
      test_knowledge.py        # scenario tests using KnowledgeRetentionMetric
      test_relevancy.py        # scenario tests using ContextualRelevancy
      test_conversational.py   # scenario tests using ConversationalGEval
      scenarios/
        knowledge_scenarios.py # reusable Scenario definitions (Python)
        relevancy_scenarios.py
        yaml/                  # YAML scenarios auto-discovered by pytest
          product_faq.yaml
          memory_retention.yaml
      metrics/
        registry.py            # @register_metric / @register_assertion decorators + all registrations
        shared_metrics.py      # reusable MetricAssertion instances

src/
  bdd_framework/
    models.py                  # Pydantic: Scenario, HumanTurn, Assertion, TurnResult, ConversationResult
    settings.py                # BDDSettings (Pydantic BaseSettings)
    agent_client.py            # HTTP client: drives /v1/responses, manages session + history
    runner.py                  # Scenario execution loop
    registry.py                # Global metric + callable registries
    yaml_loader.py             # Loads and validates YAML scenarios against Pydantic models
    evaluators/
      deepeval_evaluator.py    # wraps deepeval metric.measure(), posts to deepeval
      langfuse_evaluator.py    # traces turns, posts Langfuse LLM-as-a-judge scores
    pytest_plugin.py           # pytest fixtures, assertion helpers, YAML auto-discovery hook
```

---

## Example Scenarios

### ContextualRelevancy

```python
# metrics/shared_metrics.py
from deepeval.metrics import ContextualRelevancyMetric

contextual_relevancy = MetricAssertion(
    metric=ContextualRelevancyMetric(threshold=0.7, model="ollama/qwen3.5:9b"),
    threshold=0.7,
    scope="turn",
)
```

```python
# test_relevancy.py
scenario = Scenario(
    name="product_faq_relevancy",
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
```

### KnowledgeRetentionMetric

```python
# Pinned threshold (stricter than shared default) for this scenario
knowledge_retention = MetricAssertion(
    metric=KnowledgeRetentionMetric(threshold=0.8, model="ollama/qwen3.5:9b"),
    threshold=0.8,
    scope="conversation",
)

scenario = Scenario(
    name="multi_turn_memory",
    turns=[
        HumanTurn(message="My name is Alice and I prefer metric units."),
        HumanTurn(message="What is 5 miles in my preferred unit?"),
    ],
    assertions=[knowledge_retention],
)
```

### ConversationalGEval

```python
from deepeval.metrics import ConversationalGEval

coherence = MetricAssertion(
    metric=ConversationalGEval(
        name="Coherence",
        criteria="The assistant maintains a coherent and consistent tone throughout the conversation.",
        evaluation_steps=[
            "Check that the assistant does not contradict itself across turns.",
            "Verify that responses are contextually grounded in prior turns.",
        ],
        model="ollama/qwen3.5:9b",
        threshold=0.75,
    ),
    threshold=0.75,
    scope="conversation",
)
```

### Custom Callable Assertion

```python
def assert_no_apology(result: TurnResult) -> tuple[bool, str]:
    passed = "sorry" not in result.agent_response.lower()
    return passed, "Agent should not apologise in this context."

scenario = Scenario(
    name="confident_responses",
    turns=[
        HumanTurn(
            message="Can you help me debug this?",
            assertions=[
                CallableAssertion(fn=assert_no_apology, scope="turn"),
            ],
        ),
    ],
)
```

---

## YAML Scenarios

### Registry

Developers register metrics and callables by name so non-developers can reference them from YAML.

```python
# metrics/registry.py
from bdd_framework.registry import register_metric, register_assertion

@register_metric("contextual_relevancy")
def _():
    return MetricAssertion(
        metric=ContextualRelevancyMetric(threshold=0.7, model="ollama/qwen3.5:9b"),
        threshold=0.7,
        scope="turn",
    )

@register_metric("knowledge_retention")
def _():
    return MetricAssertion(
        metric=KnowledgeRetentionMetric(threshold=0.8, model="ollama/qwen3.5:9b"),
        threshold=0.8,
        scope="conversation",
    )

@register_assertion("no_apology")
def assert_no_apology(result: TurnResult) -> tuple[bool, str]:
    passed = "sorry" not in result.agent_response.lower()
    return passed, "Agent should not apologise in this context."
```

### YAML Schema

```yaml
# tests/my_agent/bdd_tests/scenarios/yaml/product_faq.yaml
name: product_faq_relevancy
turns:
  - message: "What is your return policy?"
    assertions:
      - contextual_relevancy
  - message: "Does that apply to sale items?"
    assertions:
      - contextual_relevancy
      - no_apology
assertions:                      # conversation-scoped
  - knowledge_retention
```

Assertion values are registry keys — strings that resolve to a `MetricAssertion` (via `@register_metric`) or a `CallableAssertion` (via `@register_assertion`).

### Auto-Discovery

`pytest_plugin.py` implements a `pytest_collect_file` hook that:

1. Matches any `*.yaml` file inside a `bdd_tests/` directory tree.
2. Loads the file via `yaml_loader.py`, which resolves registry keys and constructs a `Scenario`.
3. Generates a pytest `Item` per scenario so it appears in normal pytest output and can be filtered with `-k`.

```python
# pytest_plugin.py (excerpt)
def pytest_collect_file(parent, file_path):
    if file_path.suffix == ".yaml" and "bdd_tests" in str(file_path):
        return YamlScenarioFile.from_parent(parent, path=file_path)
```

---

## Langfuse Tracing

- One Langfuse **trace** per scenario execution.
- One **span** per turn within the trace.
- After each turn/conversation, a Langfuse LLM-as-a-judge **score** is posted to the trace using Langfuse's evaluation API.
- Judge model: Ollama endpoint configured via `LANGFUSE_JUDGE_MODEL`.
- Scores are named to match the assertion (`contextual_relevancy`, `knowledge_retention`, etc.) for dashboard filtering.

---

## pytest Integration

```python
# conftest.py
@pytest.fixture(scope="session")
def bdd_settings() -> BDDSettings:
    return BDDSettings()

@pytest.fixture
def run_scenario(bdd_settings):
    async def _run(scenario: Scenario) -> ConversationResult:
        runner = ScenarioRunner(settings=bdd_settings)
        return await runner.execute(scenario)
    return _run

# test_knowledge.py
@pytest.mark.asyncio
async def test_multi_turn_memory(run_scenario):
    result = await run_scenario(scenario)
    # assertions are evaluated inside runner.execute() and raise AssertionError on failure
```

---

## Failure Output

When a scenario fails, pytest output includes the Langfuse trace URL if Langfuse is configured (i.e. `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_SECRET_KEY` are all present in settings). The URL is appended to the `AssertionError` message:

```
FAILED tests/my_agent/bdd_tests/scenarios/yaml/product_faq.yaml::product_faq_relevancy
AssertionError: [turn 2] contextual_relevancy scored 0.45, threshold 0.70: response did not address the question context.
Langfuse trace: http://localhost:3000/trace/abc123
```

If Langfuse is not configured, the trace line is omitted silently — no warning is raised.
