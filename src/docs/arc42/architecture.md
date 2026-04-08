# Architecture: BDD Testing Framework for Agentic Multi-Turn Conversational Applications

Arc42 documentation. References: [PRD](../specs/prd.md) · [Specification](../specs/specification.md)

---

## 1. Introduction and Goals

### Purpose

A pytest-compatible BDD testing framework that evaluates agentic, multi-turn conversational applications exposing an OpenAI-compatible `/v1/responses` API. It provides deterministic, non-flaky scenario testing through dual independent LLM-as-a-judge pipelines (deepeval and Langfuse), both backed by Ollama.

### Quality Goals

| Priority | Quality Goal | Motivation |
|---|---|---|
| 1 | **Determinism** | LLM-based tests must not produce flaky results across identical runs |
| 2 | **Extensibility** | Any deepeval metric or custom callable must be usable without framework changes |
| 3 | **Observability** | Every evaluation must be traceable in Langfuse for debugging |
| 4 | **Approachability** | Non-developers must be able to author scenarios in YAML without Python knowledge |
| 5 | **Independence** | deepeval and Langfuse verdicts must not influence each other |

### Stakeholders

| Role | Expectation |
|---|---|
| Test Developer | Author Python scenarios, define and register metrics, configure framework |
| QA / Product | Author YAML scenarios using registered metric names |
| AI Architect | Understand framework extension points and evaluation pipeline design |

---

## 2. Constraints

| Constraint | Rationale |
|---|---|
| All LLM endpoints must be Ollama-compatible | No hosted LLM vendors in the initial version |
| Framework is read-only with respect to the agent | Agent state is opaque; framework only observes HTTP responses |
| deepeval and Langfuse must remain independent | No cross-pipeline score comparison or aggregation |
| pytest is the sole test runner | Leverages existing developer tooling; no custom CLI |
| Python ≥ 3.11 | Required for `X | Y` union type hints in Pydantic v2 |
| Pydantic v2 | Schema validation, settings management, and data model definition |

---

## 3. Context and Scope

### System Context Diagram

```mermaid
C4Context
  title System Context — BDD Testing Framework

  Person(dev, "Test Developer", "Authors Python scenarios and registers metrics")
  Person(qa, "QA / Product", "Authors YAML scenarios using registered metric keys")

  System(framework, "BDD Testing Framework", "Drives agent conversations, evaluates responses via deepeval and Langfuse")

  System_Ext(agent, "Conversational Agent", "Agentic application under test. Exposes POST /v1/responses (OpenAI-compatible)")
  System_Ext(ollama_agent, "Ollama (Agent Model)", "LLM backend for the agent under test")
  System_Ext(ollama_judge, "Ollama (Judge Model)", "LLM backend for deepeval and Langfuse evaluators")
  System_Ext(langfuse, "Langfuse", "Observability platform. Receives traces, spans, and LLM-as-a-judge scores")

  Rel(dev, framework, "Defines scenarios, metrics, and registry entries")
  Rel(qa, framework, "Authors YAML scenarios referencing registry keys")
  Rel(framework, agent, "POST /v1/responses — drives multi-turn conversations", "HTTP")
  Rel(agent, ollama_agent, "Generates responses", "HTTP")
  Rel(framework, ollama_judge, "Calls judge LLM at temperature=0", "HTTP")
  Rel(framework, langfuse, "Posts traces, spans, and evaluation scores", "HTTP")
```

### External Interfaces

| Interface | Direction | Protocol | Notes |
|---|---|---|---|
| `POST /v1/responses` | Framework → Agent | HTTP/JSON | OpenAI-compatible; session chained via `X-Session-Id` header |
| Ollama judge API | Framework → Ollama | HTTP/JSON | Called by both deepeval and Langfuse evaluators at `temperature=0` |
| Langfuse SDK | Framework → Langfuse | HTTP/JSON | Traces, spans, and score posting via Python SDK |

---

## 4. Solution Strategy

| Decision | Rationale |
|---|---|
| **Pydantic data models** for scenario definition | Type safety, validation at construction time, IDE support for developers |
| **Decorator-based registry** (`@register_metric`, `@register_assertion`) | Decouples YAML authoring from Python implementation; single registration point |
| **pytest plugin** (`pytest_collect_file` hook) | YAML scenarios integrate natively with pytest without a separate runner |
| **asyncio concurrency** for dual evaluation | deepeval and Langfuse evaluations run in parallel per assertion scope, minimising test duration |
| **`temperature=0` on all judge calls** | Eliminates LLM sampling variance; primary non-flakiness mechanism |
| **Explicit thresholds on every `MetricAssertion`** | No hidden defaults; each assertion declares its own pass criteria |
| **Independent pipeline verdicts** | Either pipeline can fail a test; divergence is visible in Langfuse without framework coupling |
| **Config via Pydantic BaseSettings** | `.env` → env var → conftest precedence; no config file format lock-in |

---

## 5. Building Block View

### Level 1 — Container View

```mermaid
C4Container
  title Container View — BDD Testing Framework

  Person(dev, "Test Developer")
  Person(qa, "QA / Product")

  System_Boundary(framework, "BDD Testing Framework") {
    Container(plugin, "pytest Plugin", "Python / pytest", "Collects YAML and Python scenario items; provides run_scenario fixture")
    Container(runner, "Scenario Runner", "Python / asyncio", "Drives agent turns sequentially; orchestrates parallel evaluation")
    Container(agent_client, "Agent Client", "Python / httpx", "Manages HTTP session, X-Session-Id chaining, and message history")
    Container(deepeval_eval, "DeepEval Evaluator", "Python / deepeval", "Invokes deepeval metrics; compares scores to thresholds")
    Container(langfuse_eval, "Langfuse Evaluator", "Python / langfuse SDK", "Creates traces and spans; runs Langfuse LLM judge; posts scores")
    Container(yaml_loader, "YAML Loader", "Python / PyYAML + Pydantic", "Parses YAML files; resolves registry keys; builds Scenario models")
    Container(registry, "Registry", "Python", "Stores named MetricAssertion and CallableAssertion entries via decorators")
    Container(settings, "BDDSettings", "Python / Pydantic BaseSettings", "Loads and validates configuration from .env and environment")
    Container(models, "Domain Models", "Python / Pydantic", "Scenario, HumanTurn, Assertion, TurnResult, ConversationResult")
  }

  System_Ext(agent, "Conversational Agent", "POST /v1/responses")
  System_Ext(ollama, "Ollama", "LLM judge endpoint")
  System_Ext(langfuse_srv, "Langfuse Server", "Observability platform")

  Rel(dev, plugin, "Writes Python test files and metric registrations")
  Rel(qa, yaml_loader, "Authors YAML scenario files")
  Rel(plugin, runner, "Invokes run_scenario(scenario)")
  Rel(plugin, yaml_loader, "Delegates YAML collection")
  Rel(yaml_loader, registry, "Resolves assertion string keys")
  Rel(runner, agent_client, "Sends turns, receives TurnResult")
  Rel(runner, deepeval_eval, "Dispatches turn/conversation assertions")
  Rel(runner, langfuse_eval, "Dispatches turn/conversation assertions")
  Rel(runner, models, "Builds TurnResult, ConversationResult")
  Rel(agent_client, agent, "POST /v1/responses", "HTTP")
  Rel(deepeval_eval, ollama, "metric.measure() via Ollama", "HTTP")
  Rel(langfuse_eval, ollama, "LLM judge call at temperature=0", "HTTP")
  Rel(langfuse_eval, langfuse_srv, "Traces, spans, scores", "HTTP")
  Rel(plugin, settings, "Reads via bdd_settings fixture")
  Rel(runner, settings, "Reads endpoint URLs and model names")
```

### Level 2 — Component View: Scenario Runner

```mermaid
C4Component
  title Component View — Scenario Runner

  Container_Boundary(runner_c, "Scenario Runner (runner.py)") {
    Component(execute, "execute(scenario)", "async method", "Top-level entry point: iterates turns, collects results, raises AssertionError on failure")
    Component(run_turn, "run_turn(turn, history, session_id)", "async method", "Sends one turn; updates history; builds TurnResult")
    Component(eval_turn, "evaluate_turn_assertions(turn_result, assertions)", "async method", "Fans out turn-scoped assertions to both evaluators concurrently")
    Component(eval_conv, "evaluate_conversation_assertions(conv_result, assertions)", "async method", "Fans out conversation-scoped assertions after all turns complete")
    Component(collect_fail, "collect_failures(results)", "method", "Aggregates (False, reason) tuples into AssertionError message")
    Component(format_err, "format_error(failures, trace_url)", "method", "Appends Langfuse trace URL if configured")
  }

  Container(agent_client, "Agent Client")
  Container(deepeval_eval, "DeepEval Evaluator")
  Container(langfuse_eval, "Langfuse Evaluator")

  Rel(execute, run_turn, "calls per turn")
  Rel(execute, eval_turn, "calls after each turn")
  Rel(execute, eval_conv, "calls after all turns")
  Rel(execute, collect_fail, "aggregates results")
  Rel(collect_fail, format_err, "formats AssertionError")
  Rel(run_turn, agent_client, "delegates HTTP call")
  Rel(eval_turn, deepeval_eval, "async dispatch")
  Rel(eval_turn, langfuse_eval, "async dispatch")
  Rel(eval_conv, deepeval_eval, "async dispatch")
  Rel(eval_conv, langfuse_eval, "async dispatch")
```

### Level 2 — Component View: pytest Plugin

```mermaid
C4Component
  title Component View — pytest Plugin (pytest_plugin.py)

  Container_Boundary(plugin_c, "pytest Plugin") {
    Component(collect_hook, "pytest_collect_file", "pytest hook", "Matches *.yaml inside bdd_tests/; delegates to YamlScenarioFile")
    Component(yaml_file, "YamlScenarioFile", "pytest Collector", "Parses file; yields one YamlScenarioItem per scenario")
    Component(yaml_item, "YamlScenarioItem", "pytest Item", "Runs scenario via ScenarioRunner; maps AssertionError to pytest failure")
    Component(fixture_settings, "bdd_settings fixture", "pytest fixture (session scope)", "Instantiates BDDSettings; overridable in conftest.py")
    Component(fixture_run, "run_scenario fixture", "pytest fixture", "Returns async callable wrapping ScenarioRunner.execute()")
  }

  Container(yaml_loader, "YAML Loader")
  Container(runner, "Scenario Runner")
  Container(settings, "BDDSettings")

  Rel(collect_hook, yaml_file, "creates")
  Rel(yaml_file, yaml_loader, "delegates parsing")
  Rel(yaml_file, yaml_item, "yields")
  Rel(yaml_item, runner, "calls execute(scenario)")
  Rel(fixture_run, runner, "wraps ScenarioRunner")
  Rel(fixture_settings, settings, "instantiates")
  Rel(fixture_run, fixture_settings, "depends on")
```

---

## 6. Runtime View

### Scenario Execution — Full Happy Path

```mermaid
sequenceDiagram
  participant pytest
  participant Runner as ScenarioRunner
  participant AC as AgentClient
  participant Agent
  participant DE as DeepEvalEvaluator
  participant LF as LangfuseEvaluator
  participant Ollama
  participant Langfuse

  pytest->>Runner: execute(scenario)
  Runner->>LF: open_trace(scenario.name)
  LF->>Langfuse: create trace

  loop for each turn
    Runner->>AC: send_turn(message, history, session_id)
    AC->>Agent: POST /v1/responses {input: [...history, turn]}
    Agent-->>AC: 200 {output}, X-Session-Id
    AC-->>Runner: TurnResult

    Runner->>LF: open_span(turn_index)
    LF->>Langfuse: create span

    par turn-scoped assertions
      Runner->>DE: evaluate(turn_result, turn_assertions)
      DE->>Ollama: metric.measure() temperature=0
      Ollama-->>DE: score
      DE-->>Runner: (passed, reason)
    and
      Runner->>LF: evaluate(turn_result, turn_assertions)
      LF->>Ollama: judge call temperature=0
      Ollama-->>LF: score
      LF->>Langfuse: post score
      LF-->>Runner: (passed, reason)
    end

    Runner->>LF: close_span()
    LF->>Langfuse: close span
  end

  Runner->>Runner: build ConversationResult

  par conversation-scoped assertions
    Runner->>DE: evaluate(conv_result, conv_assertions)
    DE->>Ollama: metric.measure() temperature=0
    Ollama-->>DE: score
    DE-->>Runner: (passed, reason)
  and
    Runner->>LF: evaluate(conv_result, conv_assertions)
    LF->>Ollama: judge call temperature=0
    Ollama-->>LF: score
    LF->>Langfuse: post score
    LF-->>Runner: (passed, reason)
  end

  Runner->>LF: close_trace()
  LF->>Langfuse: close trace

  Runner-->>pytest: ConversationResult (no failures → PASSED)
```

### Scenario Execution — Assertion Failure Path

```mermaid
sequenceDiagram
  participant pytest
  participant Runner as ScenarioRunner
  participant DE as DeepEvalEvaluator
  participant LF as LangfuseEvaluator

  pytest->>Runner: execute(scenario)

  note over Runner: turns execute, results collected

  Runner->>DE: evaluate(turn_result, assertions)
  DE-->>Runner: (False, "score 0.45 < threshold 0.70: off-topic")

  Runner->>LF: evaluate(turn_result, assertions)
  LF-->>Runner: (True, "")

  note over Runner: failures list = [(DE failure)]

  Runner->>Runner: format_error(failures, trace_url)
  Runner-->>pytest: raise AssertionError("[turn 2] contextual_relevancy scored 0.45, threshold 0.70: off-topic\nLangfuse trace: http://...")
  pytest-->>pytest: FAILED
```

### YAML Collection

```mermaid
sequenceDiagram
  participant pytest
  participant Hook as pytest_collect_file
  participant YF as YamlScenarioFile
  participant Loader as YAMLLoader
  participant Reg as Registry

  pytest->>Hook: collect product_faq.yaml
  Hook->>YF: from_parent(file_path)
  YF->>Loader: load(file_path)
  Loader->>Loader: parse YAML
  Loader->>Reg: resolve("contextual_relevancy")
  Reg-->>Loader: MetricAssertion
  Loader->>Reg: resolve("no_apology")
  Reg-->>Loader: CallableAssertion
  Loader-->>YF: Scenario model
  YF-->>pytest: yield YamlScenarioItem("product_faq_relevancy")
```

---

## 7. Deployment View

```mermaid
C4Container
  title Deployment View — Local / CI

  Person(dev, "Developer / CI Runner")

  System_Boundary(local, "Local Machine or CI Agent") {
    Container(pytest_proc, "pytest process", "Python", "Runs test suite; hosts bdd_framework plugin")
    Container(env_file, ".env file", "Config", "Supplies base URLs, model names, and Langfuse credentials")
  }

  System_Boundary(ollama_host, "Ollama Host (local or remote)") {
    Container(ollama_agent_m, "Agent Model", "Ollama", "Model serving agent responses (e.g. qwen3.5:9b)")
    Container(ollama_judge_m, "Judge Model", "Ollama", "Model used by deepeval and Langfuse for evaluation (e.g. qwen3.5:9b)")
  }

  System_Boundary(agent_host, "Agent Host (local or remote)") {
    Container(agent_svc, "Conversational Agent", "Any runtime", "Exposes POST /v1/responses")
  }

  System_Ext(langfuse_srv, "Langfuse Server", "Self-hosted or cloud")

  Rel(dev, pytest_proc, "runs pytest")
  Rel(pytest_proc, env_file, "reads at startup")
  Rel(pytest_proc, agent_svc, "POST /v1/responses", "HTTP")
  Rel(pytest_proc, ollama_judge_m, "judge LLM calls", "HTTP")
  Rel(pytest_proc, langfuse_srv, "traces and scores", "HTTP")
  Rel(agent_svc, ollama_agent_m, "generate response", "HTTP")
```

**Configuration per environment:**

| Environment | `AGENT_BASE_URL` | `DEEPEVAL_JUDGE_BASE_URL` | `LANGFUSE_HOST` |
|---|---|---|---|
| Local dev | `http://localhost:8000` | `http://localhost:11434` | `http://localhost:3000` |
| CI | set via CI env vars | set via CI env vars | set via CI env vars |

---

## 8. Cross-cutting Concepts

### Determinism

All judge LLM calls (deepeval and Langfuse) are made with `temperature=0`. Every `MetricAssertion` carries an explicit threshold; there are no implicit defaults. This eliminates variance sources at the evaluation layer.

### Concurrency Model

The framework uses `asyncio`. Within a scenario:
- Turns are **sequential** (agent state depends on prior responses).
- deepeval and Langfuse assertion evaluation per turn or conversation are **concurrent** (`asyncio.gather`).

No threading is used; all concurrency is cooperative via `await`.

### Error Classification

| Condition | Classification | pytest outcome |
|---|---|---|
| Agent HTTP error / timeout | `AgentHTTPError` / `AgentTimeoutError` | ERROR |
| Missing `X-Session-Id` | `SessionIdMissingError` | ERROR |
| Judge unreachable | `JudgeConnectionError` | ERROR |
| Unknown YAML registry key | `RegistryKeyError` | COLLECTION ERROR |
| Invalid YAML schema | `Pydantic ValidationError` | COLLECTION ERROR |
| Assertion score below threshold | `AssertionError` (collected) | FAILED |
| Callable returns `(False, reason)` | `AssertionError` (collected) | FAILED |

Errors (infrastructure failures) are distinct from failures (quality judgements). pytest surfaces them differently.

### Registry Pattern

The registry is a module-level dictionary populated at import time via decorators. The `conftest.py` must import `metrics/registry.py` to ensure all entries are registered before YAML collection begins. Entries are immutable after registration; re-registering the same key raises a `DuplicateRegistryKeyError`.

### Langfuse Optionality

Langfuse is treated as a zero-configuration optional component. The `LangfuseEvaluator` is only instantiated when all three credentials (`LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`) are present in `BDDSettings`. All call sites check evaluator presence before invoking. No conditional logic leaks into `ScenarioRunner` — it delegates to an evaluator abstraction that may be a no-op implementation when Langfuse is absent.

### Failure Message Assembly

Failures are collected across all assertions before raising. The single `AssertionError` contains all failures from both pipelines, formatted as:

```
[turn N] <assertion_name> scored <score>, threshold <threshold>: <reason>
[conversation] <assertion_name> scored <score>, threshold <threshold>: <reason>
Langfuse trace: <url>          ← only if Langfuse configured
```

---

## 9. Architecture Decisions

### ADR-01: Pydantic for Domain Models and Settings

**Status**: Accepted

**Decision**: Use Pydantic v2 for all data models (`Scenario`, `HumanTurn`, `TurnResult`, `ConversationResult`) and for configuration (`BDDSettings` via `BaseSettings`).

**Rationale**: Validation at construction time catches authoring errors before test execution. `BaseSettings` provides `.env`, environment variable, and programmatic override with a single class definition. Pydantic v2 discriminated unions cleanly model `MetricAssertion | CallableAssertion`.

**Rejected alternative**: dataclasses — no built-in validation or settings loading.

---

### ADR-02: Decorator-Based Registry over Import-Based Sharing

**Status**: Accepted

**Decision**: Metrics and callables are registered via `@register_metric` / `@register_assertion` decorators into a module-level dict.

**Rationale**: YAML authors reference assertions by string key. A registry provides a single source of truth and decouples YAML file content from Python module paths. Decorators make registration explicit and co-located with the metric definition.

**Rejected alternative**: YAML referencing Python dotted paths (`module.metric_name`) — couples YAML to internal module structure; fragile under refactoring.

---

### ADR-03: pytest Plugin via `pytest_collect_file` Hook

**Status**: Accepted

**Decision**: YAML scenarios are collected via a standard pytest plugin hook, not a conftest fixture or custom CLI.

**Rationale**: YAML scenarios appear as first-class pytest items; they support `-k` filtering, `--collect-only`, markers, and standard JUnit XML output with no special tooling. Developers interact with YAML and Python scenarios identically.

**Rejected alternative**: A conftest fixture that loads YAML and parametrizes — requires boilerplate in each test module and does not support `pytest_collect_file`-level error reporting.

---

### ADR-04: Independent Pipeline Verdicts

**Status**: Accepted

**Decision**: deepeval and Langfuse evaluation results are collected independently. Either can fail a test. No aggregation, weighting, or comparison between them.

**Rationale**: The goal is to compare the two approaches empirically. Coupling them would obscure divergence. Both pipelines are observable in Langfuse regardless of which failed, enabling post-hoc analysis.

**Rejected alternative**: deepeval as primary judge, Langfuse as observer only — removes the ability to detect cases where Langfuse disagrees with deepeval.

---

### ADR-05: Message History Managed by Framework

**Status**: Accepted

**Decision**: The framework maintains the full message array and includes it in every `POST /v1/responses` request, in addition to forwarding `X-Session-Id`.

**Rationale**: Agent internal state is opaque to the framework. Sending the history in every request makes each request self-contained for agents that reconstruct context from the message array (common in LLM-based systems), while `X-Session-Id` serves agents that maintain server-side state.

---

## 10. Quality Requirements

### Quality Scenarios

| ID | Quality Goal | Scenario | Measure |
|---|---|---|---|
| Q-01 | Determinism | Same scenario run twice with identical Ollama models | Both runs produce identical pass/fail verdict |
| Q-02 | Determinism | Judge called with `temperature=0` | Verified in unit tests via mock assertion on call kwargs |
| Q-03 | Extensibility | New deepeval metric added to a scenario | Zero framework code changes required |
| Q-04 | Extensibility | New YAML scenario added by QA | Zero Python code changes required (metric already registered) |
| Q-05 | Observability | Scenario fails | Langfuse trace URL present in pytest output within 1 second of failure |
| Q-06 | Approachability | QA authors a YAML scenario with an unregistered key | `COLLECTION ERROR` names the offending key; no Python traceback |
| Q-07 | Independence | deepeval passes, Langfuse fails | Test is marked FAILED; both verdicts appear in failure message |

---

## 11. Risks and Technical Debt

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Ollama judge non-determinism despite `temperature=0` | Low | High | Monitor score variance across runs; consider majority-vote if observed |
| deepeval API changes break `metric.measure()` interface | Medium | Medium | Pin deepeval version; add integration test against real Ollama on CI |
| Langfuse SDK incompatibility with self-hosted version | Low | Medium | Pin langfuse SDK version; document tested Langfuse server version |
| Registry import order — YAML collected before `metrics/registry.py` imported | Medium | High | Document that `conftest.py` must import registry; add a startup check that warns if registry is empty at collection time |
| Large conversation history in request body causing agent context overflow | Medium | Medium | Out of scope for v1; document as known limitation |

---

## 12. Glossary

| Term | Definition |
|---|---|
| **Scenario** | A named, multi-turn conversation test case comprising human turns and assertions |
| **HumanTurn** | A single user message within a scenario, optionally carrying turn-scoped assertions |
| **TurnResult** | The agent response to one turn, including full accumulated message history |
| **ConversationResult** | The complete record of all turns in a scenario execution, including session ID |
| **MetricAssertion** | A wrapper binding a deepeval `BaseMetric` instance to a threshold and scope |
| **CallableAssertion** | A wrapper binding a Python callable `(TurnResult \| ConversationResult) → (bool, str)` to a scope |
| **Scope** | Either `"turn"` (evaluated after each turn) or `"conversation"` (evaluated after all turns) |
| **Registry** | A module-level dict mapping string keys to `MetricAssertion` or `CallableAssertion` factories |
| **Pipeline** | One evaluation engine: either deepeval or Langfuse. Each runs independently |
| **Session** | An agent conversation instance tracked via `X-Session-Id` HTTP header |
| **Judge** | An LLM invoked at `temperature=0` to evaluate response quality on behalf of deepeval or Langfuse |
| **Trace** | A Langfuse object representing the full execution of one scenario |
| **Span** | A Langfuse object representing one turn within a trace |
| **COLLECTION ERROR** | A pytest error raised during test discovery, before execution, e.g. invalid YAML or unknown registry key |
