# Specification: BDD Testing Framework for Agentic Multi-Turn Conversational Applications

---

## 1. Use Cases

### UC-01: Define a Python Scenario

**Actor**: Test Developer
**Goal**: Author a multi-turn BDD scenario in Python using Pydantic models.
**Precondition**: `bdd_framework` is installed; a `conftest.py` with `bdd_settings` fixture exists.

**Main Flow**:
1. Developer imports `Scenario`, `HumanTurn`, `MetricAssertion`, `CallableAssertion` from `bdd_framework.models`.
2. Developer imports or defines metric instances from `metrics/shared_metrics.py` or `metrics/registry.py`.
3. Developer constructs a `Scenario` with one or more `HumanTurn` objects and optional conversation-level assertions.
4. Developer writes a pytest async test function that calls `run_scenario(scenario)`.
5. pytest executes the scenario and reports pass/fail.

**Alternate Flow — metric pinned to scenario**:
Developer instantiates a `MetricAssertion` inline with a threshold that overrides the shared default.

---

### UC-02: Define a YAML Scenario

**Actor**: Non-Developer (QA, Product)
**Goal**: Author a scenario without writing Python.
**Precondition**: Metric and callable registry is populated by a developer in `metrics/registry.py`.

**Main Flow**:
1. Author creates a `.yaml` file inside `tests/<agent>/bdd_tests/scenarios/yaml/`.
2. Author defines `name`, `turns` (each with `message` and optional `assertions`), and optional top-level `assertions`.
3. All assertion values are string keys referencing registered metrics or callables.
4. pytest auto-discovers the file and runs it as a test item.

**Alternate Flow — unknown registry key**:
YAML loader raises a `RegistryKeyError` at collection time; pytest marks the file as an error (not a failure).

---

### UC-03: Execute a Scenario Against the Agent

**Actor**: Framework (ScenarioRunner)
**Goal**: Drive the agent through all turns, collecting results.
**Precondition**: Agent is reachable at `AGENT_BASE_URL`; `BDDSettings` is loaded.

**Main Flow**:
1. Runner sends `POST /v1/responses` with the first turn message and full history (empty on turn 1).
2. Runner extracts `X-Session-Id` from the response headers and stores it.
3. Runner appends the agent's response to the message history.
4. Runner repeats steps 1–3 for each subsequent turn, sending `X-Session-Id` and the accumulated history.
5. After all turns, runner builds a `ConversationResult`.

**Alternate Flow — agent returns non-2xx**:
Runner raises `AgentHTTPError` with status code and body; scenario is marked as an error.

**Alternate Flow — agent response missing `X-Session-Id`**:
Runner raises `SessionIdMissingError` on turn 1; subsequent turns cannot be chained.

**Alternate Flow — agent timeout**:
Runner raises `AgentTimeoutError`; scenario is marked as an error.

---

### UC-04: Evaluate a Turn with Deepeval

**Actor**: Framework (DeepEvalEvaluator)
**Goal**: Score the most recent turn against all turn-scoped `MetricAssertion` instances.
**Precondition**: `TurnResult` is available; deepeval judge is reachable at `DEEPEVAL_JUDGE_BASE_URL`.

**Main Flow**:
1. Evaluator calls `metric.measure()` with `input`, `actual_output`, and `retrieval_context` from `TurnResult`.
2. Evaluator compares `metric.score` against `MetricAssertion.threshold`.
3. Evaluator returns `(True, "")` if score ≥ threshold.
4. Evaluator returns `(False, reason)` if score < threshold.

**Alternate Flow — callable assertion**:
Evaluator calls `fn(turn_result)` directly; returns its `(bool, str)` tuple.

**Alternate Flow — judge unreachable**:
Evaluator raises `JudgeConnectionError`; scenario is marked as an error.

---

### UC-05: Evaluate a Conversation with Deepeval

**Actor**: Framework (DeepEvalEvaluator)
**Goal**: Score the full conversation against all conversation-scoped assertions.
**Precondition**: `ConversationResult` is available after all turns complete.

Same flow as UC-04 but `metric.measure()` receives the full conversation transcript and `fn` receives `ConversationResult`.

---

### UC-06: Trace and Evaluate with Langfuse

**Actor**: Framework (LangfuseEvaluator)
**Goal**: Create a Langfuse trace for the scenario, post per-turn spans and LLM-as-a-judge scores.
**Precondition**: Langfuse credentials present in settings; judge reachable at `LANGFUSE_BASE_URL`.

**Main Flow**:
1. Evaluator opens a Langfuse trace at scenario start, named after `Scenario.name`.
2. For each turn: evaluator creates a span, attaches input/output, runs the Langfuse LLM judge at `temperature=0`.
3. Evaluator posts the judge's score to the trace under the assertion's registry key name.
4. After all turns: evaluator runs conversation-scoped Langfuse evaluations and closes the trace.
5. Trace URL is stored on `ConversationResult` for use in failure output.

**Alternate Flow — Langfuse not configured**:
Evaluator is not instantiated; no tracing occurs; failure output omits trace URL silently.

**Alternate Flow — Langfuse judge scores below threshold**:
Returns `(False, reason)`; pytest marks the scenario failed independently of deepeval verdict.

---

### UC-07: Report Failure with Langfuse Trace Link

**Actor**: pytest
**Goal**: Surface the Langfuse trace URL in pytest output when a scenario fails.
**Precondition**: Langfuse is configured and a trace URL is present on `ConversationResult`.

**Main Flow**:
1. Any assertion returns `(False, reason)`.
2. Runner raises `AssertionError` containing: turn index, assertion name, score, threshold, reason, and Langfuse trace URL.
3. pytest captures and prints the full message.

**Alternate Flow — Langfuse not configured**:
`AssertionError` contains turn index, assertion name, score, threshold, and reason only.

---

### UC-08: Load Configuration

**Actor**: Developer / CI
**Goal**: Configure framework endpoints and credentials without code changes.

**Main Flow**:
1. `.env` file is read by `BDDSettings` (Pydantic BaseSettings) at import time.
2. Any field can be overridden by environment variable at CI runtime.
3. `conftest.py` may construct `BDDSettings(field=value)` to override specific fields for a test module.

**Precedence**: `.env` < environment variables < `conftest.py` constructor args.

---

## 2. Activity Diagrams

Activity diagrams use the following notation:

- `[condition]` — guard / decision
- `-->` — transition
- `(*)` — start / end node

---

### AD-01: Scenario Execution (Happy Path + All Error Paths)

```
(start)
  --> Load Scenario (Python or YAML)
  --> [YAML?] Resolve registry keys
      --> [key not found] --> Raise RegistryKeyError --> pytest ERROR (*)
      --> [all keys resolved] --> Build Scenario model
  --> [Python] Build Scenario model directly
  --> Open Langfuse trace [if Langfuse configured]
  --> FOR EACH turn in scenario.turns
      --> POST /v1/responses
          --> [timeout]         --> Raise AgentTimeoutError  --> pytest ERROR (*)
          --> [non-2xx]         --> Raise AgentHTTPError     --> pytest ERROR (*)
          --> [2xx, turn 1, no X-Session-Id] --> Raise SessionIdMissingError --> pytest ERROR (*)
          --> [2xx] --> Extract X-Session-Id, append to history, build TurnResult
      --> Open Langfuse span for turn [if Langfuse configured]
      --> Run turn-scoped assertions (deepeval ∥ Langfuse)
          --> [judge unreachable] --> Raise JudgeConnectionError --> pytest ERROR (*)
          --> [score < threshold OR callable returns False]
              --> Collect failure: (assertion_name, score, threshold, reason)
          --> [score >= threshold OR callable returns True]
              --> Continue
      --> Close Langfuse span [if Langfuse configured]
  --> END FOR
  --> Build ConversationResult
  --> Run conversation-scoped assertions (deepeval ∥ Langfuse)
      --> [judge unreachable] --> Raise JudgeConnectionError --> pytest ERROR (*)
      --> [score < threshold OR callable returns False]
          --> Collect failure
      --> [score >= threshold OR callable returns True]
          --> Continue
  --> Close Langfuse trace [if Langfuse configured]
  --> [any failures collected?]
      --> [yes] --> Raise AssertionError (with trace URL if Langfuse configured) --> pytest FAILED (*)
      --> [no]  --> pytest PASSED (*)
```

---

### AD-02: Assertion Evaluation (deepeval + Langfuse in Parallel)

```
(start: TurnResult or ConversationResult available)
  --> FOR EACH assertion in scope
      --> [MetricAssertion?]
          --> deepeval branch (async):
              --> metric.measure(input, output, context) at temperature=0
              --> [measure raises exception] --> Raise JudgeConnectionError (*)
              --> compare score to threshold
              --> return (passed, reason)
          --> Langfuse branch (async) [if Langfuse configured]:
              --> call Langfuse LLM judge at temperature=0
              --> [call raises exception] --> Raise JudgeConnectionError (*)
              --> post score to trace
              --> compare score to threshold
              --> return (passed, reason)
          --> await both branches
      --> [CallableAssertion?]
          --> call fn(result)
          --> return (passed, reason)
      --> [passed=False from either branch] --> add to failures list
  --> END FOR
  --> return failures list (*)
```

---

### AD-03: YAML Scenario Collection by pytest

```
(start: pytest collection phase)
  --> pytest_collect_file hook fires for each file
  --> [file suffix == .yaml AND "bdd_tests" in path?]
      --> [no]  --> skip (*)
      --> [yes] --> open YamlScenarioFile collector
          --> parse YAML
          --> [invalid YAML syntax] --> pytest COLLECTION ERROR (*)
          --> [valid YAML] --> validate against Scenario schema
              --> [schema invalid] --> pytest COLLECTION ERROR (*)
              --> [schema valid] --> resolve each assertion string via registry
                  --> [key not in registry] --> pytest COLLECTION ERROR (*)
                  --> [all keys resolved] --> build Scenario
                      --> yield YamlScenarioItem (one item per scenario)
                      --> pytest schedules item for execution (*)
```

---

### AD-04: Configuration Loading

```
(start: BDDSettings instantiated)
  --> Read .env file
  --> [.env missing or unreadable] --> fields remain unset
  --> Apply environment variable overrides
  --> Apply conftest.py constructor overrides (highest precedence)
  --> Validate all required fields present
      --> [missing required field] --> Raise pydantic ValidationError --> startup failure (*)
      --> [all fields valid]
          --> [LANGFUSE_HOST + LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY all present?]
              --> [yes] --> Langfuse enabled
              --> [no]  --> Langfuse disabled (silent)
          --> settings ready (*)
```

---

### AD-05: Failure Output Assembly

```
(start: AssertionError to be raised)
  --> collect all (assertion_name, turn_index_or_"conversation", score, threshold, reason) tuples
  --> format each as: "[turn N] <name> scored <score>, threshold <threshold>: <reason>"
  --> [Langfuse configured AND trace URL present?]
      --> [yes] --> append "Langfuse trace: <url>"
      --> [no]  --> omit trace line
  --> raise AssertionError with assembled message (*)
```

---

## 3. Acceptance Criteria (Gherkin)

---

### Feature: Python Scenario Definition

```gherkin
Feature: Python scenario definition
  As a test developer
  I want to define BDD scenarios using Pydantic models
  So that I can author type-safe, reusable test cases in Python

  Scenario: Define a scenario with turn-scoped metric assertions
    Given a MetricAssertion with scope "turn" and threshold 0.7
    And a Scenario with two HumanTurns each referencing that assertion
    When I construct the Scenario
    Then no validation error is raised
    And each HumanTurn carries the assertion in its assertions list

  Scenario: Define a scenario with a conversation-scoped metric assertion
    Given a MetricAssertion with scope "conversation" and threshold 0.8
    And a Scenario with two HumanTurns and the assertion at the scenario level
    When I construct the Scenario
    Then the assertion appears in Scenario.assertions
    And HumanTurn.assertions are empty

  Scenario: Pin a metric threshold inline for a specific scenario
    Given a shared MetricAssertion with threshold 0.7
    And a new MetricAssertion with the same metric type but threshold 0.9
    When both are used in different scenarios
    Then each scenario evaluates against its own threshold independently

  Scenario: Define a callable assertion
    Given a function that accepts a TurnResult and returns (bool, str)
    And a CallableAssertion wrapping that function with scope "turn"
    When the assertion is added to a HumanTurn
    Then no validation error is raised
```

---

### Feature: YAML Scenario Authoring

```gherkin
Feature: YAML scenario authoring
  As a non-developer
  I want to define scenarios in YAML using named metric references
  So that I can author tests without writing Python

  Scenario: Valid YAML scenario is collected by pytest
    Given a YAML file inside a bdd_tests/ directory tree
    And all assertion strings in the file are registered in the registry
    When pytest collects the test suite
    Then the scenario appears as a test item in pytest output
    And it can be selected with -k <scenario_name>

  Scenario: YAML scenario with unknown registry key fails at collection
    Given a YAML file with an assertion string "unknown_metric" not in the registry
    When pytest collects the test suite
    Then a COLLECTION ERROR is raised for that file
    And the error message names the unknown registry key

  Scenario: YAML scenario with invalid schema fails at collection
    Given a YAML file missing the required "name" field
    When pytest collects the test suite
    Then a COLLECTION ERROR is raised
    And no test item is generated for that file

  Scenario: YAML scenario references a callable assertion
    Given a callable registered under the key "no_apology"
    And a YAML file with "no_apology" in a turn's assertions list
    When pytest collects and runs the scenario
    Then the callable is invoked with the TurnResult for that turn
```

---

### Feature: Agent Protocol

```gherkin
Feature: Agent protocol — session chaining and history management
  As the framework
  I want to drive the agent through multi-turn conversations
  So that the agent can maintain state across turns

  Scenario: Session ID is extracted and forwarded on subsequent turns
    Given a scenario with three turns
    And the agent returns X-Session-Id "sess-42" on the first response
    When the framework executes the scenario
    Then turn 2 and turn 3 requests include the header X-Session-Id: sess-42

  Scenario: Full message history is sent with every request
    Given a scenario with two turns
    When the framework sends turn 2
    Then the request body input array contains both the user message from turn 1
    And the assistant response from turn 1
    And the user message from turn 2

  Scenario: Missing X-Session-Id on first turn raises an error
    Given the agent does not return X-Session-Id on the first response
    When the framework executes the first turn
    Then a SessionIdMissingError is raised
    And the scenario is marked as an error in pytest

  Scenario: Agent timeout marks scenario as error
    Given the agent does not respond within the configured timeout
    When the framework sends a turn request
    Then an AgentTimeoutError is raised
    And the scenario is marked as an error in pytest

  Scenario: Agent non-2xx response marks scenario as error
    Given the agent returns HTTP 503
    When the framework sends a turn request
    Then an AgentHTTPError is raised containing the status code
    And the scenario is marked as an error in pytest
```

---

### Feature: Deepeval Evaluation

```gherkin
Feature: Deepeval LLM-as-a-judge evaluation
  As the framework
  I want to evaluate agent responses using deepeval metrics
  So that test results are based on semantic quality judgements

  Scenario: Turn-scoped metric passes when score meets threshold
    Given a MetricAssertion with threshold 0.7 and scope "turn"
    And the deepeval judge scores the turn at 0.85
    When the turn-scoped assertions are evaluated
    Then the assertion returns (True, "")
    And no failure is recorded for that assertion

  Scenario: Turn-scoped metric fails when score is below threshold
    Given a MetricAssertion with threshold 0.7 and scope "turn"
    And the deepeval judge scores the turn at 0.55
    When the turn-scoped assertions are evaluated
    Then the assertion returns (False, <reason>)
    And the failure is recorded with the score, threshold, and reason

  Scenario: Conversation-scoped metric is evaluated after all turns complete
    Given a MetricAssertion with scope "conversation"
    And a scenario with three turns
    When the scenario runner finishes all turns
    Then the metric is measured once against the full ConversationResult
    And not evaluated after individual turns

  Scenario: Judge called with temperature 0
    Given any MetricAssertion
    When the deepeval evaluator calls the judge
    Then the judge LLM is invoked with temperature=0

  Scenario: Unreachable deepeval judge marks scenario as error
    Given the deepeval judge endpoint is not reachable
    When any assertion is evaluated
    Then a JudgeConnectionError is raised
    And the scenario is marked as an error (not a failure) in pytest
```

---

### Feature: Langfuse Evaluation and Tracing

```gherkin
Feature: Langfuse LLM-as-a-judge evaluation and tracing
  As the framework
  I want to run independent Langfuse evaluations alongside deepeval
  So that both pipelines can be compared and each independently determines pass/fail

  Scenario: One trace is created per scenario execution
    Given Langfuse is configured
    And a scenario named "multi_turn_memory"
    When the scenario runs
    Then exactly one Langfuse trace named "multi_turn_memory" is created

  Scenario: One span is created per turn
    Given Langfuse is configured
    And a scenario with three turns
    When the scenario runs
    Then three spans are created within the trace, one per turn

  Scenario: Langfuse score is posted with the assertion registry key as name
    Given a metric registered as "contextual_relevancy"
    And the Langfuse judge scores the turn
    When the score is posted to Langfuse
    Then the score name in Langfuse is "contextual_relevancy"

  Scenario: Langfuse failure independently fails the scenario
    Given deepeval passes all assertions
    And Langfuse scores a turn below its threshold
    When the scenario completes
    Then the scenario is marked as FAILED in pytest
    And the failure message references the Langfuse assertion

  Scenario: Langfuse not configured — no tracing occurs
    Given LANGFUSE_HOST is not set in .env or environment
    When a scenario runs
    Then no Langfuse trace is created
    And no warning or error is raised

  Scenario: Langfuse judge called with temperature 0
    Given Langfuse is configured
    When the Langfuse evaluator calls the judge
    Then the judge LLM is invoked with temperature=0
```

---

### Feature: Failure Output

```gherkin
Feature: Failure output with Langfuse trace link
  As a developer debugging a failing scenario
  I want clear failure messages including the Langfuse trace URL
  So that I can inspect the full conversation trace immediately

  Scenario: Failure message includes turn index, score, threshold, and reason
    Given a turn-scoped assertion fails with score 0.45, threshold 0.70, reason "off-topic"
    When pytest reports the failure
    Then the AssertionError message contains "[turn 2]"
    And it contains "scored 0.45"
    And it contains "threshold 0.70"
    And it contains "off-topic"

  Scenario: Failure message includes Langfuse trace URL when configured
    Given Langfuse is configured and a trace URL exists
    When a scenario fails
    Then the AssertionError message contains "Langfuse trace: http://..."

  Scenario: Failure message omits trace URL when Langfuse is not configured
    Given Langfuse is not configured
    When a scenario fails
    Then the AssertionError message does not contain "Langfuse trace"
    And no warning is emitted
```

---

### Feature: Configuration

```gherkin
Feature: Configuration loading and precedence
  As a developer
  I want predictable configuration precedence
  So that CI overrides work without modifying source files

  Scenario: .env file is loaded as the base configuration
    Given a .env file with AGENT_MODEL=gemma4:e4b
    And no environment variable AGENT_MODEL is set
    And conftest.py does not override agent_model
    When BDDSettings is instantiated
    Then settings.agent_model equals "gemma4:e4b"

  Scenario: Environment variable overrides .env
    Given a .env file with AGENT_MODEL=gemma4:e4b
    And the environment variable AGENT_MODEL=mistral is set
    When BDDSettings is instantiated
    Then settings.agent_model equals "mistral"

  Scenario: conftest.py constructor override takes highest precedence
    Given a .env file with AGENT_MODEL=gemma4:e4b
    And the environment variable AGENT_MODEL=mistral is set
    And conftest.py constructs BDDSettings(agent_model="phi3")
    When BDDSettings is instantiated
    Then settings.agent_model equals "phi3"

  Scenario: Missing required field raises ValidationError at startup
    Given AGENT_BASE_URL is not set in .env, environment, or conftest.py
    When BDDSettings is instantiated
    Then a pydantic ValidationError is raised
    And the test suite does not start
```
